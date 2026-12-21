#include "arm_model.hpp"
#include <iostream>
#include <algorithm>

namespace so101 {

bool ArmModel::init(const mjModel* m, const char* ee_site_name) {
    const char* names[6] = {
        "shoulder_pan", "shoulder_lift", "elbow_flex",
        "wrist_flex", "wrist_roll", "gripper"
    };
    for (int i = 0; i < 6; ++i) {
        jnt_id_[i] = mj_name2id(m, mjOBJ_JOINT, names[i]);
        act_id_[i] = mj_name2id(m, mjOBJ_ACTUATOR, names[i]);
        if (jnt_id_[i] < 0 || act_id_[i] < 0) {
            std::cerr << "[ArmModel] Missing joint or actuator: " << names[i] << std::endl;
            return false;
        }
        qpos_adr_[i] = m->jnt_qposadr[jnt_id_[i]];
        dof_adr_[i] = m->jnt_dofadr[jnt_id_[i]];
        if (i < 5) {
            q_min_[i] = m->jnt_range[2 * jnt_id_[i]];
            q_max_[i] = m->jnt_range[2 * jnt_id_[i] + 1];
            if (m->actuator_ctrllimited[act_id_[i]]) {
                tau_limit_[i] = std::min(
                    std::fabs(m->actuator_ctrlrange[2 * act_id_[i]]),
                    std::fabs(m->actuator_ctrlrange[2 * act_id_[i] + 1])
                );
            }
        } else if (m->actuator_ctrllimited[act_id_[i]]) {
            grip_tau_limit_ = std::min(
                std::fabs(m->actuator_ctrlrange[2 * act_id_[i]]),
                std::fabs(m->actuator_ctrlrange[2 * act_id_[i] + 1])
            );
        }
    }

    ee_site_id_ = mj_name2id(m, mjOBJ_SITE, ee_site_name);
    if (ee_site_id_ < 0) {
        ee_site_id_ = mj_name2id(m, mjOBJ_SITE, "gripperframe");
    }
    if (ee_site_id_ < 0) {
        std::cerr << "[ArmModel] Missing end-effector site: " << ee_site_name << std::endl;
        return false;
    }

    // 一次性预分配工作缓冲，保证实时控制循环内无任何堆内存分配
    jacp_buf_.assign(3 * m->nv, 0.0);
    jacr_buf_.assign(3 * m->nv, 0.0);
    M_full_buf_.assign(m->nv * m->nv, 0.0);
    has_prev_J_ = false;
    Jdot_qd_filt_.setZero();
    return true;
}

void ArmModel::setJointState(mjData* d, const Vec6& q_init) const {
    for (int i = 0; i < 6; ++i) {
        d->qpos[qpos_adr_[i]] = q_init[i];
        d->qvel[dof_adr_[i]] = 0.0;
    }
}

void ArmModel::update(const mjModel* m, const mjData* d, ArmState& s) {
    // 1. 关节状态与动力学偏置（qfrc_bias = C*qd + G, qfrc_passive = -damping*qd）
    //    在 MuJoCo 动力学方程 M*qdd + qfrc_bias = tau + qfrc_passive + tau_con 中，
    //    前馈补偿 h = qfrc_bias - qfrc_passive 可精确抵消重力、科氏力与粘性阻尼。
    for (int i = 0; i < 5; ++i) {
        int dof = dof_adr_[i];
        s.q[i] = d->qpos[qpos_adr_[i]];
        s.qd[i] = d->qvel[dof];
        s.h[i] = d->qfrc_bias[dof] - d->qfrc_passive[dof];
    }
    s.grip_q = d->qpos[qpos_adr_[5]];
    s.grip_qd = d->qvel[dof_adr_[5]];
    s.grip_h = d->qfrc_bias[dof_adr_[5]] - d->qfrc_passive[dof_adr_[5]];

    // 2. 末端位姿
    const double* xpos = d->site_xpos + 3 * ee_site_id_;
    const double* xmat = d->site_xmat + 9 * ee_site_id_; // row-major 3x3
    s.ee_pos = Vec3(xpos[0], xpos[1], xpos[2]);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            s.ee_rot(r, c) = xmat[3 * r + c];
        }
    }

    // 3. 提取 5x5 关节惯量矩阵 M(q)（已包含关节 armature；MuJoCo 4.2 签名: mj_fullM(m, d, dst)）
    mj_fullM(m, d, M_full_buf_.data());
    for (int r = 0; r < 5; ++r) {
        int dr = dof_adr_[r];
        for (int c = 0; c < 5; ++c) {
            int dc = dof_adr_[c];
            s.M(r, c) = M_full_buf_[dr * m->nv + dc];
        }
    }

    // 4. 提取末端 6x5 几何雅可比 [J_pos; J_rot]
    mj_jacSite(m, d, jacp_buf_.data(), jacr_buf_.data(), ee_site_id_);
    for (int c = 0; c < 5; ++c) {
        int dc = dof_adr_[c];
        for (int r = 0; r < 3; ++r) {
            s.J(r, c)     = jacp_buf_[r * m->nv + dc];
            s.J(3 + r, c) = jacr_buf_[r * m->nv + dc];
        }
    }

    // 5. 估计 \dot{J}\dot{q}（带一阶低通滤波，抑制离散差分噪声）
    if (has_prev_J_ && m->opt.timestep > 1e-6) {
        Vec6 raw = ((s.J - J_prev_) / m->opt.timestep) * s.qd;
        Jdot_qd_filt_ = 0.85 * Jdot_qd_filt_ + 0.15 * raw;
        s.Jdot_qd = Jdot_qd_filt_;
    } else {
        s.Jdot_qd.setZero();
        has_prev_J_ = true;
    }
    J_prev_ = s.J;
}

void ArmModel::applyTorque(const mjModel* /*m*/, mjData* d, const Vec5& arm_tau, double grip_tau) const {
    for (int i = 0; i < 5; ++i) {
        double lim = tau_limit_[i];
        d->ctrl[act_id_[i]] = std::clamp(arm_tau[i], -lim, lim);
    }
    d->ctrl[act_id_[5]] = std::clamp(grip_tau, -grip_tau_limit_, grip_tau_limit_);
}

} // namespace so101

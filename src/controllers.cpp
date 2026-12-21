#include "controllers.hpp"
#include <algorithm>
#include <cmath>

namespace so101 {

Vec5 computeGravityCompTorque(const ArmState& s) {
    return s.h;
}

Vec5 computeJointCTCTorque(
    const ArmState& s,
    const Vec5& q_des,
    const Vec5& qd_des,
    const Vec5& qdd_des,
    const JointCTCConfig& cfg,
    bool with_dynamics_ff
) {
    Vec5 e = q_des - s.q;
    Vec5 ed = qd_des - s.qd;
    if (!with_dynamics_ff) {
        const double kp_pd = 12.0;
        const double kd_pd = 1.2;
        return kp_pd * e + kd_pd * ed;
    }
    Vec5 qdd_cmd = qdd_des + cfg.kp * e + cfg.kd * ed;
    return s.M * qdd_cmd + s.h;
}

Vec5 computeOSCTorque(
    const ArmState& s,
    const TaskTarget& target,
    const OSCConfig& cfg,
    ControlTelemetry& telem,
    bool with_dynamics
) {
    Vec6 xd_cur = s.J * s.qd;
    Vec3 e_pos = target.pos - s.ee_pos;
    Vec3 ed_pos = target.vel - xd_cur.head<3>();

    Vec3 z_cur = -s.ee_rot.col(2);
    Vec3 z_des = target.approach_dir.normalized();
    Vec3 e_rot = z_cur.cross(z_des);
    Vec3 w_cur = xd_cur.tail<3>();

    telem.pos_err = e_pos.norm();
    telem.rot_err = e_rot.norm();
    telem.qp_iters = 0;
    telem.qp_converged = true;

    Vec5 tau = Vec5::Zero();

    if (!with_dynamics) {
        Vec6 F_pd;
        F_pd.head<3>() = 180.0 * e_pos + 18.0 * ed_pos;
        F_pd.tail<3>() = 10.0 * e_rot - 0.8 * w_cur;
        tau = s.J.transpose() * F_pd;
        tau[4] += 1.5 * (target.q_null_nom[4] - s.q[4]) - 0.15 * s.qd[4];
    } else {
        Vec6 xdd_cmd;
        xdd_cmd.head<3>() = target.acc + cfg.kp_pos * e_pos + cfg.kd_pos * ed_pos;
        xdd_cmd.tail<3>() = cfg.kp_rot * e_rot - cfg.kd_rot * w_cur;
        if (cfg.use_jdot_qd) {
            xdd_cmd -= s.Jdot_qd;
        }

        Mat5 M_inv = s.M.ldlt().solve(Mat5::Identity());
        Mat6 JM_inv_JT = s.J * M_inv * s.J.transpose();
        Mat6 reg = Mat6::Zero();
        reg.topLeftCorner<3, 3>() = cfg.lambda_reg * Mat3::Identity();
        reg.bottomRightCorner<3, 3>() = (cfg.lambda_reg * 10.0) * Mat3::Identity();
        Mat6 Lambda = (JM_inv_JT + reg).ldlt().solve(Mat6::Identity());

        Vec6 F_task = Lambda * xdd_cmd;
        Mat5x6 J_bar = M_inv * s.J.transpose() * Lambda;
        Mat5 N_T = Mat5::Identity() - s.J.transpose() * J_bar.transpose();
        Vec5 tau_null = s.M * (cfg.kp_null * (target.q_null_nom - s.q) - cfg.kd_null * s.qd);

        tau = s.J.transpose() * F_task + N_T * tau_null + s.h;
    }

    telem.tau_norm = tau.norm();
    telem.max_abs_tau = tau.cwiseAbs().maxCoeff();
    return tau;
}

Vec5 QPOSCController::computeTorque(
    const ArmState& s,
    const ArmModel& arm,
    const TaskTarget& target,
    const QPOSCConfig& cfg,
    ControlTelemetry& telem
) {
    // 1. 计算任务空间误差与期望加速度 xdd_des
    Vec6 xd_cur = s.J * s.qd;
    Vec3 e_pos = target.pos - s.ee_pos;
    Vec3 ed_pos = target.vel - xd_cur.head<3>();

    Vec3 z_cur = -s.ee_rot.col(2);
    Vec3 z_des = target.approach_dir.normalized();
    Vec3 e_rot = z_cur.cross(z_des);
    Vec3 w_cur = xd_cur.tail<3>();

    telem.pos_err = e_pos.norm();
    telem.rot_err = e_rot.norm();

    Vec6 xdd_des;
    xdd_des.head<3>() = target.acc + cfg.kp_pos * e_pos + cfg.kd_pos * ed_pos;
    xdd_des.tail<3>() = cfg.kp_rot * e_rot - cfg.kd_rot * w_cur;
    if (cfg.use_jdot_qd) {
        xdd_des -= s.Jdot_qd;
    }

    // 2. 构造 QP 二次目标函数 0.5 * qdd^T P qdd + g^T qdd
    //    主任务（位置 + 姿态） + 零空间回中任务 + 最小力矩能量正则化
    Vec6 w_task_diag;
    w_task_diag << cfg.w_pos, cfg.w_pos, cfg.w_pos, cfg.w_rot, cfg.w_rot, cfg.w_rot * 0.25;
    Mat6 W_task = w_task_diag.asDiagonal();

    Vec5 qdd_null = cfg.kp_null * (target.q_null_nom - s.q) - cfg.kd_null * s.qd;

    Mat5 P = s.J.transpose() * W_task * s.J
           + cfg.w_null * Mat5::Identity()
           + cfg.w_tau * (s.M.transpose() * s.M);
    // 保证严格对称正定
    P = 0.5 * (P + P.transpose());

    Vec5 g = -s.J.transpose() * (W_task * xdd_des)
           - cfg.w_null * qdd_null
           + cfg.w_tau * (s.M.transpose() * s.h);

    // 3. 构造 10 维线性不等式约束 l <= A * qdd <= u
    //    [0..4]: I * qdd   (二阶 CBF 关节限位 ∩ 关节速度限位)
    //    [5..9]: M * qdd   (执行器硬力矩限位 -tau_max - h <= M*qdd <= tau_max - h)
    Eigen::Matrix<double, 10, 5> A;
    A.topRows<5>() = Mat5::Identity();
    A.bottomRows<5>() = s.M;

    Eigen::Matrix<double, 10, 1> l, u;
    const Vec5& q_min = arm.qMin();
    const Vec5& q_max = arm.qMax();
    const Vec5& tau_lim = arm.tauLimit();

    for (int i = 0; i < 5; ++i) {
        // 二阶控制屏障函数 (2nd-order CBF) 保证 q(t) 永不越过 [q_min+margin, q_max-margin]:
        //   h_lo(q) = q - q_lo >= 0  =>  qdd >= -cbf_kd * qd - cbf_kp * (q - q_lo)
        //   h_hi(q) = q_hi - q >= 0  =>  qdd <= -cbf_kd * qd + cbf_kp * (q_hi - q)
        double q_lo = q_min[i] + cfg.q_margin;
        double q_hi = q_max[i] - cfg.q_margin;
        double cbf_lo = -cfg.cbf_kd * s.qd[i] - cfg.cbf_kp * (s.q[i] - q_lo);
        double cbf_hi = -cfg.cbf_kd * s.qd[i] + cfg.cbf_kp * (q_hi - s.q[i]);

        // 关节速度硬限位 |qd + qdd * vel_dt| <= qd_max
        double vel_lo = (-cfg.qd_max - s.qd[i]) / cfg.vel_dt;
        double vel_hi = ( cfg.qd_max - s.qd[i]) / cfg.vel_dt;

        l[i] = std::max(cbf_lo, vel_lo);
        u[i] = std::min(cbf_hi, vel_hi);

        // 力矩硬限位 -tau_lim <= M * qdd + h <= +tau_lim
        l[5 + i] = -tau_lim[i] - s.h[i];
        u[5 + i] =  tau_lim[i] - s.h[i];
    }

    // 4. 实时 ADMM 求解最优关节加速度 qdd* 并映射为物理力矩 tau = M * qdd* + h
    Vec5 qdd_opt = Vec5::Zero();
    QPSettings qps;
    qps.rho = 1.5;
    qps.max_iters = 60;
    qps.eps_abs = 1e-4;
    QPSolution sol = solver_.solve(P, g, A, l, u, qdd_opt, qps);

    Vec5 tau = s.M * qdd_opt + s.h;
    telem.qp_iters = sol.iters;
    telem.qp_converged = sol.converged;
    telem.tau_norm = tau.norm();
    telem.max_abs_tau = tau.cwiseAbs().maxCoeff();
    return tau;
}

double computeGripperTorque(
    const ArmState& s,
    double grip_q_des,
    double grip_qd_des,
    double kp,
    double kd
) {
    return kp * (grip_q_des - s.grip_q) + kd * (grip_qd_des - s.grip_qd) + s.grip_h;
}

} // namespace so101

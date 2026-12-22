#include "pick_place_fsm.hpp"
#include <iostream>
#include <iomanip>

namespace so101 {

const char* PickPlaceFSM::stateName(FSMState st) {
    switch (st) {
        case FSMState::STOWED:        return "STOWED";
        case FSMState::UNFOLD:        return "UNFOLD";
        case FSMState::SCAN_PLATFORM: return "SCAN_PLATFORM";
        case FSMState::SCAN_RETURN:   return "SCAN_RETURN";
        case FSMState::PRE_GRASP:     return "PRE_GRASP";
        case FSMState::DESCEND:       return "DESCEND";
        case FSMState::CLOSE_GRIPPER: return "CLOSE_GRIPPER";
        case FSMState::LIFT:          return "LIFT";
        case FSMState::MOVE_TO_GOAL:  return "MOVE_TO_GOAL";
        case FSMState::LOWER_TO_GOAL: return "LOWER_TO_GOAL";
        case FSMState::OPEN_GRIPPER:  return "OPEN_GRIPPER";
        case FSMState::RETREAT:       return "RETREAT";
    }
    return "UNKNOWN";
}

void PickPlaceFSM::reset() {
    state_ = FSMState::STOWED;
    state_timer_ = 0.0;
    grasp_latched_ = false;
    platform_visually_locked_ = false;
    rrt_active_ = false;
    last_plan_ = PlanResult();
    qp_osc_.reset();
    grasp_pos_ = Vec3(0.22, 0.0, 0.015);
    goal_surface_ = Vec3(0.15, -0.15, 0.010);
}

void PickPlaceFSM::transitionTo(
    FSMState next,
    const ArmState& s,
    double sim_time,
    const Vec3& cube_pos,
    bool verbose
) {
    if (verbose) {
        std::cout << std::fixed << std::setprecision(4)
                  << "[t=" << sim_time << "s] " << stateName(state_)
                  << " -> " << stateName(next)
                  << " | ee=(" << s.ee_pos.x() << "," << s.ee_pos.y() << "," << s.ee_pos.z() << ")"
                  << " | cube=(" << cube_pos.x() << "," << cube_pos.y() << "," << cube_pos.z() << ")"
                  << " | grip_q=" << s.grip_q << std::endl;
    }

    state_ = next;
    state_timer_ = 0.0;
    rrt_active_ = false;

    const double grasp_z = grasp_pos_.z() + 0.001;
    const double place_z = goal_surface_.z() + kCubeHalfZ + 0.005;
    Eigen::Matrix<double, 1, 1> g0, g1;

    switch (next) {
        case FSMState::UNFOLD: {
            // 若启用视觉扫描，直接展开到高空扫描姿态（越过 0.12m 蓝墙）；否则展开到常规准备姿态
            Vec6 unfold_tgt = enable_scan_ ? highScanJointPose(0.0) : unfoldedJointPose();
            joint_traj_.reset(s.q, unfold_tgt.head<5>(), 1.2);
            g0 << s.grip_q;
            g1 << kGripOpen;
            grip_traj_.reset(g0, g1, 1.2);
            break;
        }
        case FSMState::SCAN_PLATFORM: {
            // 在高空安全高度 (tip_z ~ 0.162m) 水平扫视 pan: 0 -> +1.25 -> -0.60 rad 覆盖左右桌面
            std::vector<Vec5> scan_wps = {
                s.q,
                highScanJointPose(1.25).head<5>(),
                highScanJointPose(-0.60).head<5>()
            };
            rrt_traj_.reset(scan_wps, 0.90, 1.2);
            break;
        }
        case FSMState::SCAN_RETURN:
            // 锁定绿色平台后，保持高空安全高度回正至红方块上方，避免回程撞墙
            joint_traj_.reset(s.q, highScanJointPose(0.0).head<5>(), 1.0);
            break;
        case FSMState::PRE_GRASP:
            cart_traj_.reset(s.ee_pos, Vec3(grasp_pos_.x(), grasp_pos_.y(), kHoverZ), 1.0);
            g0 << s.grip_q;
            g1 << kGripOpen;
            grip_traj_.reset(g0, g1, 0.4);
            break;
        case FSMState::DESCEND:
            cart_traj_.reset(s.ee_pos, Vec3(grasp_pos_.x(), grasp_pos_.y(), grasp_z), 1.2);
            break;
        case FSMState::CLOSE_GRIPPER:
            cart_traj_.reset(Vec3(grasp_pos_.x(), grasp_pos_.y(), grasp_z),
                             Vec3(grasp_pos_.x(), grasp_pos_.y(), grasp_z), 0.8);
            g0 << s.grip_q;
            g1 << kGripClosed;
            grip_traj_.reset(g0, g1, 0.55);
            break;
        case FSMState::LIFT:
            cart_traj_.reset(s.ee_pos, Vec3(grasp_pos_.x(), grasp_pos_.y(), kHoverZ), 1.1);
            break;
        case FSMState::MOVE_TO_GOAL: {
            Vec3 goal_hover(goal_surface_.x(), goal_surface_.y(), kHoverZ);
            if (use_rrt_ && planner_ != nullptr) {
                Vec5 q_goal;
                Vec5 q_seed = s.q;
                q_seed[0] = std::atan2(-goal_hover.y(), goal_hover.x());
                bool ik_ok = planner_->solveCollisionFreeIK(
                    goal_hover, q_seed, s.grip_q, true, q_goal);
                if (ik_ok) {
                    RRTConfig rcfg;
                    last_plan_ = planner_->plan(s.q, q_goal, s.grip_q, true, rcfg);
                    if (last_plan_.success && last_plan_.smooth_path.size() >= 2) {
                        rrt_traj_.reset(last_plan_.smooth_path, 1.25, 0.45);
                        rrt_active_ = true;
                        if (verbose) {
                            std::cout << std::fixed << std::setprecision(2)
                                      << "[RRT-Connect] Planned in " << last_plan_.solve_time_ms
                                      << " ms | nodes=" << last_plan_.nodes_explored
                                      << " | raw_wp=" << last_plan_.raw_path.size()
                                      << " -> smooth_wp=" << last_plan_.smooth_path.size()
                                      << " | traj_T=" << rrt_traj_.totalDuration() << " s"
                                      << std::endl;
                        }
                    }
                }
            }
            if (!rrt_active_) {
                cart_traj_.reset(s.ee_pos, goal_hover, 1.5);
            }
            break;
        }
        case FSMState::LOWER_TO_GOAL:
            cart_traj_.reset(s.ee_pos, Vec3(goal_surface_.x(), goal_surface_.y(), place_z), 1.1);
            break;
        case FSMState::OPEN_GRIPPER:
            cart_traj_.reset(s.ee_pos, s.ee_pos, 0.7);
            g0 << s.grip_q;
            g1 << kGripOpen;
            grip_traj_.reset(g0, g1, 0.35);
            break;
        case FSMState::RETREAT:
            cart_traj_.reset(s.ee_pos, Vec3(s.ee_pos.x(), s.ee_pos.y(), kHoverZ + 0.02), 1.0);
            break;
        case FSMState::STOWED:
            break;
    }
}

FSMOutput PickPlaceFSM::step(
    double dt,
    double sim_time,
    const ArmModel& arm,
    const ArmState& s,
    const Vec3& observed_cube_pos,
    const Vec3& target_surface_pos,
    ControlMode mode,
    bool verbose
) {
    FSMOutput out;
    // 未启用视觉扫描时直接同步外部传入的平台坐标；启用扫描时以视觉锁定结果为主
    if (!enable_scan_ || !platform_visually_locked_) {
        goal_surface_ = target_surface_pos;
    }

    if (mode == ControlMode::GRAVITY_COMP) {
        out.arm_tau = computeGravityCompTorque(s);
        out.grip_tau = s.grip_h;
        out.telem.tau_norm = out.arm_tau.norm();
        out.telem.max_abs_tau = out.arm_tau.cwiseAbs().maxCoeff();
        out.target_pos = s.ee_pos;
        return out;
    }

    state_timer_ += dt;
    const bool use_dynamics = (mode == ControlMode::QP_OSC || mode == ControlMode::OSC);

    // 在进入下降抓取前锁存观测到的红方块位置
    if ((state_ == FSMState::STOWED || state_ == FSMState::UNFOLD || state_ == FSMState::SCAN_RETURN) ||
        (state_ == FSMState::PRE_GRASP && state_timer_ < 0.35)) {
        grasp_pos_ = observed_cube_pos;
        grasp_latched_ = true;
    }

    if (state_ == FSMState::STOWED) {
        Vec5 q_stowed = stowedJointPose().head<5>();
        out.arm_tau = computeJointCTCTorque(
            s, q_stowed, Vec5::Zero(), Vec5::Zero(), ctc_cfg_, use_dynamics);
        out.grip_tau = computeGripperTorque(s, stowedJointPose()[5]);
        out.target_pos = s.ee_pos;
        out.telem.tau_norm = out.arm_tau.norm();
        out.telem.max_abs_tau = out.arm_tau.cwiseAbs().maxCoeff();

        if (state_timer_ >= 0.6) {
            transitionTo(FSMState::UNFOLD, s, sim_time, observed_cube_pos, verbose);
        }
        return out;
    }

    if (state_ == FSMState::UNFOLD) {
        Vec5 qd_pos, qd_vel, qd_acc;
        joint_traj_.sample(state_timer_, qd_pos, qd_vel, qd_acc);
        Eigen::Matrix<double, 1, 1> g_pos, g_vel, g_acc;
        grip_traj_.sample(state_timer_, g_pos, g_vel, g_acc);

        out.arm_tau = computeJointCTCTorque(s, qd_pos, qd_vel, qd_acc, ctc_cfg_, use_dynamics);
        out.grip_tau = computeGripperTorque(s, g_pos[0], g_vel[0]);
        out.target_pos = s.ee_pos;
        out.telem.tau_norm = out.arm_tau.norm();
        out.telem.max_abs_tau = out.arm_tau.cwiseAbs().maxCoeff();

        if (state_timer_ >= 1.35) {
            transitionTo(enable_scan_ ? FSMState::SCAN_PLATFORM : FSMState::PRE_GRASP,
                         s, sim_time, observed_cube_pos, verbose);
        }
        return out;
    }

    if (state_ == FSMState::SCAN_PLATFORM) {
        Vec5 qd_pos, qd_vel, qd_acc;
        rrt_traj_.sample(state_timer_, qd_pos, qd_vel, qd_acc);
        out.arm_tau = computeJointCTCTorque(s, qd_pos, qd_vel, qd_acc, ctc_cfg_, use_dynamics);
        out.grip_tau = computeGripperTorque(s, kGripOpen, 0.0);
        out.target_pos = s.ee_pos;
        out.telem.tau_norm = out.arm_tau.norm();
        out.telem.max_abs_tau = out.arm_tau.cwiseAbs().maxCoeff();

        // 一旦腕部相机稳定锁定绿色平台（或完成全范围扫视），立即高空安全回正
        if ((platform_visually_locked_ && state_timer_ >= 0.6) ||
            state_timer_ >= rrt_traj_.totalDuration() + 0.1) {
            transitionTo(FSMState::SCAN_RETURN, s, sim_time, observed_cube_pos, verbose);
        }
        return out;
    }

    if (state_ == FSMState::SCAN_RETURN) {
        Vec5 qd_pos, qd_vel, qd_acc;
        joint_traj_.sample(state_timer_, qd_pos, qd_vel, qd_acc);
        out.arm_tau = computeJointCTCTorque(s, qd_pos, qd_vel, qd_acc, ctc_cfg_, use_dynamics);
        out.grip_tau = computeGripperTorque(s, kGripOpen, 0.0);
        out.target_pos = s.ee_pos;
        out.telem.tau_norm = out.arm_tau.norm();
        out.telem.max_abs_tau = out.arm_tau.cwiseAbs().maxCoeff();

        if (state_timer_ >= 1.1) {
            transitionTo(FSMState::PRE_GRASP, s, sim_time, observed_cube_pos, verbose);
        }
        return out;
    }

    // RRT-Connect 避障搬运段：多段五次多项式 + 计算力矩控制 (CTC) 精准绕障
    if (state_ == FSMState::MOVE_TO_GOAL && rrt_active_) {
        Vec5 qd_pos, qd_vel, qd_acc;
        rrt_traj_.sample(state_timer_, qd_pos, qd_vel, qd_acc);
        out.arm_tau = computeJointCTCTorque(s, qd_pos, qd_vel, qd_acc, ctc_cfg_, use_dynamics);
        out.grip_tau = computeGripperTorque(s, kGripClosed, 0.0, 90.0, 3.5);
        out.target_pos = planner_ ? planner_->forwardEE(qd_pos, s.grip_q) : s.ee_pos;
        out.in_task_space = true;
        out.telem.pos_err = (out.target_pos - s.ee_pos).norm();
        out.telem.tau_norm = out.arm_tau.norm();
        out.telem.max_abs_tau = out.arm_tau.cwiseAbs().maxCoeff();

        double q_err = (qd_pos - s.q).norm();
        if ((state_timer_ >= rrt_traj_.totalDuration() + 0.15 && q_err < 0.05) ||
            state_timer_ >= rrt_traj_.totalDuration() + 0.8) {
            transitionTo(FSMState::LOWER_TO_GOAL, s, sim_time, observed_cube_pos, verbose);
        }
        return out;
    }

    // 笛卡尔任务空间阶段：根据模式选择 QP-OSC / Khatib OSC / 纯 PD
    out.in_task_space = true;
    TaskTarget target;
    cart_traj_.sample(state_timer_, target.pos, target.vel, target.acc);
    target.approach_dir = Vec3(0.0, 0.0, -1.0);
    target.q_null_nom = s.q;
    target.q_null_nom[4] = 0.0;

    out.target_pos = target.pos;
    if (mode == ControlMode::QP_OSC) {
        out.arm_tau = qp_osc_.computeTorque(s, arm, target, qp_osc_cfg_, out.telem);
    } else {
        out.arm_tau = computeOSCTorque(s, target, osc_cfg_, out.telem, use_dynamics);
    }

    double g_des = kGripOpen;
    double gd_des = 0.0;
    if (state_ == FSMState::CLOSE_GRIPPER || state_ == FSMState::OPEN_GRIPPER) {
        Eigen::Matrix<double, 1, 1> gp, gv, ga;
        grip_traj_.sample(state_timer_, gp, gv, ga);
        g_des = gp[0];
        gd_des = gv[0];
    } else if (state_ == FSMState::LIFT ||
               state_ == FSMState::MOVE_TO_GOAL ||
               state_ == FSMState::LOWER_TO_GOAL) {
        g_des = kGripClosed;
    }
    out.grip_tau = computeGripperTorque(s, g_des, gd_des, 85.0, 3.5);

    const double pos_err = out.telem.pos_err;
    const double rot_err = out.telem.rot_err;
    if (state_ == FSMState::PRE_GRASP &&
        ((state_timer_ >= 1.15 && pos_err < 0.008 && rot_err < 0.08) || state_timer_ >= 2.2)) {
        transitionTo(FSMState::DESCEND, s, sim_time, observed_cube_pos, verbose);
    } else if (state_ == FSMState::DESCEND &&
               ((state_timer_ >= 1.35 && pos_err < 0.006) || state_timer_ >= 2.2)) {
        transitionTo(FSMState::CLOSE_GRIPPER, s, sim_time, observed_cube_pos, verbose);
    } else if (state_ == FSMState::CLOSE_GRIPPER && state_timer_ >= 0.9) {
        transitionTo(FSMState::LIFT, s, sim_time, observed_cube_pos, verbose);
    } else if (state_ == FSMState::LIFT &&
               ((state_timer_ >= 1.25 && pos_err < 0.010) || state_timer_ >= 2.2)) {
        transitionTo(FSMState::MOVE_TO_GOAL, s, sim_time, observed_cube_pos, verbose);
    } else if (state_ == FSMState::MOVE_TO_GOAL &&
               ((state_timer_ >= 1.65 && pos_err < 0.010) || state_timer_ >= 2.6)) {
        transitionTo(FSMState::LOWER_TO_GOAL, s, sim_time, observed_cube_pos, verbose);
    } else if (state_ == FSMState::LOWER_TO_GOAL) {
        bool contact_detected = (state_timer_ >= 0.55) &&
                                ((s.ee_pos.z() - target.pos.z()) > 0.010) &&
                                (s.qd.norm() < 0.25);
        if (contact_detected || (state_timer_ >= 1.25 && pos_err < 0.008) || state_timer_ >= 2.2) {
            transitionTo(FSMState::OPEN_GRIPPER, s, sim_time, observed_cube_pos, verbose);
        }
    } else if (state_ == FSMState::OPEN_GRIPPER && state_timer_ >= 0.7) {
        transitionTo(FSMState::RETREAT, s, sim_time, observed_cube_pos, verbose);
    }

    return out;
}

} // namespace so101

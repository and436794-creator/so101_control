#pragma once

#include "arm_model.hpp"
#include "controllers.hpp"
#include "trajectory.hpp"
#include "rrt_planner.hpp"
#include <vector>

namespace so101 {

// 完全收缩初始姿态（零自碰撞、不触地、夹爪闭合）
inline Vec6 stowedJointPose() {
    Vec6 q;
    q << 0.0, -1.55, 1.50, 0.78, 0.0, 0.0;
    return q;
}

// 展开后的安全准备关节姿态（腕部相机视野直接覆盖红方块区域）
inline Vec6 unfoldedJointPose() {
    Vec6 q;
    q << 0.0, -0.35, 0.35, 1.45, 0.0, 0.85;
    return q;
}

enum class FSMState {
    STOWED = 0,
    UNFOLD,
    PRE_GRASP,
    DESCEND,
    CLOSE_GRIPPER,
    LIFT,
    MOVE_TO_GOAL,
    LOWER_TO_GOAL,
    OPEN_GRIPPER,
    RETREAT
};

struct FSMOutput {
    Vec5 arm_tau = Vec5::Zero();
    double grip_tau = 0.0;
    ControlTelemetry telem;
    Vec3 target_pos = Vec3::Zero();
    bool in_task_space = false;
};

// 全栈任务状态机：五次多项式轨迹 + 关节 CTC + 约束 QP-OSC / Khatib OSC + 双向 RRT-Connect 避障 + 阻抗接触检测
class PickPlaceFSM {
public:
    void reset();
    void setPlanner(RRTConnectPlanner* planner) { planner_ = planner; }
    void setUseRRT(bool enable) { use_rrt_ = enable; }
    bool useRRT() const { return use_rrt_; }

    FSMOutput step(
        double dt,
        double sim_time,
        const ArmModel& arm,
        const ArmState& s,
        const Vec3& observed_cube_pos,
        const Vec3& target_surface_pos,
        ControlMode mode,
        bool verbose = false
    );

    FSMState state() const { return state_; }
    static const char* stateName(FSMState st);

    const PlanResult& lastPlan() const { return last_plan_; }
    OSCConfig& oscConfig() { return osc_cfg_; }
    QPOSCConfig& qpOscConfig() { return qp_osc_cfg_; }
    JointCTCConfig& ctcConfig() { return ctc_cfg_; }

private:
    void transitionTo(FSMState next, const ArmState& s, double sim_time, const Vec3& cube_pos, bool verbose);

    FSMState state_ = FSMState::STOWED;
    double state_timer_ = 0.0;
    bool grasp_latched_ = false;
    Vec3 grasp_pos_ = Vec3(0.22, 0.0, 0.015);
    Vec3 goal_surface_ = Vec3(0.15, -0.15, 0.010);

    RRTConnectPlanner* planner_ = nullptr;
    bool use_rrt_ = true;
    bool rrt_active_ = false;
    PlanResult last_plan_;

    QuinticTrajectory<5> joint_traj_;
    MultiSegmentQuintic<5> rrt_traj_;
    QuinticTrajectory<3> cart_traj_;
    QuinticTrajectory<1> grip_traj_;

    QPOSCController qp_osc_;
    OSCConfig osc_cfg_;
    QPOSCConfig qp_osc_cfg_;
    JointCTCConfig ctc_cfg_;

    static constexpr double kCubeHalfZ  = 0.015;
    static constexpr double kHoverZ     = 0.095;
    static constexpr double kGripOpen   = 0.85;
    static constexpr double kGripClosed = 0.02;
};

} // namespace so101

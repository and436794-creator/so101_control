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

// 展开后的安全准备关节姿态
inline Vec6 unfoldedJointPose() {
    Vec6 q;
    q << 0.0, -0.35, 0.35, 1.45, 0.0, 0.85;
    return q;
}

// 高空安全扫描姿态（末端高度 ~0.162m，全程越过 0.12m 蓝色障碍墙且腕部相机视野覆盖桌面）
inline Vec6 highScanJointPose(double pan_rad) {
    Vec6 q;
    q << pan_rad, -0.55, 0.05, 1.45, 0.0, 0.85;
    return q;
}

enum class FSMState {
    STOWED = 0,
    UNFOLD,
    SCAN_PLATFORM,   // 主动旋转扫描桌面，用腕部 RGB-D 视觉寻找绿色放置台
    SCAN_RETURN,     // 扫描锁定后高空安全回正至红方块上方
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

// 全栈任务状态机：完全收缩 -> 展开 -> 主动视觉扫描平台 -> 抓取 -> RRT-Connect 避障 -> 阻抗接触落放
class PickPlaceFSM {
public:
    void reset();
    void setPlanner(RRTConnectPlanner* planner) { planner_ = planner; }
    void setUseRRT(bool enable) { use_rrt_ = enable; }
    bool useRRT() const { return use_rrt_; }

    // 启用主动视觉扫描放置台（GUI 视觉模式下默认开启，无头 benchmark 可关闭以加速测试）
    void setEnablePlatformScan(bool enable) { enable_scan_ = enable; }
    bool enablePlatformScan() const { return enable_scan_; }

    // 通知状态机：腕部视觉已稳定锁定绿色放置台坐标，可提前结束扫描返回
    void notifyPlatformDetected(const Vec3& detected_surface_pos) {
        platform_visually_locked_ = true;
        goal_surface_ = detected_surface_pos;
    }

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
    bool enable_scan_ = false;
    bool platform_visually_locked_ = false;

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

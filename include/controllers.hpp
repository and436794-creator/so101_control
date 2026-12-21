#pragma once

#include "arm_model.hpp"
#include "qp_solver.hpp"

namespace so101 {

enum class ControlMode {
    QP_OSC,       // 带硬约束（力矩限位 + 速度限位 + 二阶 CBF 关节限位）的实时加速度级 QP-OSC（核心亮点）
    OSC,          // 解析 Khatib 操作空间阻抗控制 + 动力学一致零空间投影 + 动力学前馈
    PURE_PD,      // 无动力学前馈的纯雅可比转置/关节 PD 对比基线
    GRAVITY_COMP  // 纯重力与阻尼补偿自由漂浮模式
};

struct OSCConfig {
    // 操作空间位置刚度/阻尼（临界阻尼 Kd = 2 * sqrt(Kp)）
    double kp_pos = 650.0;
    double kd_pos = 51.0;
    // 操作空间姿态刚度/阻尼（约束末端垂直向下）
    double kp_rot = 400.0;
    double kd_rot = 40.0;
    // 动力学一致零空间姿态正则化（约束冗余自由度 wrist_roll 与关节舒适区）
    double kp_null = 35.0;
    double kd_null = 12.0;
    // 操作空间惯量矩阵阻尼（防止奇异点附近 Lambda 数值爆炸）
    double lambda_reg = 1e-4;
    // 是否启用 -\dot{J}\dot{q} 科氏加速度前馈项
    bool use_jdot_qd = true;
};

struct QPOSCConfig {
    // 任务跟踪加速度指令带宽
    double kp_pos = 650.0;
    double kd_pos = 51.0;
    double kp_rot = 400.0;
    double kd_rot = 40.0;
    // QP 目标函数权重：位置 > 姿态 > 零空间回中 > 力矩最小化
    double w_pos = 500.0;
    double w_rot = 25.0;
    double w_null = 0.04;
    double w_tau = 2e-4;
    // 零空间参考 PD
    double kp_null = 35.0;
    double kd_null = 12.0;
    // 硬物理约束参数
    double qd_max = 3.5;      // 关节最大角速度硬约束 (rad/s)
    double vel_dt = 0.04;     // 速度约束前瞻时间窗 (s)
    double cbf_kp = 60.0;     // 二阶控制屏障函数 (CBF) 关节限位刚度
    double cbf_kd = 16.0;     // 二阶 CBF 阻尼 (2*sqrt(60) ~ 15.5)
    double q_margin = 0.03;   // 距离硬件限位的安全缓冲角 (rad)
    bool use_jdot_qd = true;
};

struct JointCTCConfig {
    double kp = 220.0;
    double kd = 30.0; // ~ 2 * sqrt(220) 临界阻尼
};

struct TaskTarget {
    Vec3 pos = Vec3::Zero();
    Vec3 vel = Vec3::Zero();
    Vec3 acc = Vec3::Zero();
    Vec3 approach_dir = Vec3(0.0, 0.0, -1.0); // 期望夹爪 -Z 轴朝向
    Vec5 q_null_nom = Vec5::Zero();           // 零空间期望参考关节姿态
};

struct ControlTelemetry {
    double pos_err = 0.0;
    double rot_err = 0.0;
    double tau_norm = 0.0;
    double max_abs_tau = 0.0;
    int qp_iters = 0;
    bool qp_converged = true;
};

// 1. 纯重力/科氏力/阻尼前馈补偿：tau = h(q, qd)
Vec5 computeGravityCompTorque(const ArmState& s);

// 2. 关节空间计算力矩控制 (CTC): tau = M(q) * (qdd_d + Kp*(q_d - q) + Kd*(qd_d - qd)) + h(q, qd)
Vec5 computeJointCTCTorque(
    const ArmState& s,
    const Vec5& q_des,
    const Vec5& qd_des,
    const Vec5& qdd_des,
    const JointCTCConfig& cfg,
    bool with_dynamics_ff = true
);

// 3. 解析 Khatib 操作空间控制 (OSC) + 笛卡尔阻抗 + 动力学一致零空间投影
Vec5 computeOSCTorque(
    const ArmState& s,
    const TaskTarget& target,
    const OSCConfig& cfg,
    ControlTelemetry& telem,
    bool with_dynamics = true
);

// 4. 加速度级约束二次规划操作空间控制器 (QP-OSC / 类人形 WBC 架构):
//    决策变量 qdd in R^5:
//      min  0.5*||J*qdd + Jdot*qd - xdd_cmd||^2_{W_task}
//         + 0.5*||qdd - qdd_null||^2_{W_null}
//         + 0.5*w_tau*||M*qdd + h||^2
//      s.t. l_qdd <= qdd <= u_qdd              (二阶 CBF 关节限位 ∩ 关节速度限位)
//           -tau_max <= M*qdd + h <= +tau_max  (精确执行器力矩硬限位)
//    输出力矩: tau = M * qdd* + h
class QPOSCController {
public:
    void reset() { solver_.resetWarmStart(); }

    Vec5 computeTorque(
        const ArmState& s,
        const ArmModel& arm,
        const TaskTarget& target,
        const QPOSCConfig& cfg,
        ControlTelemetry& telem
    );

private:
    ADMMQPSolver<5, 10> solver_;
};

// 5. 夹爪力矩/阻抗控制（平顺夹紧、无暴力撞击）
double computeGripperTorque(
    const ArmState& s,
    double grip_q_des,
    double grip_qd_des = 0.0,
    double kp = 65.0,
    double kd = 3.0
);

} // namespace so101

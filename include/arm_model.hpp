#pragma once

#include <Eigen/Dense>
#include <mujoco/mujoco.h>
#include <vector>

namespace so101 {

using Vec3 = Eigen::Vector3d;
using Vec5 = Eigen::Matrix<double, 5, 1>;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat3 = Eigen::Matrix3d;
using Mat5 = Eigen::Matrix<double, 5, 5>;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Mat6x5 = Eigen::Matrix<double, 6, 5>;
using Mat5x6 = Eigen::Matrix<double, 5, 6>;

// 机器人实时运动学与动力学状态快照（固定大小 Eigen 矩阵，控制循环内零堆内存分配）
struct ArmState {
    Vec5 q = Vec5::Zero();           // 5 轴机械臂关节角
    Vec5 qd = Vec5::Zero();          // 5 轴机械臂关节角速度
    double grip_q = 0.0;             // 夹爪关节角
    double grip_qd = 0.0;            // 夹爪关节速度

    Vec3 ee_pos = Vec3::Zero();      // 末端夹持中心 site 世界位置
    Mat3 ee_rot = Mat3::Identity();  // 末端夹持中心 site 世界旋转矩阵

    Mat5 M = Mat5::Identity();       // 5x5 关节空间质量/惯量矩阵 M(q)（含 armature）
    Vec5 h = Vec5::Zero();           // 非线性偏置力矩 h(q,qd) = C(q,qd)*qd + G(q) + damping*qd
    double grip_h = 0.0;             // 夹爪非线性偏置 + 阻尼补偿

    Mat6x5 J = Mat6x5::Zero();       // 末端 6x5 几何雅可比 [J_pos; J_rot]
    Vec6 Jdot_qd = Vec6::Zero();     // 雅可比时间导数项 \dot{J} \dot{q}（用于完整二阶 OSC）
};

// MuJoCo 运动学与动力学提取接口（预分配全部工作缓冲，满足实时控制零分配规范）
class ArmModel {
public:
    ArmModel() = default;
    bool init(const mjModel* m, const char* ee_site_name = "grasp_center");

    // 从当前 mjData 提取完整运动学与动力学量（需在 mj_step 之前调用，或配合 mj_forward）
    void update(const mjModel* m, const mjData* d, ArmState& state);

    // 施加 5 轴机械臂力矩 + 夹爪力矩（带安全限幅）
    void applyTorque(const mjModel* m, mjData* d, const Vec5& arm_tau, double grip_tau) const;

    // 设置初始关节状态
    void setJointState(mjData* d, const Vec6& q_init) const;

    int eeSiteId() const { return ee_site_id_; }
    int jntId(int i) const { return jnt_id_[i]; }
    int qposAdr(int i) const { return qpos_adr_[i]; }
    int dofAdr(int i) const { return dof_adr_[i]; }
    int actId(int i) const { return act_id_[i]; }
    const Vec5& qMin() const { return q_min_; }
    const Vec5& qMax() const { return q_max_; }
    const Vec5& tauLimit() const { return tau_limit_; }
    double gripTauLimit() const { return grip_tau_limit_; }

private:
    int jnt_id_[6] = {-1, -1, -1, -1, -1, -1};
    int qpos_adr_[6] = {0};
    int dof_adr_[6] = {0};
    int act_id_[6] = {-1, -1, -1, -1, -1, -1};
    int ee_site_id_ = -1;

    Vec5 q_min_ = Vec5::Zero();
    Vec5 q_max_ = Vec5::Zero();
    Vec5 tau_limit_ = Vec5::Constant(3.35);
    double grip_tau_limit_ = 1.20;

    // 预分配缓冲区（避免 500Hz 控制循环中反复 new/delete）
    std::vector<double> jacp_buf_;
    std::vector<double> jacr_buf_;
    std::vector<double> M_full_buf_;
    Mat6x5 J_prev_ = Mat6x5::Zero();
    Vec6 Jdot_qd_filt_ = Vec6::Zero();
    bool has_prev_J_ = false;
};

} // namespace so101

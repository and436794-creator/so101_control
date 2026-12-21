#pragma once

#include "arm_model.hpp"
#include <vector>

namespace so101 {

struct RRTConfig {
    int max_iterations = 2000;
    double step_size = 0.16;        // 单步扩展步长 (rad)
    double edge_resolution = 0.04;  // 边碰撞检测采样间距 (rad)
    int shortcut_iters = 100;       // 路径剪枝平滑迭代次数
    double obstacle_margin = 0.048; // 末端及搬运方块对障碍墙的额外安全裕度 (m)
    double link_margin = 0.028;     // 机械臂连杆对障碍墙的额外安全裕度 (m)
    unsigned int seed = 42;
};

struct PlanResult {
    bool success = false;
    std::vector<Vec5> raw_path;      // RRT-Connect 原始关节路径
    std::vector<Vec5> smooth_path;   // 剪枝平滑后的关节路径
    std::vector<Vec3> ee_vis_points; // 用于 3D 视口可视化的平滑末端路径点
    double solve_time_ms = 0.0;
    int nodes_explored = 0;
};

// 基于 MuJoCo 精确碰撞检测的关节空间双向 RRT-Connect 避障规划器 + 随机剪枝平滑器
class RRTConnectPlanner {
public:
    RRTConnectPlanner();
    ~RRTConnectPlanner();

    RRTConnectPlanner(const RRTConnectPlanner&) = delete;
    RRTConnectPlanner& operator=(const RRTConnectPlanner&) = delete;

    bool init(const mjModel* m, const ArmModel& arm);

    // 给定目标末端笛卡尔位置（末端垂直向下、wrist_roll=0），求解无碰撞目标关节配置
    bool solveCollisionFreeIK(
        const Vec3& target_ee_pos,
        const Vec5& q_seed,
        double grip_q,
        bool carrying_cube,
        Vec5& q_out
    );

    // 双向 RRT-Connect 避障规划 + Shortcut 路径剪枝平滑
    PlanResult plan(
        const Vec5& q_start,
        const Vec5& q_goal,
        double grip_q,
        bool carrying_cube,
        const RRTConfig& cfg = RRTConfig()
    );

    // 单点碰撞与安全裕度检测（含机器人自碰撞、触地、撞障碍墙及搬运方块碰障检测）
    bool isStateValid(
        const Vec5& q,
        double grip_q,
        bool carrying_cube,
        const RRTConfig& cfg
    );

    // 线段连续碰撞检测
    bool isEdgeValid(
        const Vec5& q_a,
        const Vec5& q_b,
        double grip_q,
        bool carrying_cube,
        const RRTConfig& cfg
    );

    // 给定关节角计算末端世界坐标（用于路径可视化）
    Vec3 forwardEE(const Vec5& q, double grip_q);

private:
    struct Node {
        Vec5 q;
        int parent = -1;
    };

    enum class ExtendStatus { TRAPPED, ADVANCED, REACHED };

    ExtendStatus extendTree(
        std::vector<Node>& tree,
        const Vec5& q_target,
        double grip_q,
        bool carrying_cube,
        const RRTConfig& cfg,
        int& new_idx
    );

    ExtendStatus connectTree(
        std::vector<Node>& tree,
        const Vec5& q_target,
        double grip_q,
        bool carrying_cube,
        const RRTConfig& cfg,
        int& reached_idx
    );

    std::vector<Vec5> shortcutPath(
        const std::vector<Vec5>& path,
        double grip_q,
        bool carrying_cube,
        const RRTConfig& cfg
    );

    const mjModel* m_ = nullptr;
    mjData* d_plan_ = nullptr; // 独立规划用 mjData，避免污染仿真状态
    const ArmModel* arm_ = nullptr;

    int cube_body_id_ = -1;
    int cube_jnt_qposadr_ = -1;
    int cube_geom_id_ = -1;
    int obs_geom_id_ = -1;
    int floor_geom_id_ = -1;
    int plat_geom_id_ = -1;
    int wrist_body_id_ = -1;
    int gripper_body_id_ = -1;
    int lower_arm_body_id_ = -1;
    int cam_body_id_ = -1;

    // 障碍墙包围盒（从模型中动态读取，避免硬编码）
    bool has_obstacle_ = false;
    Vec3 obs_min_ = Vec3::Zero();
    Vec3 obs_max_ = Vec3::Zero();

    std::vector<double> jacp_buf_;
    std::vector<double> jacr_buf_;
};

} // namespace so101

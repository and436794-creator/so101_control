#include "rrt_planner.hpp"
#include <random>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <iostream>

namespace so101 {

RRTConnectPlanner::RRTConnectPlanner() = default;

RRTConnectPlanner::~RRTConnectPlanner() {
    if (d_plan_) {
        mj_deleteData(d_plan_);
        d_plan_ = nullptr;
    }
}

bool RRTConnectPlanner::init(const mjModel* m, const ArmModel& arm) {
    m_ = m;
    arm_ = &arm;
    if (d_plan_) {
        mj_deleteData(d_plan_);
    }
    d_plan_ = mj_makeData(m_);
    if (!d_plan_) return false;

    cube_body_id_    = mj_name2id(m_, mjOBJ_BODY, "red_cube");
    cube_geom_id_    = mj_name2id(m_, mjOBJ_GEOM, "red_cube_geom");
    obs_geom_id_     = mj_name2id(m_, mjOBJ_GEOM, "obstacle_wall_geom");
    floor_geom_id_   = mj_name2id(m_, mjOBJ_GEOM, "floor");
    plat_geom_id_    = mj_name2id(m_, mjOBJ_GEOM, "target_platform_geom");
    wrist_body_id_   = mj_name2id(m_, mjOBJ_BODY, "wrist");
    gripper_body_id_ = mj_name2id(m_, mjOBJ_BODY, "gripper");
    lower_arm_body_id_ = mj_name2id(m_, mjOBJ_BODY, "lower_arm");
    cam_body_id_     = mj_name2id(m_, mjOBJ_BODY, "wrist_camera");

    if (cube_body_id_ >= 0 && m_->body_jntnum[cube_body_id_] > 0) {
        int jid = m_->body_jntadr[cube_body_id_];
        cube_jnt_qposadr_ = m_->jnt_qposadr[jid];
    }

    // 读取障碍墙世界坐标与尺寸以构建带安全裕度的 AABB 保护区
    mj_forward(m_, d_plan_);
    if (obs_geom_id_ >= 0) {
        has_obstacle_ = true;
        Vec3 c(d_plan_->geom_xpos[3 * obs_geom_id_ + 0],
               d_plan_->geom_xpos[3 * obs_geom_id_ + 1],
               d_plan_->geom_xpos[3 * obs_geom_id_ + 2]);
        Vec3 hs(m_->geom_size[3 * obs_geom_id_ + 0],
                m_->geom_size[3 * obs_geom_id_ + 1],
                m_->geom_size[3 * obs_geom_id_ + 2]);
        obs_min_ = c - hs;
        obs_max_ = c + hs;
    }

    jacp_buf_.assign(3 * m_->nv, 0.0);
    jacr_buf_.assign(3 * m_->nv, 0.0);
    return true;
}

Vec3 RRTConnectPlanner::forwardEE(const Vec5& q, double grip_q) {
    for (int i = 0; i < 5; ++i) d_plan_->qpos[arm_->qposAdr(i)] = q[i];
    d_plan_->qpos[arm_->qposAdr(5)] = grip_q;
    mj_kinematics(m_, d_plan_);
    const double* p = d_plan_->site_xpos + 3 * arm_->eeSiteId();
    return Vec3(p[0], p[1], p[2]);
}

bool RRTConnectPlanner::isStateValid(
    const Vec5& q,
    double grip_q,
    bool carrying_cube,
    const RRTConfig& cfg
) {
    // 1. 关节限位检查
    const Vec5& lo = arm_->qMin();
    const Vec5& hi = arm_->qMax();
    for (int i = 0; i < 5; ++i) {
        if (q[i] < lo[i] + 0.02 || q[i] > hi[i] - 0.02) return false;
    }

    // 2. 写入候选关节角并计算运动学
    for (int i = 0; i < 5; ++i) d_plan_->qpos[arm_->qposAdr(i)] = q[i];
    d_plan_->qpos[arm_->qposAdr(5)] = grip_q;
    mj_kinematics(m_, d_plan_);

    const double* ep = d_plan_->site_xpos + 3 * arm_->eeSiteId();
    const double* em = d_plan_->site_xmat + 9 * arm_->eeSiteId();
    Vec3 ee_pos(ep[0], ep[1], ep[2]);
    Vec3 z_cur(-em[2], -em[5], -em[8]); // 夹爪指向方向 (-Z)

    // 3. 搬运方块时约束夹爪大致朝下（防倒扣甩飞方块）并远离地面
    if (carrying_cube) {
        if (z_cur.z() > -0.45) return false;
        if (ee_pos.z() < 0.035) return false;
    } else {
        if (ee_pos.z() < 0.012) return false;
    }

    // 4. 将被抓方块同步放置到夹爪位置（若未搬运则移到远处，避免误触发碰撞）
    if (cube_jnt_qposadr_ >= 0) {
        if (carrying_cube) {
            Vec3 cube_held = ee_pos + Vec3(0.0, 0.0, -0.018);
            d_plan_->qpos[cube_jnt_qposadr_ + 0] = cube_held.x();
            d_plan_->qpos[cube_jnt_qposadr_ + 1] = cube_held.y();
            d_plan_->qpos[cube_jnt_qposadr_ + 2] = cube_held.z();
        } else {
            d_plan_->qpos[cube_jnt_qposadr_ + 0] = 5.0;
            d_plan_->qpos[cube_jnt_qposadr_ + 1] = 5.0;
            d_plan_->qpos[cube_jnt_qposadr_ + 2] = 0.5;
        }
        d_plan_->qpos[cube_jnt_qposadr_ + 3] = 1.0;
        d_plan_->qpos[cube_jnt_qposadr_ + 4] = 0.0;
        d_plan_->qpos[cube_jnt_qposadr_ + 5] = 0.0;
        d_plan_->qpos[cube_jnt_qposadr_ + 6] = 0.0;
        mj_kinematics(m_, d_plan_);
    }

    // 5. 障碍墙膨胀安全裕度快速检查（水平裕度保护起终点净空，顶部垂直裕度防被抓方块擦墙）
    if (has_obstacle_) {
        auto hitsInflatedObs = [&](const Vec3& pt, double m_xy, double m_z) {
            return (pt.x() >= obs_min_.x() - m_xy && pt.x() <= obs_max_.x() + m_xy &&
                    pt.y() >= obs_min_.y() - m_xy && pt.y() <= obs_max_.y() + m_xy &&
                    pt.z() >= obs_min_.z() - m_z  && pt.z() <= obs_max_.z() + m_z);
        };
        double xy_m = 0.030;
        double z_m  = carrying_cube ? 0.085 : 0.045;
        if (hitsInflatedObs(ee_pos, xy_m, z_m)) return false;
        if (carrying_cube && hitsInflatedObs(ee_pos + Vec3(0.0, 0.0, -0.018), xy_m, z_m)) return false;
        if (gripper_body_id_ >= 0) {
            const double* gp = d_plan_->xpos + 3 * gripper_body_id_;
            if (hitsInflatedObs(Vec3(gp[0], gp[1], gp[2]), 0.025, 0.025)) return false;
        }
        if (wrist_body_id_ >= 0) {
            const double* wp = d_plan_->xpos + 3 * wrist_body_id_;
            if (hitsInflatedObs(Vec3(wp[0], wp[1], wp[2]), 0.020, 0.020)) return false;
        }
        if (lower_arm_body_id_ >= 0) {
            const double* lp = d_plan_->xpos + 3 * lower_arm_body_id_;
            if (hitsInflatedObs(Vec3(lp[0], lp[1], lp[2]), 0.020, 0.020)) return false;
        }
        if (cam_body_id_ >= 0) {
            const double* cp = d_plan_->xpos + 3 * cam_body_id_;
            if (hitsInflatedObs(Vec3(cp[0], cp[1], cp[2]), 0.025, 0.030)) return false;
        }
    }

    // 6. MuJoCo 完整 3D 精确碰撞检测（覆盖所有连杆、相机支架、夹爪、障碍墙、地面与自碰撞）
    mj_collision(m_, d_plan_);
    for (int c = 0; c < d_plan_->ncon; ++c) {
        int g1 = d_plan_->contact[c].geom1;
        int g2 = d_plan_->contact[c].geom2;
        // 搬运方块时，忽略方块与夹爪自身指面的合法夹持接触，但严禁方块碰障碍墙/地面/平台
        bool involves_cube = (g1 == cube_geom_id_ || g2 == cube_geom_id_);
        if (involves_cube) {
            int other = (g1 == cube_geom_id_) ? g2 : g1;
            if (other == obs_geom_id_ || other == floor_geom_id_ || other == plat_geom_id_) {
                return false;
            }
            continue;
        }
        // 机械臂任意部位与障碍墙/地面/平台/自身的碰撞均视为无效状态
        if (d_plan_->contact[c].dist < 0.002) {
            return false;
        }
    }
    return true;
}

bool RRTConnectPlanner::isEdgeValid(
    const Vec5& q_a,
    const Vec5& q_b,
    double grip_q,
    bool carrying_cube,
    const RRTConfig& cfg
) {
    double dist = (q_b - q_a).norm();
    int steps = std::max(1, static_cast<int>(std::ceil(dist / cfg.edge_resolution)));
    for (int i = 1; i <= steps; ++i) {
        double alpha = static_cast<double>(i) / steps;
        Vec5 q_mid = q_a + alpha * (q_b - q_a);
        if (!isStateValid(q_mid, grip_q, carrying_cube, cfg)) {
            return false;
        }
    }
    return true;
}

bool RRTConnectPlanner::solveCollisionFreeIK(
    const Vec3& target_ee_pos,
    const Vec5& q_seed,
    double grip_q,
    bool carrying_cube,
    Vec5& q_out
) {
    Vec5 q = q_seed;
    const Vec5& lo = arm_->qMin();
    const Vec5& hi = arm_->qMax();
    const Vec3 z_des(0.0, 0.0, -1.0);
    const double w_rot = 0.15;
    const double lambda = 0.03;

    for (int iter = 0; iter < 150; ++iter) {
        for (int i = 0; i < 5; ++i) d_plan_->qpos[arm_->qposAdr(i)] = q[i];
        d_plan_->qpos[arm_->qposAdr(5)] = grip_q;
        mj_kinematics(m_, d_plan_);

        const double* ep = d_plan_->site_xpos + 3 * arm_->eeSiteId();
        const double* em = d_plan_->site_xmat + 9 * arm_->eeSiteId();
        Vec3 ee_pos(ep[0], ep[1], ep[2]);
        Vec3 z_cur(-em[2], -em[5], -em[8]);

        Vec3 e_pos = target_ee_pos - ee_pos;
        Vec3 e_rot = z_cur.cross(z_des);
        if (e_pos.norm() < 5e-4 && e_rot.norm() < 5e-3 && std::fabs(q[4]) < 0.02) {
            break;
        }

        mj_jacSite(m_, d_plan_, jacp_buf_.data(), jacr_buf_.data(), arm_->eeSiteId());
        Mat6x5 J;
        for (int c = 0; c < 5; ++c) {
            int dc = arm_->dofAdr(c);
            for (int r = 0; r < 3; ++r) {
                J(r, c)     = jacp_buf_[r * m_->nv + dc];
                J(3 + r, c) = w_rot * jacr_buf_[r * m_->nv + dc];
            }
        }
        Vec6 err;
        err.head<3>() = e_pos;
        err.tail<3>() = w_rot * e_rot;

        Mat5 H = J.transpose() * J + (lambda * lambda) * Mat5::Identity();
        Vec5 g = J.transpose() * err;
        H(4, 4) += 0.005;
        g[4] += 0.005 * (0.0 - q[4]);

        Vec5 dq = H.ldlt().solve(g);
        for (int i = 0; i < 5; ++i) {
            dq[i] = std::clamp(dq[i], -0.15, 0.15);
            q[i] = std::clamp(q[i] + 0.6 * dq[i], lo[i] + 0.025, hi[i] - 0.025);
        }
    }

    q_out = q;
    RRTConfig check_cfg;
    check_cfg.obstacle_margin = 0.010;
    check_cfg.link_margin = 0.005;
    return isStateValid(q_out, grip_q, carrying_cube, check_cfg);
}

RRTConnectPlanner::ExtendStatus RRTConnectPlanner::extendTree(
    std::vector<Node>& tree,
    const Vec5& q_target,
    double grip_q,
    bool carrying_cube,
    const RRTConfig& cfg,
    int& new_idx
) {
    // 最近邻搜索
    int nearest = 0;
    double best_d2 = (tree[0].q - q_target).squaredNorm();
    for (int i = 1; i < static_cast<int>(tree.size()); ++i) {
        double d2 = (tree[i].q - q_target).squaredNorm();
        if (d2 < best_d2) {
            best_d2 = d2;
            nearest = i;
        }
    }

    Vec5 diff = q_target - tree[nearest].q;
    double dist = diff.norm();
    Vec5 q_new;
    ExtendStatus status;
    if (dist <= cfg.step_size) {
        q_new = q_target;
        status = ExtendStatus::REACHED;
    } else {
        q_new = tree[nearest].q + (cfg.step_size / dist) * diff;
        status = ExtendStatus::ADVANCED;
    }

    if (!isEdgeValid(tree[nearest].q, q_new, grip_q, carrying_cube, cfg)) {
        return ExtendStatus::TRAPPED;
    }

    new_idx = static_cast<int>(tree.size());
    tree.push_back({q_new, nearest});
    return status;
}

RRTConnectPlanner::ExtendStatus RRTConnectPlanner::connectTree(
    std::vector<Node>& tree,
    const Vec5& q_target,
    double grip_q,
    bool carrying_cube,
    const RRTConfig& cfg,
    int& reached_idx
) {
    ExtendStatus s;
    do {
        s = extendTree(tree, q_target, grip_q, carrying_cube, cfg, reached_idx);
    } while (s == ExtendStatus::ADVANCED);
    return s;
}

std::vector<Vec5> RRTConnectPlanner::shortcutPath(
    const std::vector<Vec5>& path,
    double grip_q,
    bool carrying_cube,
    const RRTConfig& cfg
) {
    if (path.size() <= 2) return path;
    std::vector<Vec5> res = path;
    std::mt19937 rng(cfg.seed + 1337);

    for (int it = 0; it < cfg.shortcut_iters && res.size() > 2; ++it) {
        std::uniform_int_distribution<size_t> dist_idx(0, res.size() - 1);
        size_t i = dist_idx(rng);
        size_t j = dist_idx(rng);
        if (i > j) std::swap(i, j);
        if (j <= i + 1) continue;

        if (isEdgeValid(res[i], res[j], grip_q, carrying_cube, cfg)) {
            res.erase(res.begin() + static_cast<long>(i + 1),
                      res.begin() + static_cast<long>(j));
        }
    }
    return res;
}

PlanResult RRTConnectPlanner::plan(
    const Vec5& q_start,
    const Vec5& q_goal,
    double grip_q,
    bool carrying_cube,
    const RRTConfig& cfg
) {
    auto t0 = std::chrono::steady_clock::now();
    PlanResult result;

    // 快速直连检测：若起终点连线本身无碰撞则直接返回
    if (isEdgeValid(q_start, q_goal, grip_q, carrying_cube, cfg)) {
        result.success = true;
        result.raw_path = {q_start, q_goal};
        result.smooth_path = {q_start, q_goal};
    } else {
        std::vector<Node> tree_a;
        std::vector<Node> tree_b;
        tree_a.reserve(cfg.max_iterations);
        tree_b.reserve(cfg.max_iterations);
        tree_a.push_back({q_start, -1});
        tree_b.push_back({q_goal, -1});

        std::mt19937 rng(cfg.seed);
        const Vec5& lo = arm_->qMin();
        const Vec5& hi = arm_->qMax();
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        bool swapped = false;
        int connect_a = -1, connect_b = -1;

        for (int iter = 0; iter < cfg.max_iterations; ++iter) {
            Vec5 q_rand;
            // 在起终点包络 + 全局空间混合采样，加速绕过障碍墙上方收敛
            if (u01(rng) < 0.15) {
                q_rand = swapped ? q_start : q_goal;
            } else {
                for (int j = 0; j < 4; ++j) {
                    q_rand[j] = lo[j] + 0.04 + u01(rng) * (hi[j] - lo[j] - 0.08);
                }
                // 搬运时约束 wrist_roll 在小范围内采样，保持夹爪和相机朝向稳定
                q_rand[4] = (u01(rng) - 0.5) * 0.4;
            }

            int idx_a = -1;
            if (extendTree(tree_a, q_rand, grip_q, carrying_cube, cfg, idx_a) != ExtendStatus::TRAPPED) {
                int idx_b = -1;
                if (connectTree(tree_b, tree_a[idx_a].q, grip_q, carrying_cube, cfg, idx_b) == ExtendStatus::REACHED) {
                    connect_a = idx_a;
                    connect_b = idx_b;
                    result.success = true;
                    break;
                }
            }
            std::swap(tree_a, tree_b);
            swapped = !swapped;
        }

        result.nodes_explored = static_cast<int>(tree_a.size() + tree_b.size());

        if (result.success) {
            // 回溯拼接从 q_start 到 q_goal 的完整路径
            if (swapped) {
                std::swap(tree_a, tree_b);
                std::swap(connect_a, connect_b);
            }
            std::vector<Vec5> path_a;
            for (int cur = connect_a; cur >= 0; cur = tree_a[cur].parent) {
                path_a.push_back(tree_a[cur].q);
            }
            std::reverse(path_a.begin(), path_a.end());

            std::vector<Vec5> path_b;
            for (int cur = tree_b[connect_b].parent; cur >= 0; cur = tree_b[cur].parent) {
                path_b.push_back(tree_b[cur].q);
            }

            result.raw_path = path_a;
            result.raw_path.insert(result.raw_path.end(), path_b.begin(), path_b.end());
            result.smooth_path = shortcutPath(result.raw_path, grip_q, carrying_cube, cfg);
        }
    }

    // 生成密集 3D 末端路径点供 GUI 渲染可视化
    if (result.success && result.smooth_path.size() >= 2) {
        const int sub_samples = 12;
        for (size_t i = 0; i + 1 < result.smooth_path.size(); ++i) {
            for (int k = 0; k < sub_samples; ++k) {
                double a = static_cast<double>(k) / sub_samples;
                Vec5 qm = result.smooth_path[i] + a * (result.smooth_path[i + 1] - result.smooth_path[i]);
                result.ee_vis_points.push_back(forwardEE(qm, grip_q));
            }
        }
        result.ee_vis_points.push_back(forwardEE(result.smooth_path.back(), grip_q));
    }

    auto t1 = std::chrono::steady_clock::now();
    result.solve_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return result;
}

} // namespace so101

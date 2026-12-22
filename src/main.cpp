#include <iostream>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <cstring>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>

#include "arm_model.hpp"
#include "controllers.hpp"
#include "rrt_planner.hpp"
#include "vision_detector.hpp"
#include "pick_place_fsm.hpp"

using namespace so101;

namespace {

mjModel* g_m = nullptr;
mjData* g_d = nullptr;
mjvCamera g_cam;
mjvOption g_opt;
mjvScene g_scn;
mjrContext g_con;

bool g_btn_left = false;
bool g_btn_middle = false;
bool g_btn_right = false;
double g_lastx = 0.0, g_lasty = 0.0;

ControlMode g_mode = ControlMode::QP_OSC;
bool g_use_rrt = true;
bool g_use_vision = true;
bool g_request_reset = false;

const char* modeName(ControlMode m) {
    switch (m) {
        case ControlMode::QP_OSC:       return "QP-OSC (ADMM QP + CBF/Vel/Torque Constraints)";
        case ControlMode::OSC:          return "OSC (Khatib Impedance + NullSpace + Dynamics FF)";
        case ControlMode::PURE_PD:      return "PURE_PD (No Dynamics FF Baseline)";
        case ControlMode::GRAVITY_COMP: return "GRAVITY_COMP (Zero-G Free Float)";
    }
    return "UNKNOWN";
}

void mouse_button(GLFWwindow* window, int /*button*/, int /*act*/, int /*mods*/) {
    g_btn_left   = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT)   == GLFW_PRESS);
    g_btn_middle = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS);
    g_btn_right  = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT)  == GLFW_PRESS);
    glfwGetCursorPos(window, &g_lastx, &g_lasty);
}

void mouse_move(GLFWwindow* window, double xpos, double ypos) {
    if (!g_btn_left && !g_btn_middle && !g_btn_right) return;
    double dx = xpos - g_lastx, dy = ypos - g_lasty;
    g_lastx = xpos; g_lasty = ypos;

    int width = 0, height = 0;
    glfwGetWindowSize(window, &width, &height);
    if (height <= 0) return;

    bool mod_shift = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT)  == GLFW_PRESS ||
                      glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS);

    mjtMouse action;
    if (g_btn_right)
        action = mod_shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V;
    else if (g_btn_left)
        action = mod_shift ? mjMOUSE_ROTATE_H : mjMOUSE_ROTATE_V;
    else
        action = mjMOUSE_ZOOM;

    mjv_moveCamera(g_m, action, dx / height, dy / height, &g_cam);
}

void scroll(GLFWwindow* /*window*/, double /*xoffset*/, double yoffset) {
    mjv_moveCamera(g_m, mjMOUSE_ZOOM, 0, -0.05 * yoffset, &g_cam);
}

void keyboard(GLFWwindow* window, int key, int /*scancode*/, int act, int /*mods*/) {
    if (act != GLFW_PRESS) return;
    if (key == GLFW_KEY_1) {
        g_mode = ControlMode::QP_OSC;
        std::cout << "[Mode] Switched to " << modeName(g_mode) << std::endl;
    } else if (key == GLFW_KEY_2) {
        g_mode = ControlMode::OSC;
        std::cout << "[Mode] Switched to " << modeName(g_mode) << std::endl;
    } else if (key == GLFW_KEY_3) {
        g_mode = ControlMode::PURE_PD;
        std::cout << "[Mode] Switched to " << modeName(g_mode) << std::endl;
    } else if (key == GLFW_KEY_4) {
        g_mode = ControlMode::GRAVITY_COMP;
        std::cout << "[Mode] Switched to " << modeName(g_mode) << std::endl;
    } else if (key == GLFW_KEY_O) {
        g_use_rrt = !g_use_rrt;
        g_request_reset = true;
        std::cout << "[Planner] RRT-Connect Avoidance = " << (g_use_rrt ? "ON" : "OFF (Direct Line)") << "\n";
    } else if (key == GLFW_KEY_V) {
        g_use_vision = !g_use_vision;
        g_request_reset = true;
        std::cout << "[Perception] Mode = " << (g_use_vision ? "Eye-in-Hand RGB-D Vision" : "Ground Truth") << "\n";
    } else if (key == GLFW_KEY_R) {
        g_request_reset = true;
    } else if (key == GLFW_KEY_ESCAPE) {
        glfwSetWindowShouldClose(window, GLFW_TRUE);
    }
}

void renderPlannedPath(mjvScene* scn, const std::vector<Vec3>& pts) {
    if (pts.size() < 2) return;
    const float rgba[4] = {0.0f, 0.92f, 1.0f, 0.9f};
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        if (scn->ngeom >= scn->maxgeom) break;
        mjvGeom* geom = scn->geoms + scn->ngeom;
        mjv_initGeom(geom, mjGEOM_CAPSULE, nullptr, nullptr, nullptr, rgba);
        mjtNum p0[3] = {pts[i].x(), pts[i].y(), pts[i].z()};
        mjtNum p1[3] = {pts[i + 1].x(), pts[i + 1].y(), pts[i + 1].z()};
        mjv_connector(geom, mjGEOM_CAPSULE, 0.0025, p0, p1);
        geom->category = mjCAT_DECOR;
        scn->ngeom++;
    }
}

struct BenchmarkResult {
    ControlMode mode;
    bool use_rrt = true;
    double pos_rmse_mm = 0.0;
    double max_pos_err_mm = 0.0;
    double max_tau_nm = 0.0;
    double avg_step_us = 0.0;
    double avg_qp_iters = 0.0;
    double plan_ms = 0.0;
    int obs_collisions = 0;
    double max_cube_z = 0.0;
    double final_cube_z = 0.0;
    double final_xy_err_mm = 0.0;
    bool on_platform = false;
};

BenchmarkResult runHeadlessEpisode(
    mjModel* m,
    ControlMode mode,
    bool use_rrt,
    const std::string& csv_path,
    bool verbose,
    bool enable_scan = false
) {
    mjData* d = mj_makeData(m);
    ArmModel arm;
    arm.init(m, "grasp_center");

    RRTConnectPlanner planner;
    planner.init(m, arm);

    int cube_id = mj_name2id(m, mjOBJ_BODY, "red_cube");
    int target_site_id = mj_name2id(m, mjOBJ_SITE, "target_zone");
    int cube_geom_id = mj_name2id(m, mjOBJ_GEOM, "red_cube_geom");
    int plat_geom_id = mj_name2id(m, mjOBJ_GEOM, "target_platform_geom");
    int obs_geom_id  = mj_name2id(m, mjOBJ_GEOM, "obstacle_wall_geom");

    if (mode == ControlMode::GRAVITY_COMP) {
        arm.setJointState(d, unfoldedJointPose());
    } else {
        arm.setJointState(d, stowedJointPose());
    }
    mj_forward(m, d);

    ArmState state;
    PickPlaceFSM fsm;
    fsm.reset();
    fsm.setPlanner(&planner);
    fsm.setUseRRT(use_rrt);
    fsm.setEnablePlatformScan(enable_scan);

    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path);
        csv << "time,state,ee_x,ee_y,ee_z,tgt_x,tgt_y,tgt_z,pos_err_mm,rot_err,tau_norm,max_tau,qp_iters,cube_x,cube_y,cube_z\n";
    }

    double sum_sq_err = 0.0;
    int task_samples = 0;
    double max_pos_err = 0.0;
    double max_tau = 0.0;
    double max_cube_z = 0.0;
    double total_ctrl_us = 0.0;
    long long total_qp_iters = 0;
    int qp_samples = 0;
    int total_steps = 0;
    int obs_collisions = 0;

    Vec3 init_ee_pos = Vec3::Zero();
    bool init_recorded = false;

    const double sim_duration = (mode == ControlMode::GRAVITY_COMP) ? 5.0 : (enable_scan ? 20.0 : 16.0);
    while (d->time < sim_duration) {
        auto t0 = std::chrono::steady_clock::now();
        arm.update(m, d, state);
        if (!init_recorded) {
            init_ee_pos = state.ee_pos;
            init_recorded = true;
        }

        Vec3 cube_pos(d->xpos[3 * cube_id + 0], d->xpos[3 * cube_id + 1], d->xpos[3 * cube_id + 2]);
        Vec3 goal_surf(d->site_xpos[3 * target_site_id + 0],
                       d->site_xpos[3 * target_site_id + 1],
                       d->site_xpos[3 * target_site_id + 2]);
        // 无头扫描验证模式：模拟相机扫到 pan~0.85 时锁定目标平台
        if (enable_scan && fsm.state() == FSMState::SCAN_PLATFORM && state.q[0] > 0.82) {
            fsm.notifyPlatformDetected(goal_surf);
        }

        FSMOutput out = fsm.step(m->opt.timestep, d->time, arm, state, cube_pos, goal_surf, mode, verbose);
        arm.applyTorque(m, d, out.arm_tau, out.grip_tau);
        auto t1 = std::chrono::steady_clock::now();

        total_ctrl_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
        ++total_steps;
        if (out.telem.qp_iters > 0) {
            total_qp_iters += out.telem.qp_iters;
            ++qp_samples;
        }

        if (mode == ControlMode::GRAVITY_COMP) {
            double drift = (state.ee_pos - init_ee_pos).norm();
            sum_sq_err += drift * drift;
            ++task_samples;
            if (drift > max_pos_err) max_pos_err = drift;
        } else if (out.in_task_space) {
            sum_sq_err += out.telem.pos_err * out.telem.pos_err;
            ++task_samples;
            if (out.telem.pos_err > max_pos_err) max_pos_err = out.telem.pos_err;
        }
        if (out.telem.max_abs_tau > max_tau) max_tau = out.telem.max_abs_tau;
        if (cube_pos.z() > max_cube_z) max_cube_z = cube_pos.z();

        if (csv.is_open() && (total_steps % 5 == 0)) {
            csv << std::fixed << std::setprecision(5)
                << d->time << "," << PickPlaceFSM::stateName(fsm.state()) << ","
                << state.ee_pos.x() << "," << state.ee_pos.y() << "," << state.ee_pos.z() << ","
                << out.target_pos.x() << "," << out.target_pos.y() << "," << out.target_pos.z() << ","
                << out.telem.pos_err * 1000.0 << "," << out.telem.rot_err << ","
                << out.telem.tau_norm << "," << out.telem.max_abs_tau << ","
                << out.telem.qp_iters << ","
                << cube_pos.x() << "," << cube_pos.y() << "," << cube_pos.z() << "\n";
        }

        mj_step(m, d);

        if (obs_geom_id >= 0) {
            for (int c = 0; c < d->ncon; ++c) {
                if (d->contact[c].geom1 == obs_geom_id || d->contact[c].geom2 == obs_geom_id) {
                    ++obs_collisions;
                    break;
                }
            }
        }
    }

    BenchmarkResult res;
    res.mode = mode;
    res.use_rrt = use_rrt;
    res.pos_rmse_mm = (task_samples > 0) ? std::sqrt(sum_sq_err / task_samples) * 1000.0 : 0.0;
    res.max_pos_err_mm = max_pos_err * 1000.0;
    res.max_tau_nm = max_tau;
    res.avg_step_us = (total_steps > 0) ? (total_ctrl_us / total_steps) : 0.0;
    res.avg_qp_iters = (qp_samples > 0) ? (static_cast<double>(total_qp_iters) / qp_samples) : 0.0;
    res.plan_ms = fsm.lastPlan().solve_time_ms;
    res.obs_collisions = obs_collisions;
    res.max_cube_z = max_cube_z;
    res.final_cube_z = d->xpos[3 * cube_id + 2];
    res.final_xy_err_mm = std::hypot(
        d->xpos[3 * cube_id + 0] - d->site_xpos[3 * target_site_id + 0],
        d->xpos[3 * cube_id + 1] - d->site_xpos[3 * target_site_id + 1]
    ) * 1000.0;

    for (int c = 0; c < d->ncon; ++c) {
        int g1 = d->contact[c].geom1;
        int g2 = d->contact[c].geom2;
        if ((g1 == cube_geom_id && g2 == plat_geom_id) ||
            (g2 == cube_geom_id && g1 == plat_geom_id)) {
            res.on_platform = true;
            break;
        }
    }

    mj_deleteData(d);
    return res;
}

// 动态压力测试：高速 3D 8字形轨迹跟踪 + t=2.5s 侧向 4.0 N 外力冲击扰动，对比 QP-OSC vs OSC vs PURE_PD
struct StressResult {
    double rmse_mm = 0.0;
    double max_err_mm = 0.0;
    double max_tau_nm = 0.0;
    double avg_us = 0.0;
    double max_vel_rad_s = 0.0;
};

StressResult runDynamicStressTest(mjModel* m, ControlMode mode, const std::string& csv_path) {
    mjData* d = mj_makeData(m);
    ArmModel arm;
    arm.init(m, "grasp_center");
    arm.setJointState(d, unfoldedJointPose());
    mj_forward(m, d);

    int gripper_body_id = mj_name2id(m, mjOBJ_BODY, "gripper");

    ArmState state;
    QPOSCController qp_osc;
    QPOSCConfig qp_cfg;
    OSCConfig osc_cfg;

    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path);
        csv << "time,ee_x,ee_y,ee_z,tgt_x,tgt_y,tgt_z,pos_err_mm,tau_norm,max_tau,disturb_fy\n";
    }

    // 8字形高速 Lissajous 轨迹（位于机械臂垂直可达工作空间内，远离地面与障碍墙）
    const Vec3 center(0.22, 0.05, 0.075);
    const double ax = 0.032, ay = 0.048, az = 0.018;
    const double w = 2.8; // rad/s (高速动态耦合工况)

    double sum_sq = 0.0, max_err = 0.0, max_tau = 0.0, max_vel = 0.0, total_us = 0.0;
    int steps = 0;

    while (d->time < 5.0) {
        double t = d->time;
        // t in [2.5, 2.7] 施加 4.0 N 侧向外力脉冲冲击
        double fy_disturb = (t >= 2.5 && t <= 2.7) ? 4.0 : 0.0;
        if (gripper_body_id >= 0) {
            d->xfrc_applied[6 * gripper_body_id + 1] = fy_disturb;
        }

        auto t0 = std::chrono::steady_clock::now();
        arm.update(m, d, state);

        // 前 0.5s 平滑拉入轨迹起点，之后做高速 8 字跟踪
        double ramp = std::min(1.0, t / 0.5);
        TaskTarget tgt;
        tgt.pos = center + ramp * Vec3(ax * std::sin(w * t), ay * std::sin(2.0 * w * t), az * std::cos(w * t));
        tgt.vel = ramp * Vec3(ax * w * std::cos(w * t), 2.0 * ay * w * std::cos(2.0 * w * t), -az * w * std::sin(w * t));
        tgt.acc = ramp * Vec3(-ax * w * w * std::sin(w * t), -4.0 * ay * w * w * std::sin(2.0 * w * t), -az * w * w * std::cos(w * t));
        tgt.approach_dir = Vec3(0.0, 0.0, -1.0);
        tgt.q_null_nom = state.q;
        tgt.q_null_nom[4] = 0.0;

        ControlTelemetry telem;
        Vec5 tau;
        if (mode == ControlMode::QP_OSC) {
            tau = qp_osc.computeTorque(state, arm, tgt, qp_cfg, telem);
        } else {
            tau = computeOSCTorque(state, tgt, osc_cfg, telem, mode == ControlMode::OSC);
        }
        double g_tau = computeGripperTorque(state, 0.0);
        arm.applyTorque(m, d, tau, g_tau);
        auto t1 = std::chrono::steady_clock::now();

        total_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
        ++steps;

        if (t >= 0.6) {
            sum_sq += telem.pos_err * telem.pos_err;
            max_err = std::max(max_err, telem.pos_err);
        }
        max_tau = std::max(max_tau, telem.max_abs_tau);
        max_vel = std::max(max_vel, state.qd.cwiseAbs().maxCoeff());

        if (csv.is_open() && (steps % 5 == 0)) {
            csv << std::fixed << std::setprecision(5)
                << t << "," << state.ee_pos.x() << "," << state.ee_pos.y() << "," << state.ee_pos.z() << ","
                << tgt.pos.x() << "," << tgt.pos.y() << "," << tgt.pos.z() << ","
                << telem.pos_err * 1000.0 << "," << telem.tau_norm << "," << telem.max_abs_tau << ","
                << fy_disturb << "\n";
        }

        mj_step(m, d);
    }

    int eval_steps = std::max(1, steps - static_cast<int>(0.6 / m->opt.timestep));
    StressResult res;
    res.rmse_mm = std::sqrt(sum_sq / eval_steps) * 1000.0;
    res.max_err_mm = max_err * 1000.0;
    res.max_tau_nm = max_tau;
    res.avg_us = total_us / std::max(1, steps);
    res.max_vel_rad_s = max_vel;
    mj_deleteData(d);
    return res;
}

void printBenchmarkTable(
    const BenchmarkResult& qp_rrt,
    const BenchmarkResult& osc_rrt,
    const BenchmarkResult& osc_line,
    const BenchmarkResult& pd_rrt,
    const BenchmarkResult& grav
) {
    std::cout << "\n==================== Full-Stack Pick-and-Place & Obstacle Avoidance Benchmark (500 Hz) ====================\n";
    std::cout << std::left << std::setw(24) << "Configuration"
              << std::right << std::setw(10) << "RMSE(mm)"
              << std::setw(9)  << "Plan(ms)"
              << std::setw(9)  << "ObsHits"
              << std::setw(10) << "MaxTau"
              << std::setw(10) << "Loop(us)"
              << std::setw(10) << "CubeZ(m)"
              << std::setw(10) << "XYErr(mm)"
              << std::setw(8)  << "OnPlat" << "\n";
    std::cout << "-----------------------------------------------------------------------------------------------------------\n";
    auto row = [](const char* name, const BenchmarkResult& r) {
        std::cout << std::left << std::setw(24) << name
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(10) << r.pos_rmse_mm
                  << std::setw(9)  << r.plan_ms
                  << std::setw(9)  << r.obs_collisions
                  << std::setw(10) << r.max_tau_nm
                  << std::setw(10) << r.avg_step_us
                  << std::setprecision(4) << std::setw(10) << r.final_cube_z
                  << std::setprecision(1) << std::setw(10) << r.final_xy_err_mm
                  << std::setw(8)  << (r.on_platform ? "YES" : "NO") << "\n";
    };
    row("QP-OSC + RRT-Connect", qp_rrt);
    row("OSC + RRT-Connect",    osc_rrt);
    row("OSC (No RRT / Line)",  osc_line);
    row("PURE_PD + RRT",        pd_rrt);
    row("GRAVITY_COMP (5s)",    grav);
    std::cout << "===========================================================================================================\n";
}

} // namespace

int main(int argc, char** argv) {
    bool headless = false;
    bool benchmark = false;
    bool stress = false;
    bool enable_scan_cli = false;
    std::string csv_path;
    std::string export_dir;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--headless") == 0) {
            headless = true;
        } else if (std::strcmp(argv[i], "--benchmark") == 0) {
            benchmark = true;
        } else if (std::strcmp(argv[i], "--stress") == 0) {
            stress = true;
        } else if (std::strcmp(argv[i], "--scan") == 0) {
            enable_scan_cli = true;
        } else if (std::strcmp(argv[i], "--no-rrt") == 0) {
            g_use_rrt = false;
        } else if (std::strcmp(argv[i], "--no-vision") == 0) {
            g_use_vision = false;
        } else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            ++i;
            if (std::strcmp(argv[i], "qp") == 0 || std::strcmp(argv[i], "qp_osc") == 0) g_mode = ControlMode::QP_OSC;
            else if (std::strcmp(argv[i], "osc") == 0)  g_mode = ControlMode::OSC;
            else if (std::strcmp(argv[i], "pd") == 0)   g_mode = ControlMode::PURE_PD;
            else if (std::strcmp(argv[i], "grav") == 0) g_mode = ControlMode::GRAVITY_COMP;
        } else if (std::strcmp(argv[i], "--csv") == 0 && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (std::strcmp(argv[i], "--export-dir") == 0 && i + 1 < argc) {
            export_dir = argv[++i];
        }
    }

    char error[1000] = "Could not load torque XML model";
    g_m = mj_loadXML("model/scene_torque.xml", nullptr, error, 1000);
    if (!g_m) {
        g_m = mj_loadXML("../model/scene_torque.xml", nullptr, error, 1000);
    }
    if (!g_m) {
        std::cerr << "Load model error: " << error << std::endl;
        return 1;
    }

    if (benchmark) {
        std::string p_qp   = export_dir.empty() ? "" : (export_dir + "/pick_qp_osc.csv");
        std::string p_osc  = export_dir.empty() ? "" : (export_dir + "/pick_osc.csv");
        std::string p_line = export_dir.empty() ? "" : (export_dir + "/pick_no_rrt.csv");
        std::string p_pd   = export_dir.empty() ? "" : (export_dir + "/pick_pure_pd.csv");

        BenchmarkResult r_qp   = runHeadlessEpisode(g_m, ControlMode::QP_OSC, true,  p_qp, true);
        BenchmarkResult r_osc  = runHeadlessEpisode(g_m, ControlMode::OSC,    true,  p_osc, false);
        BenchmarkResult r_line = runHeadlessEpisode(g_m, ControlMode::OSC,    false, p_line, false);
        BenchmarkResult r_pd   = runHeadlessEpisode(g_m, ControlMode::PURE_PD, true, p_pd, false);
        BenchmarkResult r_grav = runHeadlessEpisode(g_m, ControlMode::GRAVITY_COMP, true, "", false);
        printBenchmarkTable(r_qp, r_osc, r_line, r_pd, r_grav);
        std::cout << "[QP-OSC Solver] avg ADMM iterations = " << std::fixed << std::setprecision(1)
                  << r_qp.avg_qp_iters << ", avg total control loop = " << std::setprecision(2)
                  << r_qp.avg_step_us << " us\n";

        if (!stress) {
            mj_deleteModel(g_m);
            return 0;
        }
    }

    if (stress) {
        std::string s_qp  = export_dir.empty() ? "" : (export_dir + "/stress_qp_osc.csv");
        std::string s_osc = export_dir.empty() ? "" : (export_dir + "/stress_osc.csv");
        std::string s_pd  = export_dir.empty() ? "" : (export_dir + "/stress_pure_pd.csv");

        StressResult sqp  = runDynamicStressTest(g_m, ControlMode::QP_OSC,  s_qp);
        StressResult sosc = runDynamicStressTest(g_m, ControlMode::OSC,     s_osc);
        StressResult spd  = runDynamicStressTest(g_m, ControlMode::PURE_PD, s_pd);

        std::cout << "\n========== High-Speed Figure-8 + 4.0 N Lateral Impulse Stress Test ==========\n";
        std::cout << std::left << std::setw(22) << "Controller"
                  << std::right << std::setw(11) << "RMSE(mm)"
                  << std::setw(12) << "MaxErr(mm)"
                  << std::setw(11) << "MaxTau"
                  << std::setw(11) << "MaxVel"
                  << std::setw(10) << "Loop(us)" << "\n";
        std::cout << "-----------------------------------------------------------------------------\n";
        auto srow = [](const char* n, const StressResult& r) {
            std::cout << std::left << std::setw(22) << n
                      << std::right << std::fixed << std::setprecision(2)
                      << std::setw(11) << r.rmse_mm
                      << std::setw(12) << r.max_err_mm
                      << std::setw(11) << r.max_tau_nm
                      << std::setw(11) << r.max_vel_rad_s
                      << std::setw(10) << r.avg_us << "\n";
        };
        srow("QP-OSC (Constrained)", sqp);
        srow("OSC (Analytical)",     sosc);
        srow("PURE_PD (No FF)",      spd);
        std::cout << "=============================================================================\n";

        mj_deleteModel(g_m);
        return 0;
    }

    if (headless) {
        BenchmarkResult res = runHeadlessEpisode(g_m, g_mode, g_use_rrt, csv_path, true, enable_scan_cli);
        std::cout << std::fixed << std::setprecision(4)
                  << "[Summary] mode=" << modeName(g_mode)
                  << " | rrt=" << (g_use_rrt ? "ON" : "OFF")
                  << " | obs_hits=" << res.obs_collisions
                  << " | rmse=" << res.pos_rmse_mm << "mm"
                  << " | plan=" << res.plan_ms << "ms"
                  << " | loop=" << res.avg_step_us << "us"
                  << " | final_cube_z=" << res.final_cube_z << "m"
                  << " | on_platform=" << (res.on_platform ? "YES" : "NO")
                  << " | xy_err=" << res.final_xy_err_mm << "mm" << std::endl;
        mj_deleteModel(g_m);
        return 0;
    }

    // ==================== 交互式可视化模式（含 Eye-in-Hand RGB-D 真实视觉闭环） ====================
    g_d = mj_makeData(g_m);
    ArmModel arm;
    if (!arm.init(g_m, "grasp_center")) {
        mj_deleteData(g_d);
        mj_deleteModel(g_m);
        return 1;
    }

    RRTConnectPlanner planner;
    planner.init(g_m, arm);

    int cube_id = mj_name2id(g_m, mjOBJ_BODY, "red_cube");
    int target_site_id = mj_name2id(g_m, mjOBJ_SITE, "target_zone");
    int cam_id = mj_name2id(g_m, mjOBJ_CAMERA, "wrist_cam");

    arm.setJointState(g_d, stowedJointPose());
    mj_forward(g_m, g_d);

    ArmState state;
    PickPlaceFSM fsm;
    fsm.reset();
    fsm.setPlanner(&planner);
    fsm.setUseRRT(g_use_rrt);

    if (!glfwInit()) return 1;
    GLFWwindow* window = glfwCreateWindow(
        1280, 900, "SO-101 Full-Stack P&C: QP-OSC + RRT-Connect + Eye-in-Hand RGB-D", nullptr, nullptr);
    if (!window) {
        glfwTerminate();
        return 1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    mjv_defaultCamera(&g_cam);
    mjv_defaultOption(&g_opt);
    mjv_defaultScene(&g_scn);
    mjr_defaultContext(&g_con);

    mjv_makeScene(g_m, &g_scn, 2500);
    mjr_makeContext(g_m, &g_con, mjFONTSCALE_150);

    EyeInHandVision vision;
    bool vision_ok = vision.init(g_m, &g_con, "wrist_cam", 160, 120);
    fsm.setEnablePlatformScan(g_use_vision && vision_ok);

    g_cam.azimuth = 135;
    g_cam.elevation = -25;
    g_cam.distance = 0.78;
    g_cam.lookat[0] = 0.16;
    g_cam.lookat[1] = -0.06;
    g_cam.lookat[2] = 0.10;

    mjvCamera wrist_cam;
    mjv_defaultCamera(&wrist_cam);
    if (cam_id >= 0) {
        wrist_cam.type = mjCAMERA_FIXED;
        wrist_cam.fixedcamid = cam_id;
    }

    glfwSetMouseButtonCallback(window, mouse_button);
    glfwSetCursorPosCallback(window, mouse_move);
    glfwSetScrollCallback(window, scroll);
    glfwSetKeyCallback(window, keyboard);

    std::cout << "Controls:\n"
              << "  [1] QP-OSC  [2] Analytical OSC  [3] Pure PD  [4] Gravity Comp\n"
              << "  [O] Toggle RRT-Connect Avoidance  [V] Toggle Active RGB-D Vision Scan  [R] Reset  [ESC] Quit\n";

    VisionDetection last_cube_det;
    VisionDetection last_plat_det;
    int plat_confirm_frames = 0;
    Vec3 plat_pos_accum = Vec3::Zero();
    bool plat_locked = false;

    Vec3 observed_cube(0.22, 0.0, 0.015);
    Vec3 observed_goal_surf(0.15, -0.15, 0.010);
    FSMOutput last_out;

    while (!glfwWindowShouldClose(window)) {
        if (g_request_reset) {
            g_request_reset = false;
            mj_resetData(g_m, g_d);
            arm.setJointState(g_d, (g_mode == ControlMode::GRAVITY_COMP) ? unfoldedJointPose() : stowedJointPose());
            mj_forward(g_m, g_d);
            fsm.reset();
            fsm.setUseRRT(g_use_rrt);
            fsm.setEnablePlatformScan(g_use_vision && vision_ok);
            last_cube_det = VisionDetection();
            last_plat_det = VisionDetection();
            plat_confirm_frames = 0;
            plat_pos_accum.setZero();
            plat_locked = false;
        }

        Vec3 true_cube(g_d->xpos[3 * cube_id + 0], g_d->xpos[3 * cube_id + 1], g_d->xpos[3 * cube_id + 2]);
        Vec3 true_goal(g_d->site_xpos[3 * target_site_id + 0],
                       g_d->site_xpos[3 * target_site_id + 1],
                       g_d->site_xpos[3 * target_site_id + 2]);

        // 在主渲染线程 60 Hz 运行腕部相机离屏 RGB-D 视觉识别（红方块 + 主动扫描绿平台）
        if (g_use_vision && vision_ok) {
            FSMState st = fsm.state();
            if (st == FSMState::UNFOLD || st == FSMState::SCAN_PLATFORM ||
                st == FSMState::SCAN_RETURN || st == FSMState::PRE_GRASP) {
                SceneVisionResult vres = vision.detectScene(g_m, g_d, &g_opt, &g_scn, &g_con);
                if (vres.red_cube.detected && (st == FSMState::UNFOLD || st == FSMState::SCAN_RETURN || st == FSMState::PRE_GRASP)) {
                    last_cube_det = vres.red_cube;
                    observed_cube = vres.red_cube.world_pos;
                }
                if (st == FSMState::SCAN_PLATFORM && !plat_locked && vres.green_platform.detected) {
                    last_plat_det = vres.green_platform;
                    plat_pos_accum += vres.green_platform.world_pos;
                    ++plat_confirm_frames;
                    // 连续 6 帧稳定观测到完整绿色平台后取均值锁定，立即结束扫描
                    if (plat_confirm_frames >= 6) {
                        observed_goal_surf = plat_pos_accum / static_cast<double>(plat_confirm_frames);
                        plat_locked = true;
                        fsm.notifyPlatformDetected(observed_goal_surf);
                        double perr = (observed_goal_surf - true_goal).head<2>().norm() * 1000.0;
                        std::cout << std::fixed << std::setprecision(4)
                                  << "[Vision Scan] Green platform LOCKED at ("
                                  << observed_goal_surf.x() << ", " << observed_goal_surf.y()
                                  << ", " << observed_goal_surf.z() << ") | XY err vs GT = "
                                  << std::setprecision(2) << perr << " mm\n";
                    }
                }
            }
        } else {
            observed_cube = true_cube;
            observed_goal_surf = true_goal;
        }

        mjtNum simstart = g_d->time;
        while (g_d->time - simstart < 1.0 / 60.0) {
            arm.update(g_m, g_d, state);
            last_out = fsm.step(g_m->opt.timestep, g_d->time, arm, state,
                                observed_cube, observed_goal_surf, g_mode, true);
            arm.applyTorque(g_m, g_d, last_out.arm_tau, last_out.grip_tau);
            mj_step(g_m, g_d);
        }

        // 主窗口渲染 + 青色 RRT-Connect 避障轨迹
        mjrRect viewport = {0, 0, 0, 0};
        glfwGetFramebufferSize(window, &viewport.width, &viewport.height);
        mjv_updateScene(g_m, g_d, &g_opt, nullptr, &g_cam, mjCAT_ALL, &g_scn);
        if (fsm.useRRT() && fsm.lastPlan().success) {
            renderPlannedPath(&g_scn, fsm.lastPlan().ee_vis_points);
        }
        mjr_render(viewport, &g_scn, &g_con);

        // 左上角实时运控 HUD
        std::ostringstream hud;
        hud << std::fixed << std::setprecision(2)
            << "Ctrl [1/2/3/4]: " << modeName(g_mode) << "\n"
            << "RRT [O]: " << (fsm.useRRT() ? "ON" : "OFF (Line)")
            << " | Vision [V]: " << (g_use_vision ? "Active RGB-D" : "GroundTruth");
        if (g_use_vision) {
            hud << " | Cube: " << (last_cube_det.detected ? "LOCK" : "SEARCH");
            if (last_cube_det.detected) {
                hud << "(" << ((last_cube_det.world_pos - true_cube).head<2>().norm() * 1000.0) << "mm)";
            }
            hud << " | Plat: " << (plat_locked ? "LOCK" : "SCAN");
            if (plat_locked) {
                hud << "(" << ((observed_goal_surf - true_goal).head<2>().norm() * 1000.0) << "mm)";
            }
        }
        hud << "\nState: " << PickPlaceFSM::stateName(fsm.state())
            << " | PosErr: " << (last_out.telem.pos_err * 1000.0) << " mm"
            << " | ||tau||: " << last_out.telem.tau_norm << " Nm";
        if (g_mode == ControlMode::QP_OSC) {
            hud << " | QP iters: " << last_out.telem.qp_iters;
        }
        mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, viewport, hud.str().c_str(), nullptr, &g_con);

        // 右下角腕部相机画中画
        if (cam_id >= 0 && viewport.width >= 200 && viewport.height >= 160) {
            int pip_w = std::min(360, std::max(160, viewport.width / 3));
            int pip_h = pip_w * 3 / 4;
            if (pip_h > viewport.height - 20) {
                pip_h = viewport.height - 20;
                pip_w = pip_h * 4 / 3;
            }
            mjrRect pip_rect = {viewport.width - pip_w - 12, 12, pip_w, pip_h};
            mjv_updateScene(g_m, g_d, &g_opt, nullptr, &wrist_cam, mjCAT_ALL, &g_scn);
            mjr_render(pip_rect, &g_scn, &g_con);
            mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, pip_rect, "Wrist Cam (RGB-D)", nullptr, &g_con);
        }

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    mjv_freeScene(&g_scn);
    mjr_freeContext(&g_con);
    mj_deleteData(g_d);
    mj_deleteModel(g_m);
    glfwTerminate();
    return 0;
}

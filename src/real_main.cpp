#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>
#include <opencv2/opencv.hpp>

#include "arm_model.hpp"
#include "feetech_bus.hpp"
#include "rrt_planner.hpp"
#include "trajectory.hpp"

using namespace so101;

namespace {

constexpr double kPi = 3.14159265358979323846;

mjModel* g_m = nullptr;
mjData* g_d = nullptr;
mjvCamera g_cam;
mjvOption g_opt;
mjvScene g_scn;
mjrContext g_con;

bool g_btn_left = false, g_btn_mid = false, g_btn_right = false;
double g_lastx = 0.0, g_lasty = 0.0;

std::atomic<bool> g_sigint{false};
void onSigint(int) { g_sigint.store(true); }

// 实时运行状态
enum class RealExecState {
    IDLE,
    MOVING_TRAJ,
    IBVS_AUTO_CALIB,
    VISION_APPROACH,
    VISION_IBVS_ALIGN,
    VISION_PICK_PLACE
};

struct AppState {
    FeetechBus bus;
    RealArmCalib calib;
    ServoTelemetry telem;
    ArmModel arm;
    RRTConnectPlanner planner;
    RRTConfig rrt_cfg;

    bool torque_on = false;
    RealExecState exec_state = RealExecState::IDLE;

    // 当前发送给真机的关节目标（带斜率限速保护）
    std::array<double, 6> q_cmd = {0, 0, 0, 0, 0, 0};
    double grip_goal = 0.0;

    // 平滑五次多项式轨迹执行
    MultiSegmentQuintic<5> traj;
    double traj_t = 0.0;
    std::vector<Vec3> vis_path;
    std::string status_msg = "SHADOW MODE (Torque OFF) - Move real arm by hand to verify 1:1 sync";

    // 视觉抓取多阶段队列
    struct VisionStep {
        std::vector<Vec5> waypoints;
        double grip_target = 0.0;
        double hold_sec = 0.25;
        std::string label;
    };
    std::vector<VisionStep> step_queue;
    size_t step_idx = 0;
    double hold_timer = 0.0;

    // IBVS 闭环视觉伺服精对准状态（离散 Look-and-Move，零振荡）
    Vec3 ibvs_ee_target = Vec3(0.24, 0.0, 0.095);
    double ibvs_timer = 0.0;
    double ibvs_ok_timer = 0.0;
    double ibvs_err_px = 999.0;
    int ibvs_iter = 0;
    bool ibvs_moving = false;
    double ibvs_settle_t = 0.0;
    double ibvs_sum_u = 0.0, ibvs_sum_v = 0.0;
    int ibvs_cnt = 0;

    // 腕部相机 2x2 逆雅可比自动标定状态（[A] 键一键完成）
    int cal_step = 0; // 0: move->P0, 1: move->P1(+dr), 2: move->P2(+dt), 3: return->P0
    bool cal_moving = false;
    double cal_settle_t = 0.0;
    double cal_sum_u = 0.0, cal_sum_v = 0.0;
    int cal_cnt = 0;
    double cal_step_m = 0.018;
    Vec5 cal_q[3]; // P0, P1, P2
    cv::Point2f cal_uv[3];

    // 实时单目视觉检测结果（由后台相机线程无阻塞更新）
    // 目标颜色模式：0 = GREEN（默认，适配你手上的绿色方块）, 1 = RED, 2 = BLUE
    std::atomic<int> target_color{0};
    bool vis_has_target = false;
    bool vis_latched = false; // 运动中或锁定后保持方块在真实桌面固定位置不随机械臂飘动
    Vec3 vis_target_world = Vec3(0.24, -0.05, 0.02);
    Vec3 vis_smooth_world = Vec3(0.24, -0.05, 0.02);
    bool vis_smooth_init = false;
    cv::Point2f vis_uv{320.f, 240.f};
    double vis_area = 0.0;
    int gripper_body_id = -1;
    GLFWwindow* window = nullptr;

    // 后台双摄线程共享缓冲（右下角：腕部相机 2M；右上角：全局相机 WN CAMERA 1080）
    std::mutex cam_mtx;
    std::atomic<bool> cam_running{false};
    // 腕部相机 (Eye-in-Hand)
    bool cam_has_frame = false;
    bool cam_det_valid = false;
    cv::Point2f cam_det_uv{320.f, 240.f};
    double cam_det_area = 0.0;
    int cam_frame_w = 640;
    int cam_frame_h = 480;
    std::vector<unsigned char> pip_rgb;
    // 全局俯视相机 (Eye-to-Hand)
    bool gcam_has_frame = false;
    bool gcam_det_valid = false;
    cv::Point2f gcam_det_uv{320.f, 240.f};
    double gcam_det_area = 0.0;
    std::vector<unsigned char> gpip_rgb;
    // 4 点单应性标定采样点缓冲
    std::vector<cv::Point2f> calib_pix_pts;
    std::vector<cv::Point2f> calib_world_pts;

    static constexpr int kPipW = 300;
    static constexpr int kPipH = 225;
};

AppState g_app;

void mouse_button(GLFWwindow* window, int, int, int) {
    g_btn_left  = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT)   == GLFW_PRESS);
    g_btn_mid   = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS);
    g_btn_right = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT)  == GLFW_PRESS);
    glfwGetCursorPos(window, &g_lastx, &g_lasty);
}

void mouse_move(GLFWwindow* window, double xpos, double ypos) {
    if (!g_btn_left && !g_btn_mid && !g_btn_right) return;
    double dx = xpos - g_lastx, dy = ypos - g_lasty;
    g_lastx = xpos; g_lasty = ypos;
    int w = 0, h = 0;
    glfwGetWindowSize(window, &w, &h);
    if (h <= 0) return;
    bool shift = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                  glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS);
    mjtMouse act = g_btn_right ? (shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V)
                 : (g_btn_left ? (shift ? mjMOUSE_ROTATE_H : mjMOUSE_ROTATE_V) : mjMOUSE_ZOOM);
    mjv_moveCamera(g_m, act, dx / h, dy / h, &g_cam);
}

void scroll(GLFWwindow*, double, double yoffset) {
    mjv_moveCamera(g_m, mjMOUSE_ZOOM, 0, -0.05 * yoffset, &g_cam);
}

void emergencyStop(const std::string& reason) {
    // 连续写两次确保串口总线立刻卸力
    g_app.bus.setTorqueEnable(false);
    g_app.bus.setTorqueEnable(false);
    g_app.torque_on = false;
    g_app.exec_state = RealExecState::IDLE;
    g_app.step_queue.clear();
    g_app.vis_path.clear();
    g_app.status_msg = "E-STOP (" + reason + ") - Torque OFF";
    if (g_app.window) glfwSetWindowTitle(g_app.window, "SO-101 Real Hardware Digital Twin [SHADOW MODE - Torque OFF]");
    std::cout << "[E-STOP] " << reason << " -> All 6 servos torque DISABLED!\n";
}

void startSingleTraj(const std::vector<Vec5>& wpts, double max_vel, const std::string& label) {
    if (wpts.size() < 2) return;
    g_app.traj.reset(wpts, max_vel, 0.50);
    g_app.traj_t = 0.0;
    g_app.exec_state = RealExecState::MOVING_TRAJ;
    g_app.vis_path.clear();
    for (const auto& q : wpts) {
        g_app.vis_path.push_back(g_app.planner.forwardEE(q, g_app.grip_goal));
    }
    g_app.status_msg = label;
    std::cout << "[Motion] " << label << " (duration=" << g_app.traj.totalDuration() << " s)\n";
}

Vec5 currentQ5() {
    Vec5 q;
    for (int i = 0; i < 5; ++i) q[i] = g_app.q_cmd[i];
    return q;
}

void planRealRRTDemo() {
    if (!g_app.torque_on) {
        g_app.status_msg = "Press [T] to enable torque first!";
        return;
    }
    Vec5 q_now = currentQ5();
    // 目标在桌面另一侧（避开中间虚拟/实景障碍物区域）
    Vec3 ee_now = g_app.planner.forwardEE(q_now, g_app.grip_goal);
    Vec3 target_ee = (ee_now.y() >= 0.0) ? Vec3(0.24, -0.15, 0.10) : Vec3(0.24, 0.15, 0.10);
    Vec5 q_goal;
    if (!g_app.planner.solveCollisionFreeIK(target_ee, q_now, g_app.grip_goal, false, q_goal)) {
        g_app.status_msg = "IK failed for RRT demo target!";
        return;
    }
    PlanResult res = g_app.planner.plan(q_now, q_goal, g_app.grip_goal, false, g_app.rrt_cfg);
    if (!res.success) {
        g_app.status_msg = "RRT-Connect failed to find collision-free path!";
        return;
    }
    std::cout << "[RRT-Connect] Solved in " << res.solve_time_ms << " ms | raw=" << res.raw_path.size()
              << " -> smooth=" << res.smooth_path.size() << " waypoints\n";
    startSingleTraj(res.smooth_path, 0.65, "Executing Real RRT-Connect Obstacle-Avoidance Arc");
}

// 从目标桌面坐标 (tx, ty) 规划“垂直悬停正上方 -> 纯垂直下探居中包夹 -> 闭合抓取 -> 抬起 -> RRT 搬运至指定放置区 -> 放下释放 -> 撤回”
void startDirectGraspAt(double tx, double ty, bool skip_approach = false) {
    Vec5 q_cur = currentQ5();
    // 1. 仅当来自全局单应性粗定位 (skip_approach=false) 时加径向内收补偿；
    //    若来自腕部 IBVS 闭环对准 (skip_approach=true)，当前 (tx, ty) 已对准正上方；
    //    无论哪种模式，方向键微调 (pick_trim_x=前后径向, pick_trim_y=左右横向) 始终生效，方便 3mm 级精修！
    double r_norm = std::max(0.05, std::hypot(tx, ty));
    double rx = tx / r_norm;
    double ry = ty / r_norm;
    double tx_u = -ry;
    double ty_u = rx;
    double rad_off = skip_approach ? 0.0 : g_app.calib.pick_radial_offset;
    double gx = tx + (rad_off + g_app.calib.pick_trim_x) * rx + g_app.calib.pick_trim_y * tx_u;
    double gy = ty + (rad_off + g_app.calib.pick_trim_x) * ry + g_app.calib.pick_trim_y * ty_u;

    // 2. 目标放置区（按 [D] 键可随时一键示教桌面任意位置）
    double dx = g_app.calib.drop_x;
    double dy = g_app.calib.drop_y;
    if (std::hypot(tx - dx, ty - dy) < 0.040) {
        g_app.status_msg = "Cube is already at DROP ZONE! Move cube or press [D] to set new Drop Zone";
        std::cout << "[Grasp] Cube (" << tx << ", " << ty << ") is already inside Drop Zone (" << dx << ", " << dy << ")!\n";
        return;
    }

    // 3. 预抓取高度用 0.075m（q4 腕关节全工作空间 <=1.60 rad，绝不触碰 1.618 rad 软限位，实现无畸变纯垂直下探！）
    double pick_z = std::clamp(g_app.calib.table_z - 0.015, 0.016, 0.038);
    double place_z = std::max(0.036, pick_z + 0.012);
    Vec3 pre_pt(gx, gy, 0.075);
    Vec3 pick_pt(gx, gy, pick_z);
    Vec3 place_pre(dx, dy, 0.085);
    Vec3 place_pt(dx, dy, place_z);

    Vec5 q_pre = q_cur, q_pick, q_place_pre, q_place;
    bool ok_pre = skip_approach ? true : g_app.planner.solveCollisionFreeIK(pre_pt, q_cur, g_app.calib.grip_open_rad, false, q_pre);
    bool ok_pick = ok_pre && g_app.planner.solveCollisionFreeIK(pick_pt, q_pre, g_app.calib.grip_open_rad, false, q_pick);
    bool ok_place_pre = ok_pick && g_app.planner.solveCollisionFreeIK(place_pre, q_pre, g_app.calib.grip_closed_rad, true, q_place_pre);
    // 注意：place_pt 是贴近桌面的放下点，不再要求 carrying_cube 的 35mm 悬空保护，防止被 isStateValid 误拒！
    bool ok_place = ok_place_pre && g_app.planner.solveCollisionFreeIK(place_pt, q_place_pre, g_app.calib.grip_closed_rad, false, q_place);

    if (!ok_pre || !ok_pick || !ok_place_pre || !ok_place) {
        g_app.exec_state = RealExecState::IDLE;
        std::ostringstream oss;
        oss << "Grasp IK failed [pre=" << ok_pre << " pick=" << ok_pick
            << " pl_pre=" << ok_place_pre << " pl=" << ok_place << "]";
        g_app.status_msg = oss.str();
        std::cout << "[Grasp] " << oss.str() << " pick=(" << gx << ", " << gy
                  << ", " << pick_z << ") drop=(" << dx << ", " << dy << ", " << place_z << ")\n";
        return;
    }

    PlanResult rrt_app = g_app.planner.plan(q_cur, q_pre, g_app.calib.grip_open_rad, false, g_app.rrt_cfg);
    PlanResult rrt_carry = g_app.planner.plan(q_pre, q_place_pre, g_app.calib.grip_closed_rad, true, g_app.rrt_cfg);
    std::vector<Vec5> app_path = rrt_app.success ? rrt_app.smooth_path : std::vector<Vec5>{q_cur, q_pre};
    std::vector<Vec5> carry_path = rrt_carry.success ? rrt_carry.smooth_path : std::vector<Vec5>{q_pre, q_place_pre};

    g_app.step_queue.clear();
    if (!skip_approach) {
        g_app.step_queue.push_back({app_path, g_app.calib.grip_open_rad, 0.25, "Grasp 1/7: RRT Approach Above Cube"});
    }
    g_app.step_queue.push_back({{q_pre, q_pick}, g_app.calib.grip_open_rad, 0.25, "Grasp 2/7: Vertical Descend Centered"});
    g_app.step_queue.push_back({{q_pick, q_pick}, g_app.calib.grip_closed_rad, 0.90, "Grasp 3/7: Close Gripper"});
    g_app.step_queue.push_back({{q_pick, q_pre}, g_app.calib.grip_closed_rad, 0.20, "Grasp 4/7: Lift Cube"});
    g_app.step_queue.push_back({carry_path, g_app.calib.grip_closed_rad, 0.25, "Grasp 5/7: RRT Carry to DROP ZONE"});
    g_app.step_queue.push_back({{q_place_pre, q_place}, g_app.calib.grip_closed_rad, 0.20, "Grasp 6/7: Lower to DROP ZONE"});
    g_app.step_queue.push_back({{q_place, q_place}, g_app.calib.grip_open_rad, 0.65, "Grasp 7/7: Open & Release Cube"});
    g_app.step_queue.push_back({{q_place, q_place_pre}, g_app.calib.grip_open_rad, 0.30, "Done: Retract"});

    g_app.step_idx = 0;
    g_app.hold_timer = 0.0;
    g_app.exec_state = RealExecState::VISION_PICK_PLACE;
    g_app.grip_goal = g_app.step_queue[0].grip_target;
    g_app.traj.reset(g_app.step_queue[0].waypoints, 0.55, 0.50);
    g_app.traj_t = 0.0;
    g_app.status_msg = g_app.step_queue[0].label;
    g_app.vis_path.clear();
    for (const auto& q : carry_path) g_app.vis_path.push_back(g_app.planner.forwardEE(q, g_app.calib.grip_closed_rad));
    double pick_err_mm = (g_app.planner.forwardEE(q_pick, g_app.calib.grip_open_rad) - pick_pt).norm() * 1000.0;
    double pre_xy_err_mm = (g_app.planner.forwardEE(q_pre, g_app.calib.grip_open_rad).head<2>() - pre_pt.head<2>()).norm() * 1000.0;
    std::cout << "[Global Grasp] Started! raw=(" << tx << "," << ty << ") -> centered pick=("
              << gx << ", " << gy << ", " << pick_z << " m, pre_xy=" << std::fixed << std::setprecision(1)
              << pre_xy_err_mm << "mm, pick_err=" << pick_err_mm
              << "mm) -> DROP ZONE=(" << dx << ", " << dy << ", " << place_z << " m)\n";
}

void startPostIbvsGraspSequence() {
    Vec5 q_hover = currentQ5();
    Vec3 ee_aligned = g_app.planner.forwardEE(q_hover, g_app.calib.grip_open_rad);
    startDirectGraspAt(ee_aligned.x(), ee_aligned.y(), true);
}

// 一键自动标定腕部相机理想抓取像素 (u*, v*) + 2x2 逆图像雅可比 K_ibvs（彻底消除 MuJoCo 偏差、舵机虚位与透视偏差！）
void startIbvsAutoCalib() {
    if (!g_app.torque_on) {
        g_app.status_msg = "Press [T] to enable torque first, then press [A]!";
        std::cout << "[Auto-IBVS] Torque is OFF! Place open jaws straddling cube -> [T] -> [A].\n";
        return;
    }
    Vec5 q0 = currentQ5();
    Vec3 ee0 = g_app.planner.forwardEE(q0, g_app.calib.grip_open_rad);
    // 自动顺带标定最真实的桌面抓取高度（限幅 18~36mm，防止举太高只夹到方块上边缘）
    double measured_pick_z = std::clamp(ee0.z(), 0.018, 0.036);
    g_app.calib.table_z = measured_pick_z + 0.015;

    double r_norm = std::max(0.05, std::hypot(ee0.x(), ee0.y()));
    double rx = ee0.x() / r_norm;
    double ry = ee0.y() / r_norm;
    double tx = -ry;
    double ty = rx;

    // 悬停高度用 0.075m：全工作空间 q4 腕关节绝不触限位，前后/左右雅可比完全无畸变！
    constexpr double kHoverZ = 0.075;
    double step_m = 0.015;
    Vec3 p0(ee0.x(), ee0.y(), kHoverZ);
    Vec3 p1(ee0.x() + step_m * rx, ee0.y() + step_m * ry, kHoverZ);
    Vec3 p2(ee0.x() + step_m * tx, ee0.y() + step_m * ty, kHoverZ);

    bool ok0 = g_app.planner.solveCollisionFreeIK(p0, q0, g_app.calib.grip_open_rad, false, g_app.cal_q[0]);
    bool ok1 = ok0 && g_app.planner.solveCollisionFreeIK(p1, g_app.cal_q[0], g_app.calib.grip_open_rad, false, g_app.cal_q[1]);
    bool ok2 = ok1 && g_app.planner.solveCollisionFreeIK(p2, g_app.cal_q[0], g_app.calib.grip_open_rad, false, g_app.cal_q[2]);
    if (!ok0 || !ok1 || !ok2) {
        g_app.status_msg = "Auto-IBVS Calib IK failed! Place cube near desk center (~22cm) & retry [A]";
        std::cout << "[Auto-IBVS] IK failed (" << ok0 << ok1 << ok2 << ") at ee0=("
                  << ee0.x() << "," << ee0.y() << "," << ee0.z() << ")\n";
        return;
    }

    g_app.cal_step = 0;
    g_app.cal_moving = true;
    g_app.cal_settle_t = 0.0;
    g_app.cal_sum_u = g_app.cal_sum_v = 0.0;
    g_app.cal_cnt = 0;
    g_app.cal_step_m = step_m;
    g_app.grip_goal = g_app.calib.grip_open_rad;
    g_app.traj.reset({q0, g_app.cal_q[0]}, 0.50, 0.50);
    g_app.traj_t = 0.0;
    g_app.exec_state = RealExecState::IBVS_AUTO_CALIB;
    g_app.status_msg = "Auto-IBVS Calib 1/3: Lifting straight up to measure (u*, v*)...";
    std::cout << "[Auto-IBVS] Started! Recorded pick_z=" << measured_pick_z
              << " m -> Lifting to P0=(" << p0.x() << ", " << p0.y() << ", " << kHoverZ << ")\n";
}

void planVisionPickPlace() {
    if (!g_app.torque_on) {
        g_app.status_msg = "Press [T] to enable torque first!";
        std::cout << "[Key V] Ignored: Torque is OFF! Press [T] to enable torque first.\n";
        return;
    }
    if (!g_app.vis_has_target) {
        g_app.status_msg = "No target cube detected! (Press [M] to switch color)";
        std::cout << "[Key V] No target cube detected in camera (has_H=" << g_app.calib.has_homography << ").\n";
        return;
    }
    Vec3 obj = g_app.vis_target_world;
    if (obj.x() < 0.12 || obj.x() > 0.34 || std::fabs(obj.y()) > 0.23) {
        std::ostringstream oss;
        oss << "Detected target (" << std::fixed << std::setprecision(2)
            << obj.x() << ", " << obj.y() << ") outside safe workspace!";
        g_app.status_msg = oss.str();
        std::cout << "[Safety] " << g_app.status_msg << "\n";
        return;
    }

    // 最佳模式：全局俯视相机粗趋近 + 腕部相机自标定 2x2 逆雅可比闭环 IBVS 精对准（<2mm，彻底免疫虚位与建模误差！）
    if (g_app.calib.has_homography && g_app.calib.has_ibvs_jac) {
        double r_norm = std::max(0.05, std::hypot(obj.x(), obj.y()));
        double gx = obj.x() + g_app.calib.pick_radial_offset * (obj.x() / r_norm);
        double gy = obj.y() + g_app.calib.pick_radial_offset * (obj.y() / r_norm);
        Vec5 q_cur = currentQ5();
        Vec3 pre_pick(gx, gy, 0.075);
        Vec5 q_pre;
        if (!g_app.planner.solveCollisionFreeIK(pre_pick, q_cur, g_app.calib.grip_open_rad, false, q_pre)) {
            g_app.status_msg = "Coarse Approach IK failed (move cube closer to center)";
            std::cout << "[DualCam+IBVS] Coarse IK failed at (" << gx << ", " << gy << ", 0.075)\n";
            return;
        }
        PlanResult rrt1 = g_app.planner.plan(q_cur, q_pre, g_app.calib.grip_open_rad, false, g_app.rrt_cfg);
        std::vector<Vec5> app_path = rrt1.success ? rrt1.smooth_path : std::vector<Vec5>{q_cur, q_pre};

        g_app.grip_goal = g_app.calib.grip_open_rad;
        g_app.traj.reset(app_path, 0.55, 0.50);
        g_app.traj_t = 0.0;
        g_app.ibvs_ee_target = pre_pick;
        g_app.ibvs_timer = 0.0;
        g_app.ibvs_ok_timer = 0.0;
        g_app.ibvs_err_px = 999.0;
        g_app.ibvs_iter = 0;
        g_app.ibvs_moving = false;
        g_app.ibvs_settle_t = 0.0;
        g_app.ibvs_sum_u = g_app.ibvs_sum_v = 0.0;
        g_app.ibvs_cnt = 0;
        g_app.exec_state = RealExecState::VISION_APPROACH;
        g_app.status_msg = "DualCam Stage 1/2: Global Coarse Approach -> Wrist IBVS Lock";
        g_app.vis_path.clear();
        for (const auto& q : app_path) g_app.vis_path.push_back(g_app.planner.forwardEE(q, g_app.calib.grip_open_rad));
        std::cout << "[DualCam+IBVS] Stage 1 Coarse Approach to (" << gx << ", " << gy << ", 0.075 m)\n";
        return;
    }

    // 若尚未运行 [A] 腕部雅可比自标定，则先用全局单应性直接抓，并提示一键校准
    if (g_app.calib.has_homography) {
        std::cout << "[DualCam] Global Homography grasp (" << obj.x() << ", " << obj.y()
                  << " m). Tip: Straddle cube with open jaws -> [T] -> [A] for <2mm Wrist IBVS!\n";
        startDirectGraspAt(obj.x(), obj.y(), false);
        return;
    }

    // 单相机未标定全局时，走粗趋近 + 腕部 IBVS
    Vec5 q_cur = currentQ5();
    Vec3 pre_pick(obj.x(), obj.y(), std::max(0.11, obj.z() + 0.10));
    Vec5 q_pre;
    if (!g_app.planner.solveCollisionFreeIK(pre_pick, q_cur, g_app.calib.grip_open_rad, false, q_pre)) {
        g_app.status_msg = "Coarse Approach IK failed (move cube closer to center)";
        return;
    }
    PlanResult rrt1 = g_app.planner.plan(q_cur, q_pre, g_app.calib.grip_open_rad, false, g_app.rrt_cfg);
    std::vector<Vec5> app_path = rrt1.success ? rrt1.smooth_path : std::vector<Vec5>{q_cur, q_pre};

    g_app.grip_goal = g_app.calib.grip_open_rad;
    g_app.traj.reset(app_path, 0.55, 0.50);
    g_app.traj_t = 0.0;
    g_app.ibvs_ee_target = pre_pick;
    g_app.ibvs_timer = 0.0;
    g_app.ibvs_ok_timer = 0.0;
    g_app.ibvs_err_px = 999.0;
    g_app.exec_state = RealExecState::VISION_APPROACH;
    g_app.status_msg = "Vision Stage 1: RRT Coarse Approach -> IBVS Fine Align";
    g_app.vis_path.clear();
    for (const auto& q : app_path) g_app.vis_path.push_back(g_app.planner.forwardEE(q, g_app.calib.grip_open_rad));
}

void keyboard(GLFWwindow* window, int key, int, int act, int) {
    if (act != GLFW_PRESS) return;

    // 任意时刻按 Space 或 ESC 立刻急停卸力！
    if (key == GLFW_KEY_SPACE) {
        emergencyStop("SPACE key");
        return;
    }
    if (key == GLFW_KEY_ESCAPE) {
        emergencyStop("ESC exit");
        glfwSetWindowShouldClose(window, GLFW_TRUE);
        return;
    }

    // 影子模式下的零点与方向实时标定热键（1..6 翻转方向, Z 设当前为零点, K 恢复2048零点, S 保存标定）
    if (!g_app.torque_on) {
        if (key >= GLFW_KEY_1 && key <= GLFW_KEY_6) {
            int j = key - GLFW_KEY_1;
            g_app.calib.sign[j] = -g_app.calib.sign[j];
            std::cout << "[Calib] Flipped Joint " << (j + 1) << " sign -> " << g_app.calib.sign[j] << "\n";
            g_app.status_msg = "Flipped Joint " + std::to_string(j + 1) + " sign (Press [S] to save)";
            return;
        }
        if (key == GLFW_KEY_Z) {
            for (int i = 0; i < 6; ++i) g_app.calib.zero_raw[i] = static_cast<double>(g_app.telem.raw_pos[i]);
            std::cout << "[Calib] Set current pose as Zero (0 rad) for all 6 joints!\n";
            g_app.status_msg = "Current pose set as ZERO! Press [S] to save";
            return;
        }
        if (key == GLFW_KEY_K) {
            for (int i = 0; i < 6; ++i) g_app.calib.zero_raw[i] = 2048.0;
            std::cout << "[Calib] Restored factory 2048 center zero for all 6 joints.\n";
            g_app.status_msg = "Restored factory 2048 zero (Press [S] to save)";
            return;
        }
        if (key == GLFW_KEY_G) {
            g_app.calib.grip_closed_rad = g_app.telem.q_rad[5];
            std::cout << "[Calib] Recorded Gripper CLOSED = " << (g_app.calib.grip_closed_rad * 180.0 / kPi) << " deg\n";
            g_app.status_msg = "Recorded Gripper CLOSED pose! (Press [S] to save)";
            return;
        }
        if (key == GLFW_KEY_B) {
            g_app.calib.grip_open_rad = g_app.telem.q_rad[5];
            std::cout << "[Calib] Recorded Gripper OPEN = " << (g_app.calib.grip_open_rad * 180.0 / kPi) << " deg\n";
            g_app.status_msg = "Recorded Gripper OPEN pose! (Press [S] to save)";
            return;
        }
    }

    if (key == GLFW_KEY_M) {
        int next_c = (g_app.target_color.load() + 1) % 3;
        g_app.target_color.store(next_c);
        const char* cnames[3] = {"GREEN", "RED", "BLUE"};
        g_app.status_msg = std::string("Vision Target Color -> ") + cnames[next_c];
        std::cout << "[Vision] Target color switched to " << cnames[next_c] << "\n";
    } else if (key == GLFW_KEY_LEFT_BRACKET) {
        g_app.grip_goal = std::clamp(g_app.grip_goal - 0.09, -0.55, 1.50);
        g_app.calib.grip_closed_rad = g_app.grip_goal;
        g_app.status_msg = "Gripper tightened (-5 deg, press [S] to save)";
    } else if (key == GLFW_KEY_RIGHT_BRACKET) {
        g_app.grip_goal = std::clamp(g_app.grip_goal + 0.09, -0.55, 1.50);
        g_app.calib.grip_open_rad = g_app.grip_goal;
        g_app.status_msg = "Gripper widened (+5 deg, press [S] to save)";
    } else if (key == GLFW_KEY_U) {
        g_app.calib.table_z += 0.005;
        g_app.status_msg = "Raised pick height table_z +5mm (press [S] to save)";
    } else if (key == GLFW_KEY_J) {
        g_app.calib.table_z = std::max(-0.02, g_app.calib.table_z - 0.005);
        g_app.status_msg = "Lowered pick height table_z -5mm (press [S] to save)";
    } else if (key == GLFW_KEY_EQUAL) {
        g_app.calib.cam_pitch_deg += 2.0;
        g_app.status_msg = "Cam pitch +2 deg -> " + std::to_string(static_cast<int>(g_app.calib.cam_pitch_deg)) + " deg (press [S] to save)";
    } else if (key == GLFW_KEY_MINUS) {
        g_app.calib.cam_pitch_deg -= 2.0;
        g_app.status_msg = "Cam pitch -2 deg -> " + std::to_string(static_cast<int>(g_app.calib.cam_pitch_deg)) + " deg (press [S] to save)";
    } else if (key == GLFW_KEY_L) {
        g_app.vis_latched = !g_app.vis_latched;
        g_app.status_msg = g_app.vis_latched ? "Cube world position LOCKED on desk" : "Cube live tracking RESUMED";
    } else if (key == GLFW_KEY_I) {
        // 一键标定 IBVS 理想抓取像素十字星 (u*, v*)：把夹爪悬停在绿块正上方 ~10cm 时按 I + S！
        std::lock_guard<std::mutex> lk(g_app.cam_mtx);
        if (g_app.cam_det_valid) {
            g_app.calib.ibvs_u = g_app.cam_det_uv.x;
            g_app.calib.ibvs_v = g_app.cam_det_uv.y;
            std::cout << "[IBVS Calib] Set target crosshair (u*, v*) = ("
                      << g_app.calib.ibvs_u << ", " << g_app.calib.ibvs_v << ")\n";
            g_app.status_msg = "IBVS crosshair calibrated! Press [S] to save";
        } else {
            g_app.status_msg = "IBVS calib failed: cube not visible in camera!";
        }
    } else if (key == GLFW_KEY_N) {
        // 30 秒免尺子 4 点单应性标定：用夹爪指尖轻触绿块中心，按 N 采集第 1~4 个角点！
        bool g_ok = false;
        cv::Point2f g_uv;
        {
            std::lock_guard<std::mutex> lk(g_app.cam_mtx);
            g_ok = g_app.gcam_det_valid;
            g_uv = g_app.gcam_det_uv;
        }
        if (!g_ok) {
            g_app.status_msg = "Global cam cannot see target cube! Move hand out of global view & retry [N]";
        } else {
            Vec6 qv;
            for (int i = 0; i < 6; ++i) qv[i] = g_app.telem.q_rad[i];
            Vec3 ee = g_app.planner.forwardEE(qv.head<5>(), qv[5]);
            g_app.calib_pix_pts.push_back(g_uv);
            g_app.calib_world_pts.emplace_back(static_cast<float>(ee.x()), static_cast<float>(ee.y()));
            size_t npts = g_app.calib_pix_pts.size();
            std::cout << "[Global Calib] Point " << npts << "/4: pixel=(" << g_uv.x << "," << g_uv.y
                      << ") <-> robot=(" << ee.x() << ", " << ee.y() << ") m\n";
            if (npts >= 4) {
                cv::Mat H = cv::findHomography(g_app.calib_pix_pts, g_app.calib_world_pts, 0);
                if (!H.empty() && H.rows == 3 && H.cols == 3) {
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c) g_app.calib.H_g2w[r * 3 + c] = H.at<double>(r, c);
                    g_app.calib.has_homography = true;
                    g_app.calib.table_z = std::clamp(ee.z(), 0.005, 0.045);
                    g_app.calib.save("config/real_calib.txt");
                    // 计算重投影误差 (mm)
                    double err_sum = 0.0;
                    for (size_t i = 0; i < npts; ++i) {
                        double u = g_app.calib_pix_pts[i].x, v = g_app.calib_pix_pts[i].y;
                        double w = g_app.calib.H_g2w[6] * u + g_app.calib.H_g2w[7] * v + g_app.calib.H_g2w[8];
                        double wx = (g_app.calib.H_g2w[0] * u + g_app.calib.H_g2w[1] * v + g_app.calib.H_g2w[2]) / w;
                        double wy = (g_app.calib.H_g2w[3] * u + g_app.calib.H_g2w[4] * v + g_app.calib.H_g2w[5]) / w;
                        err_sum += std::hypot(wx - g_app.calib_world_pts[i].x, wy - g_app.calib_world_pts[i].y);
                    }
                    double mean_mm = 1000.0 * err_sum / static_cast<double>(npts);
                    std::ostringstream oss;
                    oss << "Global Homography SOLVED & SAVED! err=" << std::fixed << std::setprecision(1) << mean_mm << " mm";
                    g_app.status_msg = oss.str();
                    std::cout << "[Global Calib] " << g_app.status_msg << "\n";
                    g_app.calib_pix_pts.clear();
                    g_app.calib_world_pts.clear();
                } else {
                    g_app.status_msg = "Homography solve failed (points collinear? Press [R] to restart)";
                }
            } else {
                g_app.status_msg = "Recorded Global Point " + std::to_string(npts) + "/4! Move cube to next corner & press [N]";
            }
        }
    } else if (key == GLFW_KEY_R) {
        g_app.calib_pix_pts.clear();
        g_app.calib_world_pts.clear();
        g_app.status_msg = "Cleared 4-point Global Calib buffer (ready for point 1/4)";
    } else if (key == GLFW_KEY_S) {
        if (g_app.calib.save("config/real_calib.txt")) {
            g_app.status_msg = "Saved calibration to config/real_calib.txt";
            std::cout << "[Calib] Saved config/real_calib.txt\n";
        }
    } else if (key == GLFW_KEY_T) {
        if (!g_app.torque_on) {
            if (!g_app.telem.all_online) {
                g_app.status_msg = "Cannot enable torque: not all 6 servos online!";
                return;
            }
            // 上电前先同步当前真机位置作为初始目标（零跳变）并写低速安全限幅
            g_app.q_cmd = g_app.telem.q_rad;
            g_app.grip_goal = g_app.telem.q_rad[5];
            g_app.bus.configureSafetyLimits(25, 450, 550);
            g_app.bus.syncWriteGoals(g_app.q_cmd, g_app.calib);
            g_app.bus.setTorqueEnable(true);
            g_app.torque_on = true;
            g_app.exec_state = RealExecState::IDLE;
            g_app.status_msg = "TORQUE ON (Holding Pose) - Now press [H]=Home [O/C]=Grip [P]=RRT [V]=Vision";
            if (g_app.window) glfwSetWindowTitle(g_app.window, "SO-101 Real Hardware Digital Twin [TORQUE ON - ACTIVE]");
            std::cout << "[Safety] Torque ENABLED (holding current pose; press H/O/C/P/V to move).\n";
        } else {
            emergencyStop("T toggle OFF");
        }
    } else if (key == GLFW_KEY_H) {
        if (!g_app.torque_on) {
            g_app.status_msg = "Press [T] to enable torque first!";
            std::cout << "[Key H] Torque is OFF! Press [T] first.\n";
            return;
        }
        // 平滑缓慢回到安全俯视扫描 Home 姿态
        Vec5 q_home;
        q_home << 0.0, -0.35, 0.72, 0.92, 0.0;
        startSingleTraj({currentQ5(), q_home}, 0.55, "Moving Smoothly to Safe Scan Home");
    } else if (key == GLFW_KEY_O) {
        if (!g_app.torque_on) { g_app.status_msg = "Press [T] to enable torque first!"; return; }
        g_app.grip_goal = g_app.calib.grip_open_rad;
        g_app.status_msg = "Opening Gripper";
    } else if (key == GLFW_KEY_C) {
        if (!g_app.torque_on) { g_app.status_msg = "Press [T] to enable torque first!"; return; }
        g_app.grip_goal = g_app.calib.grip_closed_rad;
        g_app.status_msg = "Closing Gripper";
    } else if (key == GLFW_KEY_P) {
        planRealRRTDemo();
    } else if (key == GLFW_KEY_V) {
        planVisionPickPlace();
    } else if (key == GLFW_KEY_A) {
        startIbvsAutoCalib();
    } else if (key == GLFW_KEY_D) {
        // 一键示教目标放置区 (DROP ZONE)：将闭合指尖移至你想放置方块的桌面位置，按 [D] 即刻设定并保存！
        Vec6 qv;
        for (int i = 0; i < 6; ++i) qv[i] = g_app.telem.q_rad[i];
        Vec3 ee = g_app.planner.forwardEE(qv.head<5>(), qv[5]);
        g_app.calib.drop_x = std::clamp(ee.x(), 0.13, 0.32);
        g_app.calib.drop_y = std::clamp(ee.y(), -0.21, 0.21);
        g_app.calib.save("config/real_calib.txt");
        std::ostringstream oss;
        oss << "DROP ZONE set & saved -> (" << std::fixed << std::setprecision(3)
            << g_app.calib.drop_x << ", " << g_app.calib.drop_y << ") m";
        g_app.status_msg = oss.str();
        std::cout << "[Drop Zone] " << g_app.status_msg << "\n";
    } else if (key == GLFW_KEY_UP || key == GLFW_KEY_DOWN || key == GLFW_KEY_LEFT || key == GLFW_KEY_RIGHT) {
        // 方向键实时微调抓取中心 ±3mm（↑沿臂往前 / ↓沿臂往后 / ←往左 / →往右，闭环 IBVS 后同样生效！按 [S] 保存）
        if (key == GLFW_KEY_UP)    g_app.calib.pick_trim_x += 0.003;
        if (key == GLFW_KEY_DOWN)  g_app.calib.pick_trim_x -= 0.003;
        if (key == GLFW_KEY_LEFT)  g_app.calib.pick_trim_y += 0.003;
        if (key == GLFW_KEY_RIGHT) g_app.calib.pick_trim_y -= 0.003;
        std::ostringstream oss;
        oss << "Pick Trim (Fwd/Back, Left/Right)=(" << std::showpos << static_cast<int>(std::lround(g_app.calib.pick_trim_x * 1000.0))
            << "," << static_cast<int>(std::lround(g_app.calib.pick_trim_y * 1000.0)) << ")mm (Press [S] to save)";
        g_app.status_msg = oss.str();
        std::cout << "[Trim] " << g_app.status_msg << "\n";
    }
}

// 通用颜色块检测辅助（支持 GREEN / RED / BLUE）
bool detectColorCube(const cv::Mat& frame, int cmode, double min_area, double max_y_ratio, cv::Point2f& out_uv, cv::Rect& out_box, double& out_area) {
    cv::Mat hsv, mask1, mask2, mask;
    cv::cvtColor(frame, hsv, cv::COLOR_BGR2HSV);
    if (cmode == 0) {
        cv::inRange(hsv, cv::Scalar(35, 65, 45), cv::Scalar(92, 255, 255), mask);
    } else if (cmode == 1) {
        cv::inRange(hsv, cv::Scalar(0, 110, 70), cv::Scalar(12, 255, 255), mask1);
        cv::inRange(hsv, cv::Scalar(168, 110, 70), cv::Scalar(180, 255, 255), mask2);
        mask = mask1 | mask2;
    } else {
        cv::inRange(hsv, cv::Scalar(98, 80, 50), cv::Scalar(132, 255, 255), mask);
    }
    cv::erode(mask, mask, cv::Mat(), cv::Point(-1, -1), 1);
    cv::dilate(mask, mask, cv::Mat(), cv::Point(-1, -1), 2);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    double best_area = 0.0;
    int best_idx = -1;
    for (size_t i = 0; i < contours.size(); ++i) {
        double a = cv::contourArea(contours[i]);
        cv::Rect r = cv::boundingRect(contours[i]);
        bool inside = (r.x > 2) && (r.y > 2) &&
                      (r.x + r.width < frame.cols - 2) &&
                      (r.y + r.height < static_cast<int>(frame.rows * max_y_ratio));
        if (a > min_area && a > best_area && inside) {
            best_area = a;
            best_idx = static_cast<int>(i);
        }
    }
    if (best_idx < 0) return false;
    cv::Moments mu = cv::moments(contours[best_idx]);
    if (mu.m00 <= 1e-3) return false;
    out_uv = cv::Point2f(static_cast<float>(mu.m10 / mu.m00), static_cast<float>(mu.m01 / mu.m00));
    out_box = cv::boundingRect(contours[best_idx]);
    out_area = best_area;
    return true;
}

// 按设备名称区分腕部相机 (2M) 与全局相机 (WN CAMERA / 其他外接)，避免混用
int openNamedCamera(cv::VideoCapture& cap, const std::string& requested, bool want_global) {
    auto tryOpen = [&](int idx) -> bool {
        cap.release();
        if (!cap.open(idx, cv::CAP_V4L2)) return false;
        cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
        cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
        cap.set(cv::CAP_PROP_FPS, 30);
        cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
        cv::Mat probe;
        for (int k = 0; k < 5; ++k) {
            if (cap.read(probe) && !probe.empty()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
        }
        cap.release();
        return false;
    };

    if (requested != "auto") {
        size_t pos = requested.find("video");
        try {
            int idx = (pos != std::string::npos) ? std::stoi(requested.substr(pos + 5)) : std::stoi(requested);
            if (tryOpen(idx)) return idx;
        } catch (...) {}
        return -1;
    }

    std::vector<int> exact_match, other_ext;
    for (int idx = 0; idx < 10; ++idx) {
        std::ifstream nf("/sys/class/video4linux/video" + std::to_string(idx) + "/name");
        if (!nf.is_open()) continue;
        std::string name;
        std::getline(nf, name);
        bool is_builtin = (name.find("Integrated") != std::string::npos || name.find("Built-in") != std::string::npos);
        if (is_builtin) continue;
        bool is_wrist_2m = (name.find("2M") != std::string::npos);
        if ((!want_global && is_wrist_2m) || (want_global && !is_wrist_2m)) {
            exact_match.push_back(idx);
        } else {
            other_ext.push_back(idx);
        }
    }
    for (int idx : exact_match) {
        if (tryOpen(idx)) return idx;
    }
    // 只有单摄时，腕部相机允许回退到其他外接相机；全局相机绝不抢占腕部相机
    if (!want_global) {
        for (int idx : other_ext) {
            if (tryOpen(idx)) return idx;
        }
    }
    return -1;
}

// 后台线程 1：腕部相机 (Eye-in-Hand) 采图 + IBVS 检测
void wristCameraLoop(const std::string& cam_dev) {
    cv::VideoCapture cap;
    int cam_idx = openNamedCamera(cap, cam_dev, false);
    if (cam_idx < 0) {
        std::cerr << "[WristCam] Warning: no wrist camera found\n";
        return;
    }
    std::cout << "[WristCam] Streaming SO-101 wrist camera on /dev/video" << cam_idx << " (MJPG 640x480 @ 30fps)\n";

    cv::Mat frame, small_bgr, small_rgb;
    bool printed_first = false;
    int fail_streak = 0;
    while (g_app.cam_running.load()) {
        if (!cap.read(frame) || frame.empty()) {
            if (++fail_streak >= 20) {
                cap.release();
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
                int ni = openNamedCamera(cap, cam_dev, false);
                if (ni >= 0) fail_streak = 0;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            continue;
        }
        fail_streak = 0;

        int cmode = g_app.target_color.load();
        const char* cnames[3] = {"GREEN", "RED", "BLUE"};
        int tx = static_cast<int>(g_app.calib.ibvs_u);
        int ty = static_cast<int>(g_app.calib.ibvs_v);
        cv::drawMarker(frame, cv::Point(tx, ty), cv::Scalar(255, 255, 0), cv::MARKER_CROSS, 24, 2);
        cv::circle(frame, cv::Point(tx, ty), 14, cv::Scalar(255, 255, 0), 1);

        cv::Point2f det_uv(320.f, 240.f);
        cv::Rect box;
        double area = 0.0;
        bool det_ok = detectColorCube(frame, cmode, 250.0, 0.98, det_uv, box, area);
        if (det_ok) {
            cv::rectangle(frame, box, cv::Scalar(0, 255, 0), 3);
            cv::circle(frame, cv::Point(static_cast<int>(det_uv.x), static_cast<int>(det_uv.y)), 6, cv::Scalar(0, 255, 255), -1);
            cv::line(frame, cv::Point(tx, ty), cv::Point(static_cast<int>(det_uv.x), static_cast<int>(det_uv.y)), cv::Scalar(0, 255, 255), 2);
        }

        std::string hdr = std::string("WRIST [") + cnames[cmode] + "]" + (det_ok ? " LOCKED" : "");
        if (g_app.exec_state == RealExecState::VISION_IBVS_ALIGN && det_ok) {
            hdr = "IBVS err=" + std::to_string(static_cast<int>(std::hypot(det_uv.x - tx, det_uv.y - ty))) + "px";
        }
        cv::putText(frame, hdr, cv::Point(12, 30), cv::FONT_HERSHEY_SIMPLEX, 0.75,
                    det_ok ? cv::Scalar(0, 255, 0) : cv::Scalar(255, 255, 255), 2);

        cv::resize(frame, small_bgr, cv::Size(AppState::kPipW, AppState::kPipH));
        cv::cvtColor(small_bgr, small_rgb, cv::COLOR_BGR2RGB);
        {
            std::lock_guard<std::mutex> lk(g_app.cam_mtx);
            g_app.cam_frame_w = frame.cols;
            g_app.cam_frame_h = frame.rows;
            g_app.cam_det_valid = det_ok;
            g_app.cam_det_uv = det_uv;
            g_app.cam_det_area = area;
            g_app.pip_rgb.assign(small_rgb.data, small_rgb.data + small_rgb.total() * small_rgb.elemSize());
            g_app.cam_has_frame = true;
        }
        if (!printed_first) {
            std::cout << "[WristCam] First live frame displayed\n";
            printed_first = true;
        }
    }
    cap.release();
}

// 后台线程 2：全局俯视相机 (Eye-to-Hand, WN CAMERA 1080) 采图 + 全局桌面绿块持续追踪
void globalCameraLoop(const std::string& gcam_dev) {
    cv::VideoCapture cap;
    int cam_idx = openNamedCamera(cap, gcam_dev, true);
    if (cam_idx < 0) {
        std::cout << "[GlobalCam] No second (global) USB camera found; running single-camera wrist mode.\n";
        return;
    }
    std::cout << "[GlobalCam] Streaming Global Overhead camera on /dev/video" << cam_idx << " (MJPG 640x480 @ 30fps)\n";

    cv::Mat frame, small_bgr, small_rgb;
    bool printed_first = false;
    int fail_streak = 0;
    while (g_app.cam_running.load()) {
        if (!cap.read(frame) || frame.empty()) {
            if (++fail_streak >= 20) {
                cap.release();
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
                int ni = openNamedCamera(cap, gcam_dev, true);
                if (ni >= 0) fail_streak = 0;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            continue;
        }
        fail_streak = 0;

        int cmode = g_app.target_color.load();
        const char* cnames[3] = {"GREEN", "RED", "BLUE"};
        cv::Point2f det_uv(320.f, 240.f);
        cv::Rect box;
        double area = 0.0;
        // 全局俯视画面绿块面积较小（~150~2000 px），min_area=100 即可稳定全桌面锁定
        bool det_ok = detectColorCube(frame, cmode, 100.0, 0.96, det_uv, box, area);
        if (det_ok) {
            cv::rectangle(frame, box, cv::Scalar(0, 255, 255), 3);
            cv::circle(frame, cv::Point(static_cast<int>(det_uv.x), static_cast<int>(det_uv.y)), 5, cv::Scalar(0, 0, 255), -1);
        }
        // 若单应性已标定，把目标放置区 DROP ZONE（5x5cm 青色方框）反投影绘制到真实全局相机画面上！
        if (g_app.calib.has_homography) {
            cv::Mat H(3, 3, CV_64F);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) H.at<double>(r, c) = g_app.calib.H_g2w[r * 3 + c];
            cv::Mat Hinv;
            if (cv::invert(H, Hinv) > 1e-9) {
                auto worldToPix = [&](double wx, double wy) -> cv::Point {
                    double ww = Hinv.at<double>(2, 0) * wx + Hinv.at<double>(2, 1) * wy + Hinv.at<double>(2, 2);
                    if (std::fabs(ww) < 1e-9) return cv::Point(-100, -100);
                    double u = (Hinv.at<double>(0, 0) * wx + Hinv.at<double>(0, 1) * wy + Hinv.at<double>(0, 2)) / ww;
                    double v = (Hinv.at<double>(1, 0) * wx + Hinv.at<double>(1, 1) * wy + Hinv.at<double>(1, 2)) / ww;
                    return cv::Point(static_cast<int>(std::lround(u)), static_cast<int>(std::lround(v)));
                };
                double dx = g_app.calib.drop_x, dy = g_app.calib.drop_y, hs = 0.025;
                std::vector<cv::Point> quad = {
                    worldToPix(dx - hs, dy - hs), worldToPix(dx + hs, dy - hs),
                    worldToPix(dx + hs, dy + hs), worldToPix(dx - hs, dy + hs)
                };
                cv::Point d_ctr = worldToPix(dx, dy);
                if (d_ctr.x >= 0 && d_ctr.x < frame.cols && d_ctr.y >= 0 && d_ctr.y < frame.rows) {
                    cv::polylines(frame, quad, true, cv::Scalar(255, 220, 0), 2);
                    cv::drawMarker(frame, d_ctr, cv::Scalar(255, 220, 0), cv::MARKER_CROSS, 16, 2);
                    cv::putText(frame, "DROP", d_ctr + cv::Point(-22, -16), cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 220, 0), 2);
                    if (det_ok) {
                        cv::arrowedLine(frame, cv::Point(static_cast<int>(det_uv.x), static_cast<int>(det_uv.y)),
                                        d_ctr, cv::Scalar(255, 220, 0), 2, cv::LINE_AA, 0, 0.12);
                    }
                }
            }
        }
        // 绘制已采集的单应性标定角点
        for (size_t i = 0; i < g_app.calib_pix_pts.size(); ++i) {
            cv::Point pt(static_cast<int>(g_app.calib_pix_pts[i].x), static_cast<int>(g_app.calib_pix_pts[i].y));
            cv::circle(frame, pt, 7, cv::Scalar(255, 0, 255), 2);
            cv::putText(frame, "P" + std::to_string(i + 1), pt + cv::Point(8, -6), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 0, 255), 2);
        }
        std::string hdr = std::string("GLOBAL [") + cnames[cmode] + "] " +
                          (g_app.calib.has_homography ? "CALIB-OK" : ("UN-CALIB (" + std::to_string(g_app.calib_pix_pts.size()) + "/4)"));
        cv::putText(frame, hdr, cv::Point(12, 30), cv::FONT_HERSHEY_SIMPLEX, 0.72,
                    g_app.calib.has_homography ? cv::Scalar(0, 255, 255) : cv::Scalar(0, 180, 255), 2);

        cv::resize(frame, small_bgr, cv::Size(AppState::kPipW, AppState::kPipH));
        cv::cvtColor(small_bgr, small_rgb, cv::COLOR_BGR2RGB);
        {
            std::lock_guard<std::mutex> lk(g_app.cam_mtx);
            g_app.gcam_det_valid = det_ok;
            g_app.gcam_det_uv = det_uv;
            g_app.gcam_det_area = area;
            g_app.gpip_rgb.assign(small_rgb.data, small_rgb.data + small_rgb.total() * small_rgb.elemSize());
            g_app.gcam_has_frame = true;
        }
        if (!printed_first) {
            std::cout << "[GlobalCam] First live frame displayed\n";
            printed_first = true;
        }
    }
    cap.release();
}

// 通用 OpenGL 2D 画中画绘制（右上角=全局青框，右下角=腕部绿框）
void drawOnePiP(int win_w, int win_h, GLuint& tex_id, const std::vector<unsigned char>& pixels,
                float y_bottom, float r_b, float g_b, float b_b) {
    if (pixels.size() != static_cast<size_t>(AppState::kPipW * AppState::kPipH * 3)) return;
    if (tex_id == 0) {
        glGenTextures(1, &tex_id);
        glBindTexture(GL_TEXTURE_2D, tex_id);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, AppState::kPipW, AppState::kPipH, 0, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
    } else {
        glBindTexture(GL_TEXTURE_2D, tex_id);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, AppState::kPipW, AppState::kPipH, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
    }

    glPushAttrib(GL_ALL_ATTRIB_BITS);
    glViewport(0, 0, win_w, win_h);
    glMatrixMode(GL_PROJECTION);
    glPushMatrix();
    glLoadIdentity();
    glOrtho(0, win_w, 0, win_h, -1, 1);
    glMatrixMode(GL_MODELVIEW);
    glPushMatrix();
    glLoadIdentity();

    glDisable(GL_DEPTH_TEST);
    glDisable(GL_LIGHTING);
    glDisable(GL_CULL_FACE);

    const float x1 = static_cast<float>(win_w - 14);
    const float x0 = x1 - static_cast<float>(AppState::kPipW);
    const float y0 = y_bottom;
    const float y1 = y0 + static_cast<float>(AppState::kPipH);

    glDisable(GL_TEXTURE_2D);
    glColor3f(r_b, g_b, b_b);
    glBegin(GL_QUADS);
    glVertex2f(x0 - 3, y0 - 3); glVertex2f(x1 + 3, y0 - 3);
    glVertex2f(x1 + 3, y1 + 3); glVertex2f(x0 - 3, y1 + 3);
    glEnd();

    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, tex_id);
    glColor3f(1.0f, 1.0f, 1.0f);
    glBegin(GL_QUADS);
    glTexCoord2f(0.0f, 1.0f); glVertex2f(x0, y0);
    glTexCoord2f(1.0f, 1.0f); glVertex2f(x1, y0);
    glTexCoord2f(1.0f, 0.0f); glVertex2f(x1, y1);
    glTexCoord2f(0.0f, 0.0f); glVertex2f(x0, y1);
    glEnd();

    glMatrixMode(GL_MODELVIEW);
    glPopMatrix();
    glMatrixMode(GL_PROJECTION);
    glPopMatrix();
    glPopAttrib();
}

void drawCameraPiP(int win_w, int win_h) {
    static GLuint wrist_tex = 0;
    static GLuint global_tex = 0;
    std::vector<unsigned char> wpix, gpix;
    {
        std::lock_guard<std::mutex> lk(g_app.cam_mtx);
        if (g_app.cam_has_frame) wpix = g_app.pip_rgb;
        if (g_app.gcam_has_frame) gpix = g_app.gpip_rgb;
    }
    // 右下角：腕部相机（绿框）
    if (!wpix.empty()) {
        drawOnePiP(win_w, win_h, wrist_tex, wpix, 14.0f, 0.15f, 0.90f, 0.45f);
    }
    // 右上角：全局俯视相机（青框）
    if (!gpix.empty()) {
        float top_y = static_cast<float>(win_h - AppState::kPipH - 14);
        drawOnePiP(win_w, win_h, global_tex, gpix, top_y, 0.10f, 0.82f, 0.95f);
    }
}

// 融合定位：优先使用已标定的“全局相机 4 点单应性矩阵”（机械臂移动零飘移、永不丢视野！）；
// 若全局尚未标定，则自动回退到腕部单目射线投影
void updateVisionRayProjection() {
    if (g_app.vis_latched) return;

    // 1. 优先：全局相机 4 点单应性定位（全程独立于机械臂姿态，机械臂怎么动方块都在桌面纹丝不动！）
    if (g_app.calib.has_homography) {
        bool g_ok = false;
        cv::Point2f g_uv;
        {
            std::lock_guard<std::mutex> lk(g_app.cam_mtx);
            g_ok = g_app.gcam_det_valid;
            g_uv = g_app.gcam_det_uv;
        }
        if (g_ok) {
            const auto& H = g_app.calib.H_g2w;
            double w = H[6] * g_uv.x + H[7] * g_uv.y + H[8];
            if (std::fabs(w) > 1e-6) {
                double wx = (H[0] * g_uv.x + H[1] * g_uv.y + H[2]) / w;
                double wy = (H[3] * g_uv.x + H[4] * g_uv.y + H[5]) / w;
                Vec3 hit(wx, wy, g_app.calib.table_z);
                if (!g_app.vis_smooth_init) {
                    g_app.vis_smooth_world = hit;
                    g_app.vis_smooth_init = true;
                } else {
                    g_app.vis_smooth_world = 0.75 * g_app.vis_smooth_world + 0.25 * hit;
                }
                g_app.vis_target_world = g_app.vis_smooth_world;
                g_app.vis_has_target = true;
            }
        }
        return;
    }

    // 2. 回退：未标定全局相机时，静止状态下用腕部单目射线投影
    if (g_app.exec_state != RealExecState::IDLE) return;

    bool det_ok = false;
    cv::Point2f uv;
    double area = 0.0;
    int fw = 640, fh = 480;
    {
        std::lock_guard<std::mutex> lk(g_app.cam_mtx);
        det_ok = g_app.cam_det_valid;
        uv = g_app.cam_det_uv;
        area = g_app.cam_det_area;
        fw = g_app.cam_frame_w;
        fh = g_app.cam_frame_h;
    }
    if (!det_ok || g_app.gripper_body_id < 0) return;

    g_app.vis_uv = uv;
    g_app.vis_area = area;
    constexpr double kRealFovYDeg = 55.0;
    double fovy_rad = kRealFovYDeg * kPi / 180.0;
    double fy = 0.5 * fh / std::tan(0.5 * fovy_rad);
    double fx = fy;
    double cx = 0.5 * fw;
    double cy = 0.5 * fh;
    double rx = (uv.x - cx) / fx;
    double ry = -(uv.y - cy) / fy;

    const double* gpos = g_d->xpos + 3 * g_app.gripper_body_id;
    const double* gmat = g_d->xmat + 9 * g_app.gripper_body_id;
    Vec3 p_g(gpos[0], gpos[1], gpos[2]);
    Mat3 R_g;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) R_g(r, c) = gmat[3 * r + c];

    Vec3 cam_o = p_g + R_g * Vec3(0.038, 0.0, -0.025);
    Vec3 cam_right = -R_g.col(1);
    double pitch = g_app.calib.cam_pitch_deg * kPi / 180.0;
    double cp = std::cos(pitch), sp = std::sin(pitch);
    Vec3 cam_up  =  cp * R_g.col(0) + sp * R_g.col(2);
    Vec3 cam_fwd = -cp * R_g.col(2) + sp * R_g.col(0);

    Vec3 ray_w = (rx * cam_right + ry * cam_up + cam_fwd).normalized();
    if (ray_w.z() < -0.18) {
        double t_hit = (g_app.calib.table_z - cam_o.z()) / ray_w.z();
        if (t_hit > 0.05 && t_hit < 0.65) {
            Vec3 hit = cam_o + t_hit * ray_w;
            if (!g_app.vis_smooth_init) {
                g_app.vis_smooth_world = hit;
                g_app.vis_smooth_init = true;
            } else {
                g_app.vis_smooth_world = 0.80 * g_app.vis_smooth_world + 0.20 * hit;
            }
            g_app.vis_target_world = g_app.vis_smooth_world;
            g_app.vis_has_target = true;
        }
    }
}

void drawVisPath() {
    // 1. 渲染青色目标放置区平台 (DROP ZONE)，方便 3D 孪生中直观确认放置位置
    if (g_scn.ngeom < g_scn.maxgeom) {
        const float drop_col[4] = {0.08f, 0.80f, 0.95f, 0.72f};
        mjvGeom* g = g_scn.geoms + g_scn.ngeom;
        mjtNum sz[3] = {0.032, 0.032, 0.004};
        mjtNum pos[3] = {g_app.calib.drop_x, g_app.calib.drop_y, 0.004};
        mjtNum mat[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        mjv_initGeom(g, mjGEOM_BOX, sz, pos, mat, drop_col);
        g->category = mjCAT_DECOR;
        g_scn.ngeom++;
    }
    // 2. 若真实相机锁定桌面物体，在 MuJoCo 3D 桌面实时渲染一个半透明绿色方块，方便抓取前目视校验定位精度！
    if (g_app.vis_has_target && g_scn.ngeom < g_scn.maxgeom) {
        const float box_col[4] = {0.1f, 0.92f, 0.25f, 0.78f};
        mjvGeom* g = g_scn.geoms + g_scn.ngeom;
        mjtNum sz[3] = {0.016, 0.016, 0.016};
        mjtNum pos[3] = {g_app.vis_target_world.x(), g_app.vis_target_world.y(), g_app.calib.table_z};
        mjtNum mat[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        mjv_initGeom(g, mjGEOM_BOX, sz, pos, mat, box_col);
        g->category = mjCAT_DECOR;
        g_scn.ngeom++;
    }
    // 2. 绘制规划出的绿色 3D 避障路径
    if (g_app.vis_path.size() < 2) return;
    const float green[4] = {0.1f, 0.95f, 0.3f, 0.85f};
    for (size_t i = 0; i + 1 < g_app.vis_path.size() && g_scn.ngeom < g_scn.maxgeom; ++i) {
        mjvGeom* g = g_scn.geoms + g_scn.ngeom;
        mjv_initGeom(g, mjGEOM_CAPSULE, nullptr, nullptr, nullptr, green);
        mjtNum a[3] = {g_app.vis_path[i].x(), g_app.vis_path[i].y(), g_app.vis_path[i].z()};
        mjtNum b[3] = {g_app.vis_path[i + 1].x(), g_app.vis_path[i + 1].y(), g_app.vis_path[i + 1].z()};
        mjv_connector(g, mjGEOM_CAPSULE, 0.004, a, b);
        g->category = mjCAT_DECOR;
        g_scn.ngeom++;
    }
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, onSigint);

    std::string port = "/dev/ttyACM0";
    std::string cam_dev = "auto";
    std::string gcam_dev = "auto";
    std::string xml_path = "model/scene_real.xml";
    std::string calib_path = "config/real_calib.txt";
    bool no_cam = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = argv[++i];
        else if (std::strcmp(argv[i], "--cam") == 0 && i + 1 < argc) cam_dev = argv[++i];
        else if (std::strcmp(argv[i], "--global-cam") == 0 && i + 1 < argc) gcam_dev = argv[++i];
        else if (std::strcmp(argv[i], "--no-cam") == 0) no_cam = true;
    }

    if (g_app.calib.load(calib_path)) {
        std::cout << "[Calib] Loaded " << calib_path << "\n";
    } else {
        std::cout << "[Calib] Using default factory 2048 zero & sign=+1 (verify in Shadow Mode, press [S] to save)\n";
    }

    char err[1024] = {0};
    g_m = mj_loadXML(xml_path.c_str(), nullptr, err, sizeof(err));
    if (!g_m) {
        std::cerr << "[MuJoCo] Failed to load " << xml_path << ": " << err << "\n";
        return 1;
    }
    g_d = mj_makeData(g_m);
    if (!g_app.arm.init(g_m, "grasp_center") || !g_app.planner.init(g_m, g_app.arm)) {
        std::cerr << "[Init] ArmModel / RRTPlanner init failed!\n";
        return 1;
    }
    g_app.gripper_body_id = mj_name2id(g_m, mjOBJ_BODY, "gripper");

    if (!g_app.bus.openPort(port)) {
        std::cerr << "[Hardware] Cannot open " << port << ". Run: sudo chmod 666 " << port << "\n";
        return 1;
    }
    // 启动强制关闭力矩（绝对安全）
    g_app.bus.setTorqueEnable(false);
    g_app.bus.readAll(g_app.calib, g_app.telem);
    g_app.q_cmd = g_app.telem.q_rad;
    g_app.grip_goal = g_app.telem.q_rad[5];

    std::cout << "=== SO-101 Real Hardware Digital Twin & Safe Planner ===\n"
              << "  Port: " << port << " | All 6 online: " << (g_app.telem.all_online ? "YES" : "NO") << "\n"
              << "  SHADOW MODE (Torque OFF): Move real arm by hand & check 3D sync!\n"
              << "    [1..6] Flip joint sign  [Z] Set Zero  [K] Factory 2048  [S] Save Calib\n"
              << "  ACTIVE MODE (Press [T] to enable safe torque):\n"
              << "    [H] Safe Scan Home  [O/C] Open/Close Gripper  [P] Real RRT-Connect Arc\n"
              << "    [V] Real Eye-in-Hand Vision Pick-and-Place    [Space/ESC] INSTANT E-STOP\n";

    std::thread wrist_thread, global_thread;
    if (!no_cam) {
        g_app.cam_running.store(true);
        wrist_thread  = std::thread(wristCameraLoop, cam_dev);
        global_thread = std::thread(globalCameraLoop, gcam_dev);
    }

    if (!glfwInit()) return 1;
    GLFWwindow* window = glfwCreateWindow(1200, 820, "SO-101 Real Hardware Digital Twin [SHADOW MODE - Torque OFF]", nullptr, nullptr);
    if (!window) {
        glfwTerminate();
        return 1;
    }
    g_app.window = window;
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    mjv_defaultCamera(&g_cam);
    mjv_defaultOption(&g_opt);
    mjv_defaultScene(&g_scn);
    mjr_defaultContext(&g_con);
    mjv_makeScene(g_m, &g_scn, 4000);
    mjr_makeContext(g_m, &g_con, mjFONTSCALE_150);

    g_cam.type = mjCAMERA_FREE;
    g_cam.lookat[0] = 0.16; g_cam.lookat[1] = 0.0; g_cam.lookat[2] = 0.12;
    g_cam.azimuth = 135; g_cam.elevation = -24; g_cam.distance = 0.78;

    glfwSetMouseButtonCallback(window, mouse_button);
    glfwSetCursorPosCallback(window, mouse_move);
    glfwSetScrollCallback(window, scroll);
    glfwSetKeyCallback(window, keyboard);

    auto last_tick = std::chrono::steady_clock::now();

    while (!glfwWindowShouldClose(window) && !g_sigint.load()) {
        auto now = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(now - last_tick).count();
        dt = std::clamp(dt, 0.005, 0.05);
        last_tick = now;

        // 1. 50 Hz 读真实 6 轴编码器状态
        g_app.bus.readAll(g_app.calib, g_app.telem);

        // 2. 用真实关节角驱动 MuJoCo 3D 数字孪生
        Vec6 q_real_v;
        for (int i = 0; i < 6; ++i) q_real_v[i] = g_app.telem.q_rad[i];
        g_app.arm.setJointState(g_d, q_real_v);
        mj_forward(g_m, g_d);

        // 3. 非阻塞更新单目视觉射线投影 3D 坐标
        if (!no_cam) {
            updateVisionRayProjection();
        }

        // 4. 若已使能力矩，按安全限速执行五次多项式 / RRT / 视觉抓取轨迹
        if (g_app.torque_on) {
            std::array<double, 6> desired = g_app.q_cmd;
            if (g_app.exec_state == RealExecState::MOVING_TRAJ) {
                g_app.traj_t += dt;
                Vec5 p, v, a;
                g_app.traj.sample(g_app.traj_t, p, v, a);
                for (int i = 0; i < 5; ++i) desired[i] = p[i];
                if (g_app.traj_t >= g_app.traj.totalDuration()) {
                    g_app.exec_state = RealExecState::IDLE;
                    g_app.status_msg = "Trajectory Completed! (Torque ON)";
                }
            } else if (g_app.exec_state == RealExecState::IBVS_AUTO_CALIB) {
                g_app.grip_goal = g_app.calib.grip_open_rad;
                if (g_app.cal_moving) {
                    g_app.traj_t += dt;
                    Vec5 p, v, a;
                    g_app.traj.sample(g_app.traj_t, p, v, a);
                    for (int i = 0; i < 5; ++i) desired[i] = p[i];
                    if (g_app.traj_t >= g_app.traj.totalDuration()) {
                        if (g_app.cal_step == 3) {
                            g_app.exec_state = RealExecState::IDLE;
                        } else {
                            g_app.cal_moving = false;
                            g_app.cal_settle_t = 0.0;
                            g_app.cal_sum_u = g_app.cal_sum_v = 0.0;
                            g_app.cal_cnt = 0;
                        }
                    }
                } else {
                    g_app.cal_settle_t += dt;
                    if (g_app.cal_settle_t >= 0.35) {
                        std::lock_guard<std::mutex> lk(g_app.cam_mtx);
                        if (g_app.cam_det_valid) {
                            g_app.cal_sum_u += g_app.cam_det_uv.x;
                            g_app.cal_sum_v += g_app.cam_det_uv.y;
                            g_app.cal_cnt++;
                        }
                    }
                    if (g_app.cal_settle_t >= 0.65) {
                        if (g_app.cal_cnt < 3) {
                            g_app.exec_state = RealExecState::IDLE;
                            g_app.status_msg = "Auto-IBVS failed: Wrist cam lost green cube! Check view & retry [A]";
                            std::cout << "[Auto-IBVS] Aborted at step " << g_app.cal_step << ": wrist cam could not see cube.\n";
                        } else {
                            g_app.cal_uv[g_app.cal_step] = cv::Point2f(
                                static_cast<float>(g_app.cal_sum_u / g_app.cal_cnt),
                                static_cast<float>(g_app.cal_sum_v / g_app.cal_cnt));
                            std::cout << "[Auto-IBVS] P" << g_app.cal_step << " pixel=("
                                      << g_app.cal_uv[g_app.cal_step].x << ", "
                                      << g_app.cal_uv[g_app.cal_step].y << ") [" << g_app.cal_cnt << " samples]\n";

                            if (g_app.cal_step == 0) {
                                g_app.cal_step = 1;
                                g_app.cal_moving = true;
                                g_app.traj.reset({g_app.cal_q[0], g_app.cal_q[1]}, 0.50, 0.45);
                                g_app.traj_t = 0.0;
                                g_app.status_msg = "Auto-IBVS Calib 2/3: Probing +18mm radial Jacobian...";
                            } else if (g_app.cal_step == 1) {
                                g_app.cal_step = 2;
                                g_app.cal_moving = true;
                                g_app.traj.reset({g_app.cal_q[1], g_app.cal_q[2]}, 0.50, 0.45);
                                g_app.traj_t = 0.0;
                                g_app.status_msg = "Auto-IBVS Calib 3/3: Probing +18mm lateral Jacobian...";
                            } else {
                                // 解 2x2 实测图像雅可比及其精确逆矩阵 K_ibvs = J^-1
                                double du_dr = (g_app.cal_uv[1].x - g_app.cal_uv[0].x) / g_app.cal_step_m;
                                double dv_dr = (g_app.cal_uv[1].y - g_app.cal_uv[0].y) / g_app.cal_step_m;
                                double du_dt = (g_app.cal_uv[2].x - g_app.cal_uv[0].x) / g_app.cal_step_m;
                                double dv_dt = (g_app.cal_uv[2].y - g_app.cal_uv[0].y) / g_app.cal_step_m;
                                double det = du_dr * dv_dt - du_dt * dv_dr;
                                if (std::fabs(det) < 2000.0) {
                                    g_app.exec_state = RealExecState::IDLE;
                                    g_app.status_msg = "Auto-IBVS Jacobian singular! Ensure cube stayed inside wrist view";
                                    std::cout << "[Auto-IBVS] Singular Jacobian det=" << det << "\n";
                                } else {
                                    g_app.calib.ibvs_u = g_app.cal_uv[0].x;
                                    g_app.calib.ibvs_v = g_app.cal_uv[0].y;
                                    g_app.calib.K_ibvs = {
                                        dv_dt / det, -du_dt / det,
                                        -dv_dr / det, du_dr / det
                                    };
                                    g_app.calib.has_ibvs_jac = true;
                                    g_app.calib.save("config/real_calib.txt");
                                    std::cout << "[Auto-IBVS] SUCCESS & SAVED! (u*,v*)=(" << g_app.calib.ibvs_u
                                              << "," << g_app.calib.ibvs_v << ") | dR=("
                                              << (g_app.cal_uv[1].x - g_app.cal_uv[0].x) << ","
                                              << (g_app.cal_uv[1].y - g_app.cal_uv[0].y) << ")px dT=("
                                              << (g_app.cal_uv[2].x - g_app.cal_uv[0].x) << ","
                                              << (g_app.cal_uv[2].y - g_app.cal_uv[0].y) << ")px\n";
                                    g_app.status_msg = "Auto-IBVS Calibrated & SAVED! Now press [V] to test <2mm grasp!";
                                    g_app.cal_step = 3;
                                    g_app.cal_moving = true;
                                    g_app.traj.reset({g_app.cal_q[2], g_app.cal_q[0]}, 0.50, 0.45);
                                    g_app.traj_t = 0.0;
                                }
                            }
                        }
                    }
                }
            } else if (g_app.exec_state == RealExecState::VISION_APPROACH) {
                g_app.traj_t += dt;
                Vec5 p, v, a;
                g_app.traj.sample(g_app.traj_t, p, v, a);
                for (int i = 0; i < 5; ++i) desired[i] = p[i];
                if (g_app.traj_t >= g_app.traj.totalDuration()) {
                    // 到达正上方，无缝切入 Eye-in-Hand 离散 Look-and-Move IBVS 闭环精对准！
                    g_app.exec_state = RealExecState::VISION_IBVS_ALIGN;
                    g_app.ibvs_ee_target = g_app.planner.forwardEE(currentQ5(), g_app.calib.grip_open_rad);
                    g_app.ibvs_timer = 0.0;
                    g_app.ibvs_ok_timer = 0.0;
                    g_app.ibvs_iter = 0;
                    g_app.ibvs_moving = false;
                    g_app.ibvs_settle_t = 0.0;
                    g_app.ibvs_sum_u = g_app.ibvs_sum_v = 0.0;
                    g_app.ibvs_cnt = 0;
                    g_app.status_msg = "DualCam Stage 2/2: Wrist IBVS Closed-Loop Centering...";
                    std::cout << "[IBVS] Starting Look-and-Move closed-loop centering (has_jac="
                              << g_app.calib.has_ibvs_jac << ")...\n";
                }
            } else if (g_app.exec_state == RealExecState::VISION_IBVS_ALIGN) {
                g_app.ibvs_timer += dt;
                g_app.grip_goal = g_app.calib.grip_open_rad;
                if (!g_app.calib.has_ibvs_jac) {
                    // 未标定 2x2 雅可比时安全回退直接下抓
                    startPostIbvsGraspSequence();
                } else if (g_app.ibvs_moving) {
                    g_app.traj_t += dt;
                    Vec5 p, v, a;
                    g_app.traj.sample(g_app.traj_t, p, v, a);
                    for (int i = 0; i < 5; ++i) desired[i] = p[i];
                    if (g_app.traj_t >= g_app.traj.totalDuration()) {
                        g_app.ibvs_moving = false;
                        g_app.ibvs_settle_t = 0.0;
                        g_app.ibvs_sum_u = g_app.ibvs_sum_v = 0.0;
                        g_app.ibvs_cnt = 0;
                    }
                } else {
                    g_app.ibvs_settle_t += dt;
                    if (g_app.ibvs_settle_t >= 0.25) {
                        std::lock_guard<std::mutex> lk(g_app.cam_mtx);
                        if (g_app.cam_det_valid) {
                            g_app.ibvs_sum_u += g_app.cam_det_uv.x;
                            g_app.ibvs_sum_v += g_app.cam_det_uv.y;
                            g_app.ibvs_cnt++;
                        }
                    }
                    if (g_app.ibvs_settle_t >= 0.45) {
                        if (g_app.ibvs_cnt < 2) {
                            std::cout << "[IBVS] Cube out of wrist view -> descending at current best pose.\n";
                            startPostIbvsGraspSequence();
                        } else {
                            double u = g_app.ibvs_sum_u / g_app.ibvs_cnt;
                            double v = g_app.ibvs_sum_v / g_app.ibvs_cnt;
                            double eu = u - g_app.calib.ibvs_u;
                            double ev = v - g_app.calib.ibvs_v;
                            g_app.ibvs_err_px = std::hypot(eu, ev);

                            if (g_app.ibvs_err_px < 9.0 || g_app.ibvs_iter >= 5) {
                                std::cout << "[IBVS] LOCKED! iter=" << g_app.ibvs_iter
                                          << " err=" << std::fixed << std::setprecision(1) << g_app.ibvs_err_px
                                          << " px (<2mm) -> Descending vertically!\n";
                                startPostIbvsGraspSequence();
                            } else {
                                // 使用实测逆雅可比 K_ibvs = J^-1 计算无振荡阻尼步长 (gain=0.75)
                                const auto& K = g_app.calib.K_ibvs;
                                double dr = -0.75 * (K[0] * eu + K[1] * ev);
                                double dt_lat = -0.75 * (K[2] * eu + K[3] * ev);
                                double step_norm = std::hypot(dr, dt_lat);
                                if (step_norm > 0.035) {
                                    dr *= (0.035 / step_norm);
                                    dt_lat *= (0.035 / step_norm);
                                }
                                Vec5 q_now = currentQ5();
                                Vec3 ee_now = g_app.planner.forwardEE(q_now, g_app.calib.grip_open_rad);
                                double r_norm = std::max(0.05, std::hypot(ee_now.x(), ee_now.y()));
                                double rx = ee_now.x() / r_norm, ry = ee_now.y() / r_norm;
                                double tx_u = -ry, ty_u = rx;

                                Vec3 next_ee(
                                    std::clamp(ee_now.x() + dr * rx + dt_lat * tx_u, 0.13, 0.33),
                                    std::clamp(ee_now.y() + dr * ry + dt_lat * ty_u, -0.22, 0.22),
                                    0.075);
                                Vec5 q_next;
                                g_app.ibvs_iter++;
                                std::cout << "[IBVS iter " << g_app.ibvs_iter << "/5] err="
                                          << std::fixed << std::setprecision(1) << g_app.ibvs_err_px
                                          << " px -> step dr=" << (dr * 1000.0) << "mm, dt=" << (dt_lat * 1000.0) << "mm\n";
                                if (g_app.planner.solveCollisionFreeIK(next_ee, q_now, g_app.calib.grip_open_rad, false, q_next)) {
                                    g_app.traj.reset({q_now, q_next}, 0.48, 0.40);
                                    g_app.traj_t = 0.0;
                                    g_app.ibvs_moving = true;
                                    std::ostringstream st;
                                    st << "Wrist IBVS " << g_app.ibvs_iter << "/5: err=" << static_cast<int>(g_app.ibvs_err_px) << " px";
                                    g_app.status_msg = st.str();
                                } else {
                                    std::cout << "[IBVS] Step IK limit -> descending at current pose.\n";
                                    startPostIbvsGraspSequence();
                                }
                            }
                        }
                    }
                }
            } else if (g_app.exec_state == RealExecState::VISION_PICK_PLACE && g_app.step_idx < g_app.step_queue.size()) {
                auto& st = g_app.step_queue[g_app.step_idx];
                g_app.grip_goal = st.grip_target;
                g_app.traj_t += dt;
                Vec5 p, v, a;
                g_app.traj.sample(g_app.traj_t, p, v, a);
                for (int i = 0; i < 5; ++i) desired[i] = p[i];
                if (g_app.traj_t >= g_app.traj.totalDuration()) {
                    g_app.hold_timer += dt;
                    if (g_app.hold_timer >= st.hold_sec) {
                        g_app.step_idx++;
                        g_app.hold_timer = 0.0;
                        if (g_app.step_idx < g_app.step_queue.size()) {
                            auto& nxt = g_app.step_queue[g_app.step_idx];
                            g_app.traj.reset(nxt.waypoints, 0.55, 0.45);
                            g_app.traj_t = 0.0;
                            g_app.status_msg = nxt.label;
                        } else {
                            g_app.exec_state = RealExecState::IDLE;
                            g_app.status_msg = "Real Vision Pick-and-Place COMPLETED!";
                        }
                    }
                }
            }
            desired[5] = g_app.grip_goal;

            // 安全软限位 + 限速滤波（机械臂最大 0.85 rad/s，夹爪最大 1.35 rad/s，防止突变冲击且确保开合干脆）
            // 夹爪 zero_raw[5]=1817 对齐后，0 rad 即实体贴合闭合（MuJoCo 零穿模）
            for (int i = 0; i < 6; ++i) {
                double max_step = ((i < 5) ? 0.85 : 1.35) * dt;
                double qmin = (i < 5) ? (g_app.arm.qMin()[i] + 0.04) : -0.10;
                double qmax = (i < 5) ? (g_app.arm.qMax()[i] - 0.04) : 1.55;
                double clamped = std::clamp(desired[i], qmin, qmax);
                double diff = std::clamp(clamped - g_app.q_cmd[i], -max_step, max_step);
                g_app.q_cmd[i] += diff;
            }
            g_app.bus.syncWriteGoals(g_app.q_cmd, g_app.calib);
        }

        // 5. 渲染 MuJoCo 3D 数字孪生与实时状态 HUD
        mjrRect viewport = {0, 0, 0, 0};
        glfwGetFramebufferSize(window, &viewport.width, &viewport.height);
        mjv_updateScene(g_m, g_d, &g_opt, nullptr, &g_cam, mjCAT_ALL, &g_scn);
        drawVisPath();
        mjr_render(viewport, &g_scn, &g_con);
        // 右下角使用 OpenGL 2D 纹理绘制腕部相机画中画（绿色边框，100% 置顶可见）
        drawCameraPiP(viewport.width, viewport.height);

        Vec3 ee = g_app.planner.forwardEE(q_real_v.head<5>(), q_real_v[5]);
        std::ostringstream hud;
        hud << std::fixed << std::setprecision(2)
            << "SO-101 REAL HARDWARE DIGITAL TWIN | Mode: " << (g_app.torque_on ? "TORQUE ON (ACTIVE)" : "SHADOW MODE (Torque OFF)") << "\n"
            << "Status: " << g_app.status_msg << "\n"
            << "Real q(deg):";
        for (int i = 0; i < 6; ++i) {
            hud << " J" << (i + 1) << "=" << std::setprecision(1) << (g_app.telem.q_rad[i] * 180.0 / kPi)
                << "(s=" << (g_app.calib.sign[i] > 0 ? "+" : "-") << ")";
        }
        const char* cnames[3] = {"GREEN", "RED", "BLUE"};
        hud << "\nEE FK: (" << std::setprecision(3) << ee.x() << ", " << ee.y() << ", " << ee.z() << ") m"
            << " | V=" << std::setprecision(1) << g_app.telem.voltage[0] << "V"
            << " | Target(" << cnames[g_app.target_color.load()] << (g_app.vis_latched ? ",LOCKED" : "") << "): "
            << (g_app.vis_has_target
                    ? ("(" + std::to_string(g_app.vis_target_world.x()).substr(0, 5) + "," +
                       std::to_string(g_app.vis_target_world.y()).substr(0, 5) + ")")
                    : "none")
            << " | IBVS=" << (g_app.calib.has_ibvs_jac ? "READY" : "Press[A]")
            << " | Drop=(" << std::setprecision(2) << g_app.calib.drop_x << "," << g_app.calib.drop_y << ")"
            << " | z0=" << std::setprecision(3) << g_app.calib.table_z << "m\n"
            << (g_app.torque_on
                    ? "[A]=AutoIBVS-Calib [V]=Grasp->Drop [H]=Home [D]=SetDrop [Arrows]=Trim [U/J]=Z [Space]=E-STOP"
                    : "[N]=GlobalCalib(1..4) [D]=SetDropZone [S]=Save [T]=EnableTorque (then [A] AutoIBVS)");
        mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, viewport, hud.str().c_str(), nullptr, &g_con);

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    // 退出前强制卸力保护！
    g_app.cam_running.store(false);
    if (wrist_thread.joinable()) wrist_thread.join();
    if (global_thread.joinable()) global_thread.join();
    g_app.bus.setTorqueEnable(false);
    g_app.bus.closePort();
    mjv_freeScene(&g_scn);
    mjr_freeContext(&g_con);
    mj_deleteData(g_d);
    mj_deleteModel(g_m);
    glfwTerminate();
    return 0;
}

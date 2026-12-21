#include <iostream>
#include <iomanip>
#include <cmath>
#include <cstring>
#include <string>
#include <array>
#include <vector>
#include <algorithm>
#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>

mjModel* m = nullptr;
mjData* d = nullptr;
mjvCamera cam;
mjvOption opt;
mjvScene scn;
mjrContext con;

bool button_left = false;
bool button_middle = false;
bool button_right = false;
double lastx = 0, lasty = 0;

void mouse_button(GLFWwindow* window, int button, int act, int mods) {
    button_left = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS);
    button_middle = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS);
    button_right = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS);
    glfwGetCursorPos(window, &lastx, &lasty);
}

void mouse_move(GLFWwindow* window, double xpos, double ypos) {
    if (!button_left && !button_middle && !button_right) return;
    double dx = xpos - lastx, dy = ypos - lasty;
    lastx = xpos; lasty = ypos;

    int width, height;
    glfwGetWindowSize(window, &width, &height);
    if (height <= 0) return;
    bool mod_shift = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                      glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS);

    mjtMouse action;
    if (button_right)
        action = mod_shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V;
    else if (button_left)
        action = mod_shift ? mjMOUSE_ROTATE_H : mjMOUSE_ROTATE_V;
    else
        action = mjMOUSE_ZOOM;

    // MuJoCo 4.2.0 签名：5 个参数
    mjv_moveCamera(m, action, dx / height, dy / height, &cam);
}

void scroll(GLFWwindow* window, double xoffset, double yoffset) {
    mjv_moveCamera(m, mjMOUSE_ZOOM, 0, -0.05 * yoffset, &cam);
}

// 5x5 线性方程组求解（带列主元高斯消元，用于 5-DoF 阻尼最小二乘 IK）
bool solve5x5(double A[5][5], const double b[5], double x[5]) {
    double M[5][6];
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) M[i][j] = A[i][j];
        M[i][5] = b[i];
    }
    for (int col = 0; col < 5; ++col) {
        int pivot = col;
        double maxv = std::fabs(M[col][col]);
        for (int r = col + 1; r < 5; ++r) {
            if (std::fabs(M[r][col]) > maxv) {
                maxv = std::fabs(M[r][col]);
                pivot = r;
            }
        }
        if (maxv < 1e-12) return false;
        if (pivot != col) {
            for (int k = col; k < 6; ++k) std::swap(M[col][k], M[pivot][k]);
        }
        for (int r = col + 1; r < 5; ++r) {
            double f = M[r][col] / M[col][col];
            for (int k = col; k < 6; ++k) M[r][k] -= f * M[col][k];
        }
    }
    for (int i = 4; i >= 0; --i) {
        double sum = M[i][5];
        for (int k = i + 1; k < 5; ++k) sum -= M[i][k] * x[k];
        x[i] = sum / M[i][i];
    }
    return true;
}

struct ArmIndices {
    int jnt[6];
    int qpos[6];
    int dof[6];
    int act[6];
};

bool resolveArmIndices(const mjModel* model, ArmIndices& idx) {
    const char* names[6] = {
        "shoulder_pan", "shoulder_lift", "elbow_flex",
        "wrist_flex", "wrist_roll", "gripper"
    };
    for (int i = 0; i < 6; ++i) {
        idx.jnt[i] = mj_name2id(model, mjOBJ_JOINT, names[i]);
        idx.act[i] = mj_name2id(model, mjOBJ_ACTUATOR, names[i]);
        if (idx.jnt[i] < 0 || idx.act[i] < 0) {
            std::cerr << "Missing joint or actuator: " << names[i] << std::endl;
            return false;
        }
        idx.qpos[i] = model->jnt_qposadr[idx.jnt[i]];
        idx.dof[i] = model->jnt_dofadr[idx.jnt[i]];
    }
    return true;
}

struct IKErrors {
    double pos_err;
    double rot_err;
};

// 基于夹持中心 site 的带姿态约束 DLS 逆运动学（位置 + 夹爪垂直向下 + 腕部滚转正则化）
IKErrors solveSiteIKStep(
    int ee_site_id,
    const ArmIndices& idx,
    const double target_pos[3],
    double desired_roll,
    double q_cmd[6],
    double gain = 0.25,
    double max_step = 0.008
) {
    const double* ee_pos = d->site_xpos + 3 * ee_site_id;
    const double* R = d->site_xmat + 9 * ee_site_id; // row-major 3x3

    double e_pos[3] = {
        target_pos[0] - ee_pos[0],
        target_pos[1] - ee_pos[1],
        target_pos[2] - ee_pos[2]
    };

    // grasp_center 局部 -Z 为夹爪指向方向（取旋转矩阵第 3 列取反）
    double z_cur[3] = {-R[2], -R[5], -R[8]};
    const double z_des[3] = {0.0, 0.0, -1.0}; // 期望夹爪垂直向下

    // 旋转轴角误差：e_rot = z_cur x z_des，使 dtheta = jacr * dq 将 z_cur 转向 z_des
    double e_rot[3] = {
        z_cur[1] * z_des[2] - z_cur[2] * z_des[1],
        z_cur[2] * z_des[0] - z_cur[0] * z_des[2],
        z_cur[0] * z_des[1] - z_cur[1] * z_des[0]
    };

    IKErrors errs;
    errs.pos_err = std::sqrt(e_pos[0]*e_pos[0] + e_pos[1]*e_pos[1] + e_pos[2]*e_pos[2]);
    errs.rot_err = std::sqrt(e_rot[0]*e_rot[0] + e_rot[1]*e_rot[1] + e_rot[2]*e_rot[2]);

    std::vector<double> jacp(3 * m->nv, 0.0);
    std::vector<double> jacr(3 * m->nv, 0.0);
    mj_jacSite(m, d, jacp.data(), jacr.data(), ee_site_id);

    const double w_rot = 0.12;
    double J[6][5];
    for (int c = 0; c < 5; ++c) {
        int dof_c = idx.dof[c];
        for (int r = 0; r < 3; ++r) {
            J[r][c] = jacp[r * m->nv + dof_c];
            J[3 + r][c] = w_rot * jacr[r * m->nv + dof_c];
        }
    }

    double err[6] = {
        e_pos[0], e_pos[1], e_pos[2],
        w_rot * e_rot[0], w_rot * e_rot[1], w_rot * e_rot[2]
    };

    // 构造 5x5 正规方程 (J^T J + lambda^2 I) dq = J^T err
    const double lambda = 0.04;
    double H[5][5] = {{0}};
    double g[5] = {0};
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) {
            double s = 0.0;
            for (int r = 0; r < 6; ++r) s += J[r][i] * J[r][j];
            H[i][j] = s;
        }
        H[i][i] += lambda * lambda;

        double sg = 0.0;
        for (int r = 0; r < 6; ++r) sg += J[r][i] * err[r];
        g[i] = sg;
    }

    // 温和约束 wrist_roll（第 5 轴）保持在目标滚转角，避免相机和夹爪乱转
    const double w_roll = 0.004;
    H[4][4] += w_roll;
    g[4] += w_roll * (desired_roll - d->qpos[idx.qpos[4]]);

    double dq[5] = {0};
    if (!solve5x5(H, g, dq)) return errs;

    for (int c = 0; c < 5; ++c) {
        double q_actual = d->qpos[idx.qpos[c]];
        // 使用基于真实关节角的一阶平滑目标，避免高速积分引起的相位滞后振荡与饱和
        double dq_clamped = dq[c];
        if (dq_clamped > 0.08) dq_clamped = 0.08;
        if (dq_clamped < -0.08) dq_clamped = -0.08;

        double q_desired = q_actual + dq_clamped;
        double delta = gain * (q_desired - q_cmd[c]);
        if (delta > max_step) delta = max_step;
        if (delta < -max_step) delta = -max_step;

        double q_next = q_cmd[c] + delta;
        double lo = m->jnt_range[2 * idx.jnt[c]];
        double hi = m->jnt_range[2 * idx.jnt[c] + 1];
        if (q_next < lo) q_next = lo;
        if (q_next > hi) q_next = hi;
        q_cmd[c] = q_next;
    }
    return errs;
}

struct PickPlaceController {
    int state = 0;
    double state_timer = 0.0;
    bool grasp_latched = false;
    double grasp_pos[3] = {0.22, 0.0, 0.015};
    double goal_pos[3] = {0.15, -0.15, 0.015};

    static const char* stateName(int s) {
        switch (s) {
            case 0: return "PRE_GRASP";
            case 1: return "DESCEND";
            case 2: return "CLOSE_GRIPPER";
            case 3: return "LIFT";
            case 4: return "MOVE_TO_GOAL";
            case 5: return "LOWER_TO_GOAL";
            case 6: return "OPEN_GRIPPER";
            case 7: return "RETREAT";
            default: return "DONE";
        }
    }

    void step(int ee_site_id, int cube_id, int target_site_id, const ArmIndices& idx, double q_cmd[6], bool verbose = false) {
        state_timer += m->opt.timestep;

        if (target_site_id >= 0) {
            goal_pos[0] = d->site_xpos[3 * target_site_id + 0];
            goal_pos[1] = d->site_xpos[3 * target_site_id + 1];
            goal_pos[2] = 0.015;
        }

        // 仅在预抓取初期（方块落稳后、尚未接触方块前）锁存方块世界坐标
        if (state == 0 && cube_id >= 0 && (!grasp_latched || state_timer < 0.35)) {
            grasp_pos[0] = d->xpos[3 * cube_id + 0];
            grasp_pos[1] = d->xpos[3 * cube_id + 1];
            grasp_pos[2] = d->xpos[3 * cube_id + 2];
            grasp_latched = true;
        }

        const double hover_z = 0.095;       // 保证 wrist_flex 远离限位且姿态严格垂直
        const double grasp_z = grasp_pos[2] + 0.001; // 对齐 3cm 方块中心（约 0.016m），指尖离地约 2-3mm
        const double place_z = 0.022;
        const double grip_open = 0.85;
        const double grip_closed = 0.05;    // 3cm 方块卡在约 0.22 rad，0.05 提供温和稳定的夹紧力

        double target[3] = {grasp_pos[0], grasp_pos[1], hover_z};
        double grip_target = grip_open;
        double max_step = 0.006;

        switch (state) {
            case 0: // 移动到方块正上方
                target[0] = grasp_pos[0];
                target[1] = grasp_pos[1];
                target[2] = hover_z;
                grip_target = grip_open;
                break;
            case 1: { // 垂直缓慢下降到方块抓取高度
                double alpha = std::min(1.0, state_timer / 1.2);
                target[0] = grasp_pos[0];
                target[1] = grasp_pos[1];
                target[2] = hover_z + alpha * (grasp_z - hover_z);
                grip_target = grip_open;
                max_step = 0.004;
                break;
            }
            case 2: { // 保持位置并平滑闭爪
                double alpha = std::min(1.0, state_timer / 0.6);
                target[0] = grasp_pos[0];
                target[1] = grasp_pos[1];
                target[2] = grasp_z;
                grip_target = grip_open + alpha * (grip_closed - grip_open);
                max_step = 0.003;
                break;
            }
            case 3: { // 垂直平稳抬起至固定安全高度（不再追踪实时 cube_pos）
                double alpha = std::min(1.0, state_timer / 1.0);
                target[0] = grasp_pos[0];
                target[1] = grasp_pos[1];
                target[2] = grasp_z + alpha * (hover_z - grasp_z);
                grip_target = grip_closed;
                max_step = 0.005;
                break;
            }
            case 4: { // 平移至绿色目标区正上方
                double alpha = std::min(1.0, state_timer / 1.5);
                target[0] = grasp_pos[0] + alpha * (goal_pos[0] - grasp_pos[0]);
                target[1] = grasp_pos[1] + alpha * (goal_pos[1] - grasp_pos[1]);
                target[2] = hover_z;
                grip_target = grip_closed;
                max_step = 0.005;
                break;
            }
            case 5: { // 垂直下降至放置高度
                double alpha = std::min(1.0, state_timer / 1.0);
                target[0] = goal_pos[0];
                target[1] = goal_pos[1];
                target[2] = hover_z + alpha * (place_z - hover_z);
                grip_target = grip_closed;
                max_step = 0.004;
                break;
            }
            case 6: { // 平滑张爪释放方块
                double alpha = std::min(1.0, state_timer / 0.4);
                target[0] = goal_pos[0];
                target[1] = goal_pos[1];
                target[2] = place_z;
                grip_target = grip_closed + alpha * (grip_open - grip_closed);
                max_step = 0.003;
                break;
            }
            case 7: // 抬起撤离
            default: {
                double alpha = std::min(1.0, state_timer / 0.8);
                target[0] = goal_pos[0];
                target[1] = goal_pos[1];
                target[2] = place_z + alpha * (hover_z - place_z);
                grip_target = grip_open;
                max_step = 0.005;
                break;
            }
        }

        q_cmd[5] = grip_target;
        IKErrors errs = solveSiteIKStep(ee_site_id, idx, target, 0.0, q_cmd, 0.15, max_step);

        for (int j = 0; j < 6; ++j) {
            d->ctrl[idx.act[j]] = q_cmd[j];
        }

        // 状态转移（基于收敛误差 + 最短驻留时间 + 超时保护）
        int prev_state = state;
        if (state == 0 && ((state_timer > 1.0 && errs.pos_err < 0.008 && errs.rot_err < 0.08) || state_timer > 2.5)) {
            state = 1;
        } else if (state == 1 && ((state_timer > 1.4 && errs.pos_err < 0.006) || state_timer > 2.2)) {
            state = 2;
        } else if (state == 2 && state_timer > 1.0) {
            state = 3;
        } else if (state == 3 && ((state_timer > 1.2 && errs.pos_err < 0.010) || state_timer > 2.2)) {
            state = 4;
        } else if (state == 4 && ((state_timer > 1.7 && errs.pos_err < 0.010) || state_timer > 3.0)) {
            state = 5;
        } else if (state == 5 && ((state_timer > 1.2 && errs.pos_err < 0.008) || state_timer > 2.2)) {
            state = 6;
        } else if (state == 6 && state_timer > 0.8) {
            state = 7;
        }

        if (state != prev_state) {
            if (verbose) {
                const double* cp = (cube_id >= 0) ? (d->xpos + 3 * cube_id) : grasp_pos;
                const double* ep = d->site_xpos + 3 * ee_site_id;
                std::cout << std::fixed << std::setprecision(4)
                          << "[t=" << d->time << "s] " << stateName(prev_state)
                          << " -> " << stateName(state)
                          << " | ee=(" << ep[0] << "," << ep[1] << "," << ep[2] << ")"
                          << " | cube=(" << cp[0] << "," << cp[1] << "," << cp[2] << ")"
                          << " | err=" << errs.pos_err * 1000.0 << "mm"
                          << " | grip_q=" << d->qpos[idx.qpos[5]] << std::endl;
            }
            state_timer = 0.0;
        }
    }
};

int main(int argc, char** argv) {
    bool headless = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--headless") == 0) headless = true;
    }

    char error[1000] = "Could not load XML model";
    m = mj_loadXML("model/scene.xml", nullptr, error, 1000);
    if (!m) {
        m = mj_loadXML("../model/scene.xml", nullptr, error, 1000);
    }
    if (!m) {
        std::cerr << "Load model error: " << error << std::endl;
        return 1;
    }
    d = mj_makeData(m);

    ArmIndices idx;
    if (!resolveArmIndices(m, idx)) {
        mj_deleteData(d);
        mj_deleteModel(m);
        return 1;
    }

    int ee_site_id = mj_name2id(m, mjOBJ_SITE, "grasp_center");
    if (ee_site_id < 0) ee_site_id = mj_name2id(m, mjOBJ_SITE, "gripperframe");
    if (ee_site_id < 0) {
        std::cerr << "Could not find grasp_center or gripperframe site!" << std::endl;
        return 1;
    }

    int cube_id = mj_name2id(m, mjOBJ_BODY, "red_cube");
    int target_site_id = mj_name2id(m, mjOBJ_SITE, "target_zone");
    int cam_id = mj_name2id(m, mjOBJ_CAMERA, "wrist_cam");

    std::cout << "EE site ID: " << ee_site_id
              << " (" << mj_id2name(m, mjOBJ_SITE, ee_site_id) << ")\n";
    std::cout << "Cube ID: " << cube_id
              << ", Target site ID: " << target_site_id
              << ", Wrist cam ID: " << cam_id << std::endl;

    // 接近垂直向下的安全起始姿态
    double q_cmd[6] = {0.0, -0.25, 0.25, 1.45, 0.0, 0.85};
    for (int j = 0; j < 6; ++j) {
        d->qpos[idx.qpos[j]] = q_cmd[j];
        d->ctrl[idx.act[j]] = q_cmd[j];
    }
    mj_forward(m, d);

    PickPlaceController ctrl;

    if (headless) {
        // 无头物理验证模式：运行完整抓放周期并检查 wrist_cam 视角及放置精度
        double max_cube_z = 0.0;
        bool cam_checked = false;
        while (d->time < 13.0) {
            ctrl.step(ee_site_id, cube_id, target_site_id, idx, q_cmd, true);
            mj_step(m, d);
            if (cube_id >= 0) {
                double cz = d->xpos[3 * cube_id + 2];
                if (cz > max_cube_z) max_cube_z = cz;
            }
            // 在预抓取到位时检查腕部相机视野是否对准方块
            if (!cam_checked && ctrl.state == 1 && cam_id >= 0 && cube_id >= 0) {
                cam_checked = true;
                const double* cpos = d->cam_xpos + 3 * cam_id;
                const double* cmat = d->cam_xmat + 9 * cam_id; // row-major: cols are cam +X, +Y, +Z
                const double* bpos = d->xpos + 3 * cube_id;
                double rel[3] = {bpos[0] - cpos[0], bpos[1] - cpos[1], bpos[2] - cpos[2]};
                // 转换到相机局部坐标 (cmat^T * rel)
                double cx = cmat[0]*rel[0] + cmat[3]*rel[1] + cmat[6]*rel[2];
                double cy = cmat[1]*rel[0] + cmat[4]*rel[1] + cmat[7]*rel[2];
                double cz = cmat[2]*rel[0] + cmat[5]*rel[1] + cmat[8]*rel[2];
                double depth = -cz; // MuJoCo 相机沿 -Z 观察
                double fovy_rad = m->cam_fovy[cam_id] * 3.14159265358979323846 / 180.0;
                double tan_half = std::tan(0.5 * fovy_rad);
                double nx = (depth > 1e-4) ? cx / (depth * tan_half * (4.0 / 3.0)) : 999.0;
                double ny = (depth > 1e-4) ? cy / (depth * tan_half) : 999.0;
                std::cout << std::fixed << std::setprecision(4)
                          << "[WristCam Check] depth=" << depth << "m, NDC=("
                          << nx << ", " << ny << "), visible="
                          << ((depth > 0.01 && std::fabs(nx) < 1.0 && std::fabs(ny) < 1.0) ? "YES" : "NO")
                          << std::endl;
            }
        }
        const double* cp = d->xpos + 3 * cube_id;
        const double* gp = d->site_xpos + 3 * target_site_id;
        double xy_err = std::hypot(cp[0] - gp[0], cp[1] - gp[1]);
        std::cout << std::fixed << std::setprecision(4)
                  << "[Summary] max_cube_z=" << max_cube_z << "m"
                  << " | final_cube=(" << cp[0] << "," << cp[1] << "," << cp[2] << ")"
                  << " | goal=(" << gp[0] << "," << gp[1] << ")"
                  << " | xy_err=" << xy_err * 1000.0 << "mm" << std::endl;
        mj_deleteData(d);
        mj_deleteModel(m);
        return 0;
    }

    if (!glfwInit()) return 1;
    GLFWwindow* window = glfwCreateWindow(1200, 900, "SO-101 IK + WristCam", nullptr, nullptr);
    if (!window) {
        glfwTerminate();
        return 1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    mjv_defaultCamera(&cam);
    mjv_defaultOption(&opt);
    mjv_defaultScene(&scn);
    mjr_defaultContext(&con);

    mjv_makeScene(m, &scn, 2000);
    mjr_makeContext(m, &con, mjFONTSCALE_150);

    // 主视角
    cam.azimuth = 135;
    cam.elevation = -25;
    cam.distance = 0.75;
    cam.lookat[0] = 0.16;
    cam.lookat[1] = -0.05;
    cam.lookat[2] = 0.08;

    // 腕部画中画相机
    mjvCamera wrist_cam;
    mjv_defaultCamera(&wrist_cam);
    if (cam_id >= 0) {
        wrist_cam.type = mjCAMERA_FIXED;
        wrist_cam.fixedcamid = cam_id;
    }

    glfwSetMouseButtonCallback(window, mouse_button);
    glfwSetCursorPosCallback(window, mouse_move);
    glfwSetScrollCallback(window, scroll);

    while (!glfwWindowShouldClose(window)) {
        mjtNum simstart = d->time;
        while (d->time - simstart < 1.0 / 60.0) {
            ctrl.step(ee_site_id, cube_id, target_site_id, idx, q_cmd, false);
            mj_step(m, d);
        }

        // 主窗口渲染
        mjrRect viewport = {0, 0, 0, 0};
        glfwGetFramebufferSize(window, &viewport.width, &viewport.height);
        mjv_updateScene(m, d, &opt, nullptr, &cam, mjCAT_ALL, &scn);
        mjr_render(viewport, &scn, &con);

        // 左上角显示当前状态
        std::string status_text = std::string("State: ") + PickPlaceController::stateName(ctrl.state);
        mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, viewport, status_text.c_str(), nullptr, &con);

        // 右下角腕部相机画中画（自适应窗口尺寸，避免负坐标越界）
        if (cam_id >= 0 && viewport.width >= 200 && viewport.height >= 160) {
            int pip_w = std::min(360, std::max(160, viewport.width / 3));
            int pip_h = pip_w * 3 / 4;
            if (pip_h > viewport.height - 20) {
                pip_h = viewport.height - 20;
                pip_w = pip_h * 4 / 3;
            }
            mjrRect pip_rect = {viewport.width - pip_w - 12, 12, pip_w, pip_h};
            mjv_updateScene(m, d, &opt, nullptr, &wrist_cam, mjCAT_ALL, &scn);
            mjr_render(pip_rect, &scn, &con);
            mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, pip_rect, "Wrist Cam", nullptr, &con);
        }

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    mjv_freeScene(&scn);
    mjr_freeContext(&con);
    mj_deleteData(d);
    mj_deleteModel(m);
    glfwTerminate();
    return 0;
}

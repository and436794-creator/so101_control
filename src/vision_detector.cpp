#include "vision_detector.hpp"
#include <algorithm>
#include <cmath>

namespace so101 {

bool EyeInHandVision::init(
    const mjModel* m,
    const mjrContext* con,
    const char* cam_name,
    int width,
    int height
) {
    cam_id_ = mj_name2id(m, mjOBJ_CAMERA, cam_name);
    if (cam_id_ < 0 || !con || con->offWidth <= 0 || con->offHeight <= 0) {
        ready_ = false;
        return false;
    }

    width_  = std::min(width,  con->offWidth);
    height_ = std::min(height, con->offHeight);

    mjv_defaultCamera(&cam_);
    cam_.type = mjCAMERA_FIXED;
    cam_.fixedcamid = cam_id_;

    rgb_buf_.assign(static_cast<size_t>(width_ * height_ * 3), 0);
    depth_buf_.assign(static_cast<size_t>(width_ * height_), 1.0f);
    depth_samples_.reserve(static_cast<size_t>(width_ * height_ / 4));

    ready_ = true;
    return true;
}

VisionDetection EyeInHandVision::detectRedCube(
    const mjModel* m,
    const mjData* d,
    mjvOption* opt,
    mjvScene* scn,
    mjrContext* con
) {
    VisionDetection det;
    if (!ready_) return det;

    // 1. 切换至离屏缓冲渲染腕部相机并回读 RGB + Depth
    mjrRect rect = {0, 0, width_, height_};
    mjr_setBuffer(mjFB_OFFSCREEN, con);
    mjv_updateScene(m, const_cast<mjData*>(d), opt, nullptr, &cam_, mjCAT_ALL, scn);
    mjr_render(rect, scn, con);
    mjr_readPixels(rgb_buf_.data(), depth_buf_.data(), rect, con);
    mjr_setBuffer(mjFB_WINDOW, con);

    // 2. 红色通道占优分割（对光照变化比固定 RGB 阈值更鲁棒）
    const double extent = m->stat.extent;
    const double znear = m->vis.map.znear * extent;
    const double zfar  = m->vis.map.zfar  * extent;

    double sum_u = 0.0;
    double sum_v = 0.0;
    depth_samples_.clear();

    for (int row = 0; row < height_; ++row) {
        for (int col = 0; col < width_; ++col) {
            size_t pix = static_cast<size_t>(row * width_ + col);
            int r = rgb_buf_[3 * pix + 0];
            int g = rgb_buf_[3 * pix + 1];
            int b = rgb_buf_[3 * pix + 2];

            // 筛选高饱和度红色方块像素
            if (r > 120 && (r - g) > 55 && (r - b) > 55) {
                float z_ndc = depth_buf_[pix];
                if (z_ndc > 0.0f && z_ndc < 0.9999f) {
                    // OpenGL 非线性深度缓冲 -> 相机系真实物理深度 (m)
                    double denom = 1.0 - static_cast<double>(z_ndc) * (1.0 - znear / zfar);
                    if (denom > 1e-6) {
                        double metric_d = znear / denom;
                        if (metric_d > 0.02 && metric_d < 0.80) {
                            sum_u += static_cast<double>(col) + 0.5;
                            sum_v += static_cast<double>(row) + 0.5;
                            depth_samples_.push_back(metric_d);
                        }
                    }
                }
            }
        }
    }

    int count = static_cast<int>(depth_samples_.size());
    if (count < 12) return det; // 像素太少视为未检测到

    // 3. 取像素质心 + 中位深度（抗遮挡与边缘深度跳变）
    double u_c = sum_u / count;
    double v_c = sum_v / count;
    std::nth_element(depth_samples_.begin(),
                     depth_samples_.begin() + count / 2,
                     depth_samples_.end());
    double depth_surface = depth_samples_[static_cast<size_t>(count / 2)];
    // 表面深度沿视线补偿约半个方块厚度（0.013m）得到质心深度
    double depth_center = depth_surface + 0.013;

    // 4. 针孔相机内参反投影（MuJoCo 相机系: +X 右, +Y 上, -Z 前；mjr_readPixels 行序自底向上即 +Y）
    const double fovy_rad = m->cam_fovy[cam_id_] * 3.14159265358979323846 / 180.0;
    const double focal = 0.5 * static_cast<double>(height_) / std::tan(0.5 * fovy_rad);
    const double cx = 0.5 * static_cast<double>(width_);
    const double cy = 0.5 * static_cast<double>(height_);

    Vec3 p_cam(
        (u_c - cx) * depth_center / focal,
        (v_c - cy) * depth_center / focal,
        -depth_center
    );

    // 5. 手眼外参变换至世界坐标系: p_world = t_cam + R_cam * p_cam
    const double* cpos = d->cam_xpos + 3 * cam_id_;
    const double* cmat = d->cam_xmat + 9 * cam_id_; // row-major 3x3
    Vec3 t_cam(cpos[0], cpos[1], cpos[2]);
    Mat3 R_cam;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            R_cam(r, c) = cmat[3 * r + c];
        }
    }

    Vec3 p_world = t_cam + R_cam * p_cam;
    // 桌面平面高度合理范围约束（方块静置桌面时中心约 0.015m）
    p_world.z() = std::clamp(p_world.z(), 0.012, 0.025);

    det.detected = true;
    det.world_pos = p_world;
    det.depth_m = depth_center;
    det.pixel_count = count;
    det.u_norm = u_c / static_cast<double>(width_);
    det.v_norm = v_c / static_cast<double>(height_);
    return det;
}

} // namespace so101

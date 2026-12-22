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
    red_depths_.reserve(static_cast<size_t>(width_ * height_ / 4));
    green_z_samples_.reserve(static_cast<size_t>(width_ * height_ / 4));

    ready_ = true;
    return true;
}

SceneVisionResult EyeInHandVision::detectScene(
    const mjModel* m,
    const mjData* d,
    mjvOption* opt,
    mjvScene* scn,
    mjrContext* con
) {
    SceneVisionResult out;
    if (!ready_) return out;

    // 1. 单次离屏渲染腕部相机并回读 RGB + Depth
    mjrRect rect = {0, 0, width_, height_};
    mjr_setBuffer(mjFB_OFFSCREEN, con);
    mjv_updateScene(m, const_cast<mjData*>(d), opt, nullptr, &cam_, mjCAT_ALL, scn);
    mjr_render(rect, scn, con);
    mjr_readPixels(rgb_buf_.data(), depth_buf_.data(), rect, con);
    mjr_setBuffer(mjFB_WINDOW, con);

    // 2. 相机内参与手眼外参
    const double extent = m->stat.extent;
    const double znear = m->vis.map.znear * extent;
    const double zfar  = m->vis.map.zfar  * extent;
    const double fovy_rad = m->cam_fovy[cam_id_] * 3.14159265358979323846 / 180.0;
    const double focal = 0.5 * static_cast<double>(height_) / std::tan(0.5 * fovy_rad);
    const double cx = 0.5 * static_cast<double>(width_);
    const double cy = 0.5 * static_cast<double>(height_);

    const double* cpos = d->cam_xpos + 3 * cam_id_;
    const double* cmat = d->cam_xmat + 9 * cam_id_;
    Vec3 t_cam(cpos[0], cpos[1], cpos[2]);
    Mat3 R_cam;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            R_cam(r, c) = cmat[3 * r + c];
        }
    }

    // 红方块统计量
    double red_sum_u = 0.0, red_sum_v = 0.0;
    red_depths_.clear();

    // 绿放置台逐像素 3D 点云统计量（消除倾斜视角下的透视质心偏移）
    double green_sum_u = 0.0, green_sum_v = 0.0;
    double green_sum_x = 0.0, green_sum_y = 0.0, green_sum_d = 0.0;
    green_z_samples_.clear();

    for (int row = 0; row < height_; ++row) {
        for (int col = 0; col < width_; ++col) {
            size_t pix = static_cast<size_t>(row * width_ + col);
            int r = rgb_buf_[3 * pix + 0];
            int g = rgb_buf_[3 * pix + 1];
            int b = rgb_buf_[3 * pix + 2];

            bool is_red   = (r > 120 && (r - g) > 55 && (r - b) > 55);
            bool is_green = (g > 110 && (g - r) > 45 && (g - b) > 35);
            if (!is_red && !is_green) continue;

            float z_ndc = depth_buf_[pix];
            if (z_ndc <= 0.0f || z_ndc >= 0.9999f) continue;

            double denom = 1.0 - static_cast<double>(z_ndc) * (1.0 - znear / zfar);
            if (denom <= 1e-6) continue;
            double metric_d = znear / denom;
            if (metric_d < 0.02 || metric_d > 0.80) continue;

            double u = static_cast<double>(col) + 0.5;
            double v = static_cast<double>(row) + 0.5;

            if (is_red) {
                red_sum_u += u;
                red_sum_v += v;
                red_depths_.push_back(metric_d);
            } else if (is_green) {
                Vec3 p_cam((u - cx) * metric_d / focal,
                           (v - cy) * metric_d / focal,
                           -metric_d);
                Vec3 p_w = t_cam + R_cam * p_cam;
                // 仅保留位于工作台附近高度的绿色像素，过滤边缘飞点
                if (p_w.z() >= -0.005 && p_w.z() <= 0.060) {
                    green_sum_u += u;
                    green_sum_v += v;
                    green_sum_x += p_w.x();
                    green_sum_y += p_w.y();
                    green_sum_d += metric_d;
                    green_z_samples_.push_back(p_w.z());
                }
            }
        }
    }

    // 3. 结算红色方块 3D 位置
    int r_cnt = static_cast<int>(red_depths_.size());
    if (r_cnt >= 12) {
        double u_c = red_sum_u / r_cnt;
        double v_c = red_sum_v / r_cnt;
        std::nth_element(red_depths_.begin(),
                         red_depths_.begin() + r_cnt / 2,
                         red_depths_.end());
        double d_center = red_depths_[static_cast<size_t>(r_cnt / 2)] + 0.013;

        Vec3 p_cam((u_c - cx) * d_center / focal,
                   (v_c - cy) * d_center / focal,
                   -d_center);
        Vec3 p_w = t_cam + R_cam * p_cam;
        p_w.z() = std::clamp(p_w.z(), 0.012, 0.025);

        out.red_cube.detected = true;
        out.red_cube.world_pos = p_w;
        out.red_cube.depth_m = d_center;
        out.red_cube.pixel_count = r_cnt;
        out.red_cube.u_norm = u_c / static_cast<double>(width_);
        out.red_cube.v_norm = v_c / static_cast<double>(height_);
    }

    // 4. 结算绿色放置台顶面中心 3D 位置（仅当完整看见足够多绿色像素、未严重裁边时锁定）
    int g_cnt = static_cast<int>(green_z_samples_.size());
    if (g_cnt >= 60) {
        double u_c = green_sum_u / g_cnt;
        double v_c = green_sum_v / g_cnt;
        double u_n = u_c / static_cast<double>(width_);
        double v_n = v_c / static_cast<double>(height_);

        // 要求绿色平台质心不要贴在画面最边缘，确保看到完整平台再算中心
        if (u_n > 0.12 && u_n < 0.88 && v_n > 0.12 && v_n < 0.88) {
            // 取 80% 分位数作为平台顶面高度（避开侧面像素拉低 z）
            size_t idx_top = static_cast<size_t>(0.80 * (g_cnt - 1));
            std::nth_element(green_z_samples_.begin(),
                             green_z_samples_.begin() + static_cast<long>(idx_top),
                             green_z_samples_.end());
            double top_z = std::clamp(green_z_samples_[idx_top], 0.002, 0.045);

            out.green_platform.detected = true;
            out.green_platform.world_pos = Vec3(green_sum_x / g_cnt, green_sum_y / g_cnt, top_z);
            out.green_platform.depth_m = green_sum_d / g_cnt;
            out.green_platform.pixel_count = g_cnt;
            out.green_platform.u_norm = u_n;
            out.green_platform.v_norm = v_n;
        }
    }

    return out;
}

} // namespace so101

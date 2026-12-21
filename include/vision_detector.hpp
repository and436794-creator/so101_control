#pragma once

#include "arm_model.hpp"
#include <mujoco/mujoco.h>
#include <vector>

namespace so101 {

struct VisionDetection {
    bool detected = false;
    Vec3 world_pos = Vec3::Zero(); // 视觉反投影估计的物体 3D 世界坐标
    double depth_m = 0.0;          // 相机系目标深度 (m)
    int pixel_count = 0;           // 分割到的目标像素数
    double u_norm = 0.0;           // 图像归一化质心 X [0, 1]
    double v_norm = 0.0;           // 图像归一化质心 Y [0, 1] (bottom-to-top)
};

// Eye-in-Hand (眼在手上) RGB-D 视觉检测与 3D 反投影模块：
//   1. 利用 MuJoCo 离屏渲染 (mjFB_OFFSCREEN) 读取 wrist_cam 的 RGB + 深度缓冲
//   2. 颜色阈值分割提取目标像素质心与中位深度（抗边缘噪声）
//   3. 结合相机内参 (fovy) + OpenGL 非线性深度还原 + 手眼外参 (cam_xpos, cam_xmat) 反投影至世界坐标系
class EyeInHandVision {
public:
    bool init(const mjModel* m, const mjrContext* con, const char* cam_name = "wrist_cam",
              int width = 160, int height = 120);

    // 从腕部相机离屏图像中检测红色方块 3D 世界坐标（不读取 d->xpos 真值！）
    VisionDetection detectRedCube(
        const mjModel* m,
        const mjData* d,
        mjvOption* opt,
        mjvScene* scn,
        mjrContext* con
    );

    bool isReady() const { return ready_; }

private:
    bool ready_ = false;
    int cam_id_ = -1;
    int width_ = 160;
    int height_ = 120;
    mjvCamera cam_;

    // 预分配像素缓冲，避免渲染循环内堆分配
    std::vector<unsigned char> rgb_buf_;
    std::vector<float> depth_buf_;
    std::vector<double> depth_samples_;
};

} // namespace so101

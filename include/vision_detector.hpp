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

struct SceneVisionResult {
    VisionDetection red_cube;
    VisionDetection green_platform;
};

// Eye-in-Hand (眼在手上) RGB-D 视觉检测与 3D 反投影模块：
//   单次离屏渲染同时检测：
//     1) 红色可抓取方块（像素质心 + 中位深度反投影）
//     2) 绿色目标放置台（逐像素 3D 反投影均值求顶面中心 + 顶面高度估计，抗透视倾斜误差）
class EyeInHandVision {
public:
    bool init(const mjModel* m, const mjrContext* con, const char* cam_name = "wrist_cam",
              int width = 160, int height = 120);

    // 单次离屏取图，同时检测红方块与绿放置台（均不读取 MuJoCo 物体真值！）
    SceneVisionResult detectScene(
        const mjModel* m,
        const mjData* d,
        mjvOption* opt,
        mjvScene* scn,
        mjrContext* con
    );

    VisionDetection detectRedCube(
        const mjModel* m,
        const mjData* d,
        mjvOption* opt,
        mjvScene* scn,
        mjrContext* con
    ) {
        return detectScene(m, d, opt, scn, con).red_cube;
    }

    bool isReady() const { return ready_; }

private:
    bool ready_ = false;
    int cam_id_ = -1;
    int width_ = 160;
    int height_ = 120;
    mjvCamera cam_;

    std::vector<unsigned char> rgb_buf_;
    std::vector<float> depth_buf_;
    std::vector<double> red_depths_;
    std::vector<double> green_z_samples_;
};

} // namespace so101

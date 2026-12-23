#pragma once

#include <array>
#include <cstdint>
#include <string>

namespace so101 {

struct RealArmCalib {
    std::array<int, 6> sign = {1, 1, 1, 1, 1, 1};
    std::array<double, 6> zero_raw = {2048.0, 2048.0, 2048.0, 2048.0, 2048.0, 2048.0};
    double grip_closed_rad = 0.0;   // zero_raw[5]=1817 对齐实体闭合位，MuJoCo 夹爪 0 deg 刚好贴合不穿模
    double grip_open_rad = 0.85;    // 约 +49 deg（张口 4~5 cm，最适合抓方块）
    double table_z = 0.015;         // 桌面高度（基座坐标系下，可现场微调）
    double cam_pitch_deg = 12.0;    // 腕部相机相对夹爪光轴俯仰安装角标定（可用 +/- 现场微调）
    double ibvs_u = 320.0;          // IBVS 理想抓取目标像素横坐标 u*（正对夹爪中心）
    double ibvs_v = 310.0;          // IBVS 理想抓取目标像素纵坐标 v*（正对两白指尖上方中心）
    bool has_ibvs_jac = false;      // 是否已完成腕部相机 2x2 图像雅可比自动标定（[A] 键一键自标定）
    std::array<double, 4> K_ibvs = {0.0, 0.0, 0.0, 0.0}; // 逆图像雅可比 J^-1: [dr/du, dr/dv, dt/du, dt/dv] (m/px)
    bool has_homography = false;    // 全局俯视相机 4 点单应性矩阵是否已标定
    std::array<double, 9> H_g2w = {1, 0, 0, 0, 1, 0, 0, 0, 1}; // pixel(u,v,1) -> robot_base(X,Y,1)
    double pick_radial_offset = -0.020; // 非对称单动爪补偿：闭合指尖中心相对张开 grasp_center 内收 20mm，让双指对称包住方块正中心
    double pick_trim_x = 0.0;       // 抓取中心微调 X (m，方向键 ↑/↓ ±3mm)
    double pick_trim_y = 0.0;       // 抓取中心微调 Y (m，方向键 ←/→ ±3mm)
    double drop_x = 0.20;           // 目标放置区中心 X (m，按 [D] 一键示教)
    double drop_y = -0.14;          // 目标放置区中心 Y (m，按 [D] 一键示教)

    bool load(const std::string& path);
    bool save(const std::string& path) const;
};

struct ServoTelemetry {
    std::array<int, 6> raw_pos = {2048, 2048, 2048, 2048, 2048, 2048};
    std::array<double, 6> q_rad = {0, 0, 0, 0, 0, 0};
    std::array<double, 6> voltage = {0, 0, 0, 0, 0, 0};
    std::array<int, 6> temp_c = {0, 0, 0, 0, 0, 0};
    std::array<bool, 6> online = {false, false, false, false, false, false};
    bool all_online = false;
};

// 原生 Linux POSIX C++17 飞特 STS3215 1 Mbps 半双工串口总线驱动（零外部依赖）
class FeetechBus {
public:
    FeetechBus() = default;
    ~FeetechBus();

    FeetechBus(const FeetechBus&) = delete;
    FeetechBus& operator=(const FeetechBus&) = delete;

    bool openPort(const std::string& port = "/dev/ttyACM0");
    void closePort();
    bool isOpen() const { return fd_ >= 0; }

    // 读 1~6 号舵机状态（纯只读，不发任何运动指令）
    bool readAll(const RealArmCalib& calib, ServoTelemetry& out);

    // 写安全速度/加速度/力矩百分比限幅（首次上电保护）
    bool configureSafetyLimits(uint8_t max_acc = 25, uint16_t max_speed = 450, uint16_t torque_limit = 550);

    // 开关全部 6 个舵机力矩（false = 急停卸力 / 影子模式）
    bool setTorqueEnable(bool enable);

    // 原子 SYNC_WRITE 同步下发 6 轴目标弧度（内置软限位 + 限速滤波）
    bool syncWriteGoals(const std::array<double, 6>& q_goal_rad, const RealArmCalib& calib);

    static int radToRaw(double q_rad, int sign, double zero_raw);
    static double rawToRad(int raw, int sign, double zero_raw);

private:
    bool writeReg1(uint8_t id, uint8_t addr, uint8_t val);
    bool writeReg2(uint8_t id, uint8_t addr, uint16_t val);
    bool readRegs(uint8_t id, uint8_t addr, uint8_t len, uint8_t* out_buf);
    static uint8_t checksum(const uint8_t* data, size_t n);

    int fd_ = -1;
};

} // namespace so101

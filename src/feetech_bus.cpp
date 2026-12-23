#include "feetech_bus.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <sys/select.h>
#include <termios.h>
#include <unistd.h>

namespace so101 {

namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kTicksPerRad = 4096.0 / (2.0 * kPi);
constexpr double kRadPerTick = (2.0 * kPi) / 4096.0;
} // namespace

bool RealArmCalib::load(const std::string& path) {
    std::ifstream in(path);
    if (!in.is_open()) return false;
    std::string key;
    while (in >> key) {
        if (key == "sign") {
            for (int i = 0; i < 6; ++i) in >> sign[i];
        } else if (key == "zero_raw") {
            for (int i = 0; i < 6; ++i) in >> zero_raw[i];
        } else if (key == "grip_closed_rad") {
            in >> grip_closed_rad;
        } else if (key == "grip_open_rad") {
            in >> grip_open_rad;
        } else if (key == "table_z") {
            in >> table_z;
        } else if (key == "cam_pitch_deg") {
            in >> cam_pitch_deg;
        } else if (key == "ibvs_u") {
            in >> ibvs_u;
        } else if (key == "ibvs_v") {
            in >> ibvs_v;
        } else if (key == "K_ibvs") {
            for (int i = 0; i < 4; ++i) in >> K_ibvs[i];
            has_ibvs_jac = true;
        } else if (key == "H_g2w") {
            for (int i = 0; i < 9; ++i) in >> H_g2w[i];
            has_homography = true;
        } else if (key == "pick_radial_offset") {
            in >> pick_radial_offset;
        } else if (key == "pick_trim_xy") {
            in >> pick_trim_x >> pick_trim_y;
        } else if (key == "drop_xy") {
            in >> drop_x >> drop_y;
        }
    }
    return true;
}

bool RealArmCalib::save(const std::string& path) const {
    std::ofstream out(path);
    if (!out.is_open()) return false;
    out << "sign";
    for (int i = 0; i < 6; ++i) out << " " << sign[i];
    out << "\nzero_raw";
    for (int i = 0; i < 6; ++i) out << " " << zero_raw[i];
    out << "\ngrip_closed_rad " << grip_closed_rad
        << "\ngrip_open_rad " << grip_open_rad
        << "\ntable_z " << table_z
        << "\ncam_pitch_deg " << cam_pitch_deg
        << "\nibvs_u " << ibvs_u
        << "\nibvs_v " << ibvs_v << "\n";
    if (has_ibvs_jac) {
        out << "K_ibvs";
        for (int i = 0; i < 4; ++i) out << " " << K_ibvs[i];
        out << "\n";
    }
    if (has_homography) {
        out << "H_g2w";
        for (int i = 0; i < 9; ++i) out << " " << H_g2w[i];
        out << "\n";
    }
    out << "pick_radial_offset " << pick_radial_offset
        << "\npick_trim_xy " << pick_trim_x << " " << pick_trim_y
        << "\ndrop_xy " << drop_x << " " << drop_y << "\n";
    return true;
}

FeetechBus::~FeetechBus() {
    closePort();
}

bool FeetechBus::openPort(const std::string& port) {
    closePort();
    fd_ = ::open(port.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd_ < 0) {
        std::cerr << "[FeetechBus] Failed to open " << port << ": " << std::strerror(errno) << "\n";
        return false;
    }

    struct termios tty;
    std::memset(&tty, 0, sizeof(tty));
    if (tcgetattr(fd_, &tty) != 0) {
        std::cerr << "[FeetechBus] tcgetattr failed\n";
        closePort();
        return false;
    }

    cfmakeraw(&tty);
    cfsetispeed(&tty, B1000000);
    cfsetospeed(&tty, B1000000);
    tty.c_cflag |= (CLOCAL | CREAD);
    tty.c_cflag &= ~PARENB;
    tty.c_cflag &= ~CSTOPB;
    tty.c_cflag &= ~CSIZE;
    tty.c_cflag |= CS8;
    tty.c_cc[VMIN] = 0;
    tty.c_cc[VTIME] = 0;

    if (tcsetattr(fd_, TCSANOW, &tty) != 0) {
        std::cerr << "[FeetechBus] tcsetattr failed\n";
        closePort();
        return false;
    }
    tcflush(fd_, TCIOFLUSH);
    return true;
}

void FeetechBus::closePort() {
    if (fd_ >= 0) {
        setTorqueEnable(false);
        ::close(fd_);
        fd_ = -1;
    }
}

uint8_t FeetechBus::checksum(const uint8_t* data, size_t n) {
    unsigned int sum = 0;
    for (size_t i = 0; i < n; ++i) sum += data[i];
    return static_cast<uint8_t>((~sum) & 0xFFu);
}

bool FeetechBus::writeReg1(uint8_t id, uint8_t addr, uint8_t val) {
    if (fd_ < 0) return false;
    uint8_t pkt[8] = {0xFF, 0xFF, id, 4, 0x03, addr, val, 0};
    pkt[7] = checksum(pkt + 2, 5);
    ssize_t w = ::write(fd_, pkt, sizeof(pkt));
    tcdrain(fd_);
    usleep(500);
    return (w == static_cast<ssize_t>(sizeof(pkt)));
}

bool FeetechBus::writeReg2(uint8_t id, uint8_t addr, uint16_t val) {
    if (fd_ < 0) return false;
    uint8_t pkt[9] = {
        0xFF, 0xFF, id, 5, 0x03, addr,
        static_cast<uint8_t>(val & 0xFFu),
        static_cast<uint8_t>((val >> 8) & 0xFFu),
        0
    };
    pkt[8] = checksum(pkt + 2, 6);
    ssize_t w = ::write(fd_, pkt, sizeof(pkt));
    tcdrain(fd_);
    usleep(500);
    return (w == static_cast<ssize_t>(sizeof(pkt)));
}

bool FeetechBus::readRegs(uint8_t id, uint8_t addr, uint8_t len, uint8_t* out_buf) {
    if (fd_ < 0) return false;
    tcflush(fd_, TCIFLUSH);
    uint8_t pkt[8] = {0xFF, 0xFF, id, 4, 0x02, addr, len, 0};
    pkt[7] = checksum(pkt + 2, 5);
    if (::write(fd_, pkt, sizeof(pkt)) != static_cast<ssize_t>(sizeof(pkt))) return false;
    tcdrain(fd_);

    const size_t expected = static_cast<size_t>(6 + len);
    uint8_t rx[64];
    size_t got = 0;
    for (int attempt = 0; attempt < 12 && got < expected; ++attempt) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(fd_, &rfds);
        struct timeval tv;
        tv.tv_sec = 0;
        tv.tv_usec = 3000; // 3 ms
        int sel = select(fd_ + 1, &rfds, nullptr, nullptr, &tv);
        if (sel <= 0) break;
        ssize_t r = ::read(fd_, rx + got, std::min(sizeof(rx) - got, expected - got));
        if (r > 0) got += static_cast<size_t>(r);
    }

    if (got < expected) return false;
    // Scan for 0xFF 0xFF header
    size_t off = 0;
    while (off + expected <= got && !(rx[off] == 0xFF && rx[off + 1] == 0xFF && rx[off + 2] == id)) {
        ++off;
    }
    if (off + expected > got) return false;
    uint8_t ck = checksum(rx + off + 2, static_cast<size_t>(3 + len));
    if (ck != rx[off + 5 + len]) return false;
    std::memcpy(out_buf, rx + off + 5, len);
    return true;
}

bool FeetechBus::readAll(const RealArmCalib& calib, ServoTelemetry& out) {
    bool all_ok = true;
    for (int i = 0; i < 6; ++i) {
        uint8_t buf[8] = {0};
        if (readRegs(static_cast<uint8_t>(i + 1), 0x38, 8, buf)) {
            int raw = static_cast<int>(buf[0]) | (static_cast<int>(buf[1]) << 8);
            out.raw_pos[i] = raw;
            out.q_rad[i] = rawToRad(raw, calib.sign[i], calib.zero_raw[i]);
            out.voltage[i] = buf[6] * 0.1;
            out.temp_c[i] = buf[7];
            out.online[i] = true;
        } else {
            out.online[i] = false;
            all_ok = false;
        }
    }
    out.all_online = all_ok;
    return all_ok;
}

bool FeetechBus::configureSafetyLimits(uint8_t max_acc, uint16_t max_speed, uint16_t torque_limit) {
    bool ok = true;
    for (int i = 1; i <= 6; ++i) {
        ok &= writeReg1(static_cast<uint8_t>(i), 0x29, max_acc);       // Acceleration
        ok &= writeReg2(static_cast<uint8_t>(i), 0x2E, max_speed);     // Goal Speed
        ok &= writeReg2(static_cast<uint8_t>(i), 0x30, torque_limit);  // Torque Limit (0..1000)
    }
    return ok;
}

bool FeetechBus::setTorqueEnable(bool enable) {
    bool ok = true;
    for (int i = 1; i <= 6; ++i) {
        ok &= writeReg1(static_cast<uint8_t>(i), 0x28, enable ? 1 : 0);
    }
    return ok;
}

bool FeetechBus::syncWriteGoals(const std::array<double, 6>& q_goal_rad, const RealArmCalib& calib) {
    if (fd_ < 0) return false;
    // SYNC_WRITE (0x83) to Goal Position (0x2A), 2 bytes per servo * 6 servos
    // Packet: [0xFF, 0xFF, 0xFE(broadcast), len=22, 0x83, 0x2A, 0x02, (id, lo, hi)*6, cksum]
    uint8_t pkt[26];
    pkt[0] = 0xFF;
    pkt[1] = 0xFF;
    pkt[2] = 0xFE;
    pkt[3] = 4 + 6 * 3; // 22
    pkt[4] = 0x83;
    pkt[5] = 0x2A;
    pkt[6] = 0x02;
    size_t idx = 7;
    for (int i = 0; i < 6; ++i) {
        int raw = radToRaw(q_goal_rad[i], calib.sign[i], calib.zero_raw[i]);
        pkt[idx++] = static_cast<uint8_t>(i + 1);
        pkt[idx++] = static_cast<uint8_t>(raw & 0xFF);
        pkt[idx++] = static_cast<uint8_t>((raw >> 8) & 0xFF);
    }
    pkt[idx] = checksum(pkt + 2, idx - 2);
    ssize_t w = ::write(fd_, pkt, idx + 1);
    tcdrain(fd_);
    return (w == static_cast<ssize_t>(idx + 1));
}

int FeetechBus::radToRaw(double q_rad, int sign, double zero_raw) {
    double raw = zero_raw + static_cast<double>(sign) * q_rad * kTicksPerRad;
    return std::clamp(static_cast<int>(std::llround(raw)), 100, 3995);
}

double FeetechBus::rawToRad(int raw, int sign, double zero_raw) {
    return static_cast<double>(sign) * (static_cast<double>(raw) - zero_raw) * kRadPerTick;
}

} // namespace so101

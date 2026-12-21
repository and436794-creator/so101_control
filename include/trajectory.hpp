#pragma once

#include <Eigen/Dense>
#include <algorithm>

namespace so101 {

// 标量五次多项式（Minimum-Jerk）时间缩放：
// 满足边界条件 s(0)=0, s(T)=1, s'(0)=s'(T)=0, s''(0)=s''(T)=0，消除起停加速度与力矩冲击
struct QuinticScale {
    double s = 0.0;
    double sd = 0.0;
    double sdd = 0.0;

    static QuinticScale evaluate(double t, double duration) {
        QuinticScale out;
        if (duration <= 1e-6) {
            out.s = 1.0;
            return out;
        }
        if (t <= 0.0) {
            return out;
        }
        if (t >= duration) {
            out.s = 1.0;
            return out;
        }
        double u = t / duration;
        double u2 = u * u;
        double u3 = u2 * u;
        double u4 = u3 * u;
        double u5 = u4 * u;
        out.s   = 10.0 * u3 - 15.0 * u4 + 6.0 * u5;
        out.sd  = (30.0 * u2 - 60.0 * u3 + 30.0 * u4) / duration;
        out.sdd = (60.0 * u - 180.0 * u2 + 120.0 * u3) / (duration * duration);
        return out;
    }
};

// 任意维度向量 Minimum-Jerk 轨迹插补器（支持 3D 笛卡尔位置或 5D/6D 关节空间）
template <int Dim>
struct QuinticTrajectory {
    using Vec = Eigen::Matrix<double, Dim, 1>;

    Vec p0 = Vec::Zero();
    Vec p1 = Vec::Zero();
    double duration = 1.0;

    void reset(const Vec& start, const Vec& goal, double T) {
        p0 = start;
        p1 = goal;
        duration = std::max(1e-3, T);
    }

    void sample(double t, Vec& pos, Vec& vel, Vec& acc) const {
        QuinticScale q = QuinticScale::evaluate(t, duration);
        Vec diff = p1 - p0;
        pos = p0 + q.s * diff;
        vel = q.sd * diff;
        acc = q.sdd * diff;
    }
};

// 多路点连续关节/笛卡尔五次多项式分段轨迹（用于跟踪 RRT-Connect 避障路径）
template <int Dim>
class MultiSegmentQuintic {
public:
    using Vec = Eigen::Matrix<double, Dim, 1>;

    void reset(const std::vector<Vec>& waypoints, double max_vel = 1.35, double min_seg_time = 0.35) {
        waypoints_ = waypoints;
        seg_durations_.clear();
        cum_times_.clear();
        total_duration_ = 0.0;

        if (waypoints_.size() < 2) return;
        cum_times_.push_back(0.0);
        for (size_t i = 0; i + 1 < waypoints_.size(); ++i) {
            double max_disp = (waypoints_[i + 1] - waypoints_[i]).cwiseAbs().maxCoeff();
            // 五次多项式峰值速度 = 1.875 * disp / T => T >= 1.875 * disp / max_vel
            double T = std::max(min_seg_time, 1.875 * max_disp / std::max(0.1, max_vel));
            seg_durations_.push_back(T);
            total_duration_ += T;
            cum_times_.push_back(total_duration_);
        }
    }

    bool empty() const { return waypoints_.size() < 2; }
    double totalDuration() const { return total_duration_; }

    void sample(double t, Vec& pos, Vec& vel, Vec& acc) const {
        if (waypoints_.empty()) {
            pos.setZero(); vel.setZero(); acc.setZero();
            return;
        }
        if (waypoints_.size() == 1 || t <= 0.0) {
            pos = waypoints_.front(); vel.setZero(); acc.setZero();
            return;
        }
        if (t >= total_duration_) {
            pos = waypoints_.back(); vel.setZero(); acc.setZero();
            return;
        }
        size_t seg = 0;
        while (seg + 1 < seg_durations_.size() && t > cum_times_[seg + 1]) {
            ++seg;
        }
        double local_t = t - cum_times_[seg];
        QuinticScale q = QuinticScale::evaluate(local_t, seg_durations_[seg]);
        Vec diff = waypoints_[seg + 1] - waypoints_[seg];
        pos = waypoints_[seg] + q.s * diff;
        vel = q.sd * diff;
        acc = q.sdd * diff;
    }

private:
    std::vector<Vec> waypoints_;
    std::vector<double> seg_durations_;
    std::vector<double> cum_times_;
    double total_duration_ = 0.0;
};

} // namespace so101

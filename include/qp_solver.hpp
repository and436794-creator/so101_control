#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace so101 {

struct QPSettings {
    int max_iters = 80;
    double rho = 1.0;        // ADMM 增广拉格朗日罚参数
    double sigma = 1e-6;     // 原始变量微小正则化（确保矩阵严格正定）
    double alpha = 1.6;      // OSQP 标准超松弛因子 (over-relaxation)
    double eps_abs = 1e-4;   // 原始/对偶残差收敛阈值
};

struct QPSolution {
    bool converged = false;
    int iters = 0;
    double primal_res = 0.0;
    double dual_res = 0.0;
};

// 固定维度的零堆分配 ADMM 二次规划求解器（OSQP 同源算子分裂算法）：
//   min_{x in R^N}  0.5 * x^T P x + q^T x
//   s.t.            l <= A x <= u
// 支持跨控制周期热启动（Warm-Start），500 Hz 实时求解仅需 ~5-15 us。
template <int N, int M>
class ADMMQPSolver {
public:
    using VecN = Eigen::Matrix<double, N, 1>;
    using VecM = Eigen::Matrix<double, M, 1>;
    using MatNN = Eigen::Matrix<double, N, N>;
    using MatMN = Eigen::Matrix<double, M, N>;

    void resetWarmStart() {
        x_.setZero();
        z_.setZero();
        y_.setZero();
        warm_initialized_ = false;
    }

    QPSolution solve(
        const MatNN& P,
        const VecN& q,
        const MatMN& A,
        const VecM& l,
        const VecM& u,
        VecN& x_out,
        const QPSettings& cfg = QPSettings()
    ) {
        QPSolution info;

        // 防御性约束裁剪：确保 l <= u
        VecM lb = l;
        VecM ub = u;
        for (int i = 0; i < M; ++i) {
            if (lb[i] > ub[i]) {
                double mid = 0.5 * (lb[i] + ub[i]);
                lb[i] = mid;
                ub[i] = mid;
            }
        }

        // 构造并 Cholesky 分解 KKT 等价正则矩阵 K = P + sigma*I + rho*A^T*A (仅分解一次!)
        MatNN K = P + cfg.sigma * MatNN::Identity() + cfg.rho * (A.transpose() * A);
        Eigen::LDLT<MatNN> ldlt(K);

        if (!warm_initialized_) {
            x_.setZero();
            z_ = (A * x_).cwiseMax(lb).cwiseMin(ub);
            y_.setZero();
            warm_initialized_ = true;
        }

        VecN rhs;
        VecM Ax, z_hat, z_prev;

        for (int k = 1; k <= cfg.max_iters; ++k) {
            // 1. x-update: 解 (P + sigma*I + rho*A^T*A) x = sigma*x - q + rho*A^T*(z - y)
            rhs = cfg.sigma * x_ - q + cfg.rho * (A.transpose() * (z_ - y_));
            x_ = ldlt.solve(rhs);

            // 2. 超松弛 + z-update (盒约束精确投影)
            Ax = A * x_;
            z_prev = z_;
            z_hat = cfg.alpha * Ax + (1.0 - cfg.alpha) * z_prev;
            z_ = (z_hat + y_).cwiseMax(lb).cwiseMin(ub);

            // 3. 对偶变量更新 (scaled dual variable)
            y_ += z_hat - z_;

            // 4. 每 4 步检查一次原始/对偶残差收敛性
            if ((k % 4 == 0) || (k == cfg.max_iters)) {
                double r_prim = (Ax - z_).template lpNorm<Eigen::Infinity>();
                double r_dual = (cfg.rho * (A.transpose() * (z_ - z_prev))).template lpNorm<Eigen::Infinity>();
                info.iters = k;
                info.primal_res = r_prim;
                info.dual_res = r_dual;
                if (r_prim <= cfg.eps_abs && r_dual <= cfg.eps_abs) {
                    info.converged = true;
                    break;
                }
            }
        }

        x_out = x_;
        return info;
    }

private:
    VecN x_ = VecN::Zero();
    VecM z_ = VecM::Zero();
    VecM y_ = VecM::Zero();
    bool warm_initialized_ = false;
};

} // namespace so101

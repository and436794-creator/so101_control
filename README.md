# SO-101 Full-Stack C++ Robotics Planning & Control Framework (MuJoCo)

A modular, real-time **C++17 + Eigen3 + MuJoCo** planning, dynamics control, and eye-in-hand perception framework for the 6-DoF **SO-101** manipulator. Built from scratch with **zero external optimization dependencies** and **zero heap allocations inside the 500 Hz control loop**.

---

## Key Highlights

- **Pure Torque-Controlled Multi-Body Dynamics** (`model/so101_torque.xml`): Replaced default position servos with torque-limited `<motor>` actuators (`±3.35 N·m`), extracting exact inertia $M(q)$, Coriolis/gravity/damping bias $h(q,\dot{q}) = \text{qfrc\_bias} - \text{qfrc\_passive}$, geometric Jacobian $J$, and $\dot{J}\dot{q}$ at 500 Hz.
- **Constrained Acceleration-Level QP-OSC** (`include/qp_solver.hpp`, `src/controllers.cpp`):
  - Custom fixed-size Eigen3 **ADMM QP solver** (OSQP-equivalent operator splitting with LDLT pre-factorization and warm-starting, converging in **~11 iterations / 3.1 µs**).
  - Enforces hard **actuator torque limits** ($-\tau_{\max} \le M\ddot{q} + h \le \tau_{\max}$), **joint velocity limits**, and **2nd-order Control Barrier Function (CBF) joint position limits** simultaneously.
- **Analytical Khatib OSC & Dynamics Feedforward Baselines**:
  - Operational Space Control with dynamically consistent null-space projection ($N^T = I - J^T \bar{J}^T$), Joint-Space Computed Torque Control (CTC), Gravity Compensation (`0.00 mm` drift over 5 s), and an unconstrained Pure PD baseline for quantitative A/B benchmarking.
- **Bidirectional RRT-Connect Obstacle Avoidance & Minimum-Jerk Trajectories** (`src/rrt_planner.cpp`, `include/trajectory.hpp`):
  - Joint-space RRT-Connect using MuJoCo's exact 3D collision engine (checking all links, wrist camera, and carried payload against obstacles with safety margins) + random **Shortcut** path smoothing (**1.5 ms** solve time, compressing 23 raw waypoints to 3).
  - Analytical **Quintic (Minimum-Jerk)** single- and multi-segment trajectories ensuring $C^2$-continuous position, velocity, and acceleration profiles.
- **Sensorless Impedance Contact Detection & Active Eye-in-Hand RGB-D Perception** (`src/vision_detector.cpp`):
  - Detects cube touchdown on the solid physical green platform via vertical impedance stall without F/T sensors.
  - Offscreen MuJoCo RGB-D rendering from `wrist_cam` with active workspace scanning (`SCAN_PLATFORM`), dual-target color segmentation (red cube + green platform), OpenGL depth-buffer linearization, pinhole back-projection, and hand-eye extrinsic transform.

---

## Architecture

```text
so101_control/
├── include/
│   ├── arm_model.hpp        # Zero-alloc MuJoCo kinematics & dynamics extractor (M, h, J, Jdot*qd)
│   ├── qp_solver.hpp        # Fixed-size Eigen3 ADMM QP solver (warm-started, OSQP algorithm)
│   ├── controllers.hpp      # QP-OSC, Khatib OSC, Joint CTC, Gravity Comp, Pure PD, Gripper Impedance
│   ├── trajectory.hpp       # Quintic (Minimum-Jerk) & MultiSegmentQuintic trajectory generators
│   ├── rrt_planner.hpp      # Bidirectional RRT-Connect + MuJoCo collision checker + Shortcut smoother
│   ├── vision_detector.hpp  # Eye-in-Hand wrist_cam offscreen RGB-D segmentation & 3D back-projection
│   └── pick_place_fsm.hpp   # Full-stack task FSM (Stowed -> Unfold -> Scan -> Grasp -> RRT Avoid -> Place)
├── src/                     # Modular C++17 implementations & GUI/Benchmark entry point
├── model/                   # Pure torque & position XML models with solid platform & obstacle wall
├── scripts/plot_results.py  # Automated benchmark visualization script
└── docs/                    # Exported benchmark CSV logs & comparison plots
```

---

## Quantitative Benchmarks (500 Hz Pure Torque Control)

### 1. High-Speed Figure-8 Tracking + 4.0 N Lateral Impulse Stress Test

| Controller | Pos RMSE (mm) | Max Error (mm) | Peak Torque (N·m) | Max Joint Vel (rad/s) | Avg Loop (µs) |
|---|---:|---:|---:|---:|---:|
| **QP-OSC (Constrained ADMM)** | **1.51** | **7.08** | **3.11** ($\le 3.35$) | **2.71** ($\le 3.50$) | **3.78** |
| **OSC (Analytical Unconstrained)** | 1.39 | 7.06 | 6.55 *(violates limit!)* | 3.02 | 3.21 |
| **PURE_PD (No Dynamics FF)** | 30.87 | 44.58 | 1.96 | 1.05 | 1.58 |

- Compared with the Pure PD baseline, **QP-OSC reduces dynamic tracking RMSE by 95.1%** (`30.87 mm` $\rightarrow$ `1.51 mm`) while strictly honoring hardware torque and velocity limits during a `4.0 N` lateral impulse.

![Stress Test Benchmark](docs/images/stress_benchmark.png)

### 2. Obstacle-Avoidance Pick-and-Place Benchmark

| Configuration | Task RMSE (mm) | RRT Plan (ms) | Obstacle Collisions | Peak Torque (N·m) | Final Cube Z (m) | XY Error (mm) | Landed on Platform |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **QP-OSC + RRT-Connect** | **7.90** | **1.49** | **0** | **1.60** | **0.0250** | **9.0** | **YES** |
| **OSC + RRT-Connect** | 6.47 | 1.48 | 0 | 2.55 | 0.0250 | 9.0 | YES |
| **OSC (No RRT / Direct Line)** | 51.50 | - | **4007** | 19.37 | 0.0149 | 130.8 | **NO** |
| **PURE_PD + RRT** | 20.69 | 1.80 | 0 | 1.59 | 0.0250 | 8.5 | YES |
| **GRAVITY_COMP (5 s hold)** | **0.00** | - | 0 | 0.40 | 0.0149 | - | - |

![Obstacle Avoidance Comparison](docs/images/obstacle_avoidance.png)

---

## Build & Run

### Dependencies
- CMake $\ge$ 3.16, C++17 compiler (`g++`), Eigen3 ($\ge$ 3.3), GLFW3, OpenGL, MuJoCo 4.2.0 (`~/mujoco-4.2.0`).
- Place the official SO-101 STL mesh assets under `model/assets/` (excluded from Git via `.gitignore` to keep the repository lightweight).

### Build
```bash
cmake -B build && cmake --build build -j4
```

### Run Interactive Visualization (with Wrist Cam PiP & 3D Planned Path)
```bash
./build/so101_test
```
**Keyboard Controls**:
- `1`: **QP-OSC** (Constrained ADMM QP + CBF/Vel/Torque limits)
- `2`: **Analytical Khatib OSC** (Dynamics FF + Null-Space Projection)
- `3`: **Pure PD Baseline** (No Dynamics FF)
- `4`: **Gravity Compensation** (Zero-G free float; use `Ctrl + Right-Drag` to perturb arm)
- `O`: Toggle **RRT-Connect Obstacle Avoidance** ON/OFF (auto-resets to compare avoidance vs. wall collision)
- `V`: Toggle **Eye-in-Hand RGB-D Vision** vs. Ground Truth
- `R`: Reset episode to fully retracted (`STOWED`) initial posture

### Run Benchmarks & Regenerate Plots
```bash
./build/so101_test --benchmark --stress --export-dir docs/data
python3 scripts/plot_results.py
```

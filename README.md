# SO-101 Full-Stack C++ Robotics Control & Real-Hardware Sim2Real Framework

A modular, real-time **C++17 + Eigen3 + MuJoCo + OpenCV** planning, dynamics control, and **Sim2Real physical deployment** framework for the 6-DoF **SO-101** manipulator. Runs both **500 Hz pure-torque dynamics control in MuJoCo** (ADMM QP-OSC + RRT-Connect + Eye-in-Hand RGB-D) and **50 Hz real-hardware closed-loop dual-camera visual servoing** on a physical SO-101 robot arm via a zero-dependency POSIX C++17 Feetech STS3215 bus driver.

---

## Real-Hardware Sim2Real Demo (2 Consecutive Trials)

<p align="center">
  <img src="docs/images/real_so101_demo.gif" alt="SO-101 Real Hardware Dual-Camera IBVS Pick-and-Place" width="760"/>
</p>

![SO-101 Real Hardware 3-Stage Storyboard](docs/images/real_so101_strip.jpg)

> **Live Hardware Pipeline (`./build/so101_real`)**: Eye-to-Hand Global Homography (`0.0 mm` reproj err) $\rightarrow$ Eye-in-Hand Wrist Auto-Jacobian Closed-Loop IBVS (`< 9 px / < 2 mm` convergence) $\rightarrow$ Dead-Center Grasp $\rightarrow$ Joint-Space RRT-Connect Carry $\rightarrow$ User-Taught Drop Pad.

---

## Key Highlights

### Real-Hardware Sim2Real Deployment (`build/so101_real`)
- **Native POSIX C++17 Feetech STS3215 1 Mbps Driver** (`include/feetech_bus.hpp`, `src/feetech_bus.cpp`): Zero-dependency Linux `termios` half-duplex serial driver with atomic `SYNC_WRITE`, zero-jump torque activation, servo speed/acceleration/torque limits, and instant `Space`/`ESC` hardware E-STOP.
- **50 Hz MuJoCo 3D Digital Twin & Dual-Camera PiP** (`src/real_main.cpp`, `model/scene_real.xml`): Real-time 1:1 6-joint encoder sync into MuJoCo + dual multithreaded V4L2 MJPG camera capture (`Eye-to-Hand` global overhead + `Eye-in-Hand` wrist camera) rendered via non-blocking OpenGL 2D PiP textures with USB auto-reconnect.
- **Coarse-to-Fine Dual-Camera Pick-and-Place (`< 2 mm` Closed-Loop Accuracy)**:
  1. **Eye-to-Hand Global Homography (`[N]`)**: 4-point zero-ruler calibration (`0.0 mm` reprojection error, `0.3 mm` repeatability) with inverse-homography AR projection of the user-taught **`DROP ZONE`** (`[D]`) directly onto the live overhead camera feed.
  2. **Online Self-Calibrating Eye-in-Hand IBVS (`[A]` -> `[V]`)**: 5-second automatic probing (`±15 mm` radial/tangential at wrist-limit-safe `z = 0.075 m`) to measure the exact $2\times 2$ Image Jacobian $J$ and inverse $K_{\text{ibvs}} = J^{-1}$ in the SO(2)-invariant polar gripper frame. **Discrete Look-and-Move IBVS** ($\Delta p = -0.75\,J^{-1} e_{uv}$) converges below `< 9 px` (`< 2 mm`), completely eliminating Sim2Real kinematic mismatch, servo gear backlash, and 3D perspective parallax.
  3. **Collision-Free Joint-Space RRT-Connect Transport**: Smoothly plans and executes $C^2$ Minimum-Jerk Quintic trajectories from any desktop cube position to the custom `DROP ZONE`.

### Simulation Pure-Torque Dynamics & Planning Stack (`build/so101_test`)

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
│   ├── feetech_bus.hpp      # Native POSIX C++17 Feetech STS3215 1 Mbps serial bus driver & calibration I/O
│   ├── qp_solver.hpp        # Fixed-size Eigen3 ADMM QP solver (warm-started, OSQP algorithm)
│   ├── controllers.hpp      # QP-OSC, Khatib OSC, Joint CTC, Gravity Comp, Pure PD, Gripper Impedance
│   ├── trajectory.hpp       # Quintic (Minimum-Jerk) & MultiSegmentQuintic trajectory generators
│   ├── rrt_planner.hpp      # Bidirectional RRT-Connect + MuJoCo collision checker + Shortcut smoother
│   ├── vision_detector.hpp  # Eye-in-Hand wrist_cam offscreen RGB-D segmentation & 3D back-projection
│   └── pick_place_fsm.hpp   # Full-stack task FSM (Stowed -> Unfold -> Scan -> Grasp -> RRT Avoid -> Place)
├── src/
│   ├── main.cpp             # MuJoCo 500 Hz pure-torque simulation GUI & benchmark runner (so101_test)
│   ├── real_main.cpp        # Real SO-101 50 Hz digital twin, dual-cam Homography + Auto-IBVS + RRT (so101_real)
│   └── feetech_bus.cpp      # Low-level STS3215 packet protocol & calibration persistence
├── config/real_calib.txt    # Persisted real-arm zero offsets, 4-pt Homography, 2x2 IBVS Jacobian & Drop Zone
├── model/                   # Pure torque XML, obstacle scene & clean real-desk digital twin (scene_real.xml)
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
- CMake $\ge$ 3.16, C++17 compiler (`g++`), Eigen3 ($\ge$ 3.3), GLFW3, OpenGL, MuJoCo 4.2.0 (`~/mujoco-4.2.0`), and OpenCV ($\ge$ 4.2, for `so101_real`).
- Place the official SO-101 STL mesh assets under `model/assets/` (excluded from Git via `.gitignore` to keep the repository lightweight).

### Build Both Simulation & Real-Hardware Binaries
```bash
cmake -B build && cmake --build build -j4
```

### 1. Run Real Physical SO-101 Hardware Stack (`so101_real`)
```bash
sudo chmod 666 /dev/ttyACM0   # First-time serial permission
./build/so101_real            # Auto-detects wrist camera (2M) & global overhead camera
```
**Real-Hardware Workflow & Controls**:
- **Startup Safety**: Always starts in **Shadow Mode (Torque OFF)** for safe 1:1 digital-twin sync verification.
- `N` (×4 in Shadow Mode): Zero-ruler 4-point Global Homography calibration (`H_g2w`, auto-saved).
- `D`: Teach custom desktop **`DROP ZONE`** at current gripper pose (auto-saved & projected onto global camera video).
- `T`: Toggle safe servo torque ON/OFF (zero-jump initialization).
- `A` (with open jaws straddling cube, Torque ON): 5-second **Auto-IBVS 2×2 Image Jacobian Calibration** (`K_ibvs`, auto-saved).
- `V`: Execute full **Global Coarse Approach -> Wrist IBVS `< 2 mm` Lock -> Grasp -> RRT-Connect Carry -> Drop**.
- `H` / `O` / `C`: Smooth Scan Home / Open Gripper / Close Gripper.
- `↑ ↓ ← →` / `U J`: Live `±3 mm` XY trim / `±5 mm` height trim (`S` to save).
- `Space` / `ESC`: **INSTANT Hardware E-STOP** (disables all 6 servo torques immediately).

### 2. Run MuJoCo 500 Hz Pure-Torque Simulation (`so101_test`)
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

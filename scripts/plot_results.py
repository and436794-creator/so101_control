#!/usr/bin/env python3
"""Generate publication-quality benchmark comparison plots from so101_test CSV logs."""

import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np


def load_csv(path):
    cols = {}
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for k in reader.fieldnames:
            cols[k] = []
        for row in reader:
            for k, v in row.items():
                if k == "state":
                    cols[k].append(v)
                else:
                    cols[k].append(float(v))
    for k in cols:
        if k != "state":
            cols[k] = np.array(cols[k])
    return cols


def plot_stress_comparison(data_dir, out_path):
    qp = load_csv(os.path.join(data_dir, "stress_qp_osc.csv"))
    osc = load_csv(os.path.join(data_dir, "stress_osc.csv"))
    pd = load_csv(os.path.join(data_dir, "stress_pure_pd.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=150)
    fig.suptitle(
        "SO-101 High-Speed Figure-8 Tracking + 4.0 N Lateral Impulse (500 Hz Pure Torque Control)",
        fontsize=13, fontweight="bold",
    )

    # 1. Tracking Error vs Time
    ax = axes[0, 0]
    ax.axvspan(2.5, 2.7, color="#ffcccc", alpha=0.6, label="4.0 N Impulse [2.5-2.7s]")
    ax.plot(pd["time"], pd["pos_err_mm"], color="#d62728", ls="--", lw=1.6, label="PURE_PD (RMSE=30.9 mm)")
    ax.plot(osc["time"], osc["pos_err_mm"], color="#ff7f0e", lw=1.6, alpha=0.9, label="OSC Analytical (RMSE=1.4 mm)")
    ax.plot(qp["time"], qp["pos_err_mm"], color="#1f77b4", lw=2.0, label="QP-OSC Constrained (RMSE=1.5 mm)")
    ax.set_title("End-Effector Position Tracking Error")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position Error (mm)")
    ax.set_xlim(0.5, 5.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")

    # 2. Max Joint Torque vs Actuator Limit (3.35 Nm)
    ax = axes[0, 1]
    ax.axvspan(2.5, 2.7, color="#ffcccc", alpha=0.6, label="4.0 N Impulse")
    ax.axhline(3.35, color="black", ls=":", lw=1.6, label="Hardware Torque Limit (3.35 Nm)")
    ax.plot(osc["time"], osc["max_tau"], color="#ff7f0e", lw=1.6, label="OSC Unconstrained (Peak=6.55 Nm!)")
    ax.plot(qp["time"], qp["max_tau"], color="#1f77b4", lw=2.0, label="QP-OSC Constrained (Peak=3.11 Nm)")
    ax.plot(pd["time"], pd["max_tau"], color="#d62728", ls="--", lw=1.4, label="PURE_PD (Peak=1.96 Nm)")
    ax.set_title("Peak Commanded Torque vs. Hard Actuator Limit")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Max |tau| (N·m)")
    ax.set_xlim(0.0, 5.0)
    ax.set_ylim(0.0, 7.2)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")

    # 3. XY Figure-8 Path Tracking
    ax = axes[1, 0]
    m = qp["time"] >= 0.6
    ax.plot(qp["tgt_x"][m] * 1000, qp["tgt_y"][m] * 1000, "k--", lw=1.8, label="Reference Figure-8")
    ax.plot(pd["ee_x"][m] * 1000, pd["ee_y"][m] * 1000, color="#d62728", alpha=0.75, lw=1.4, label="PURE_PD")
    ax.plot(qp["ee_x"][m] * 1000, qp["ee_y"][m] * 1000, color="#1f77b4", lw=2.0, label="QP-OSC")
    ax.set_title("XY Plane High-Speed Trajectory Tracking")
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # 4. Z Tracking under Dynamic Coupling
    ax = axes[1, 1]
    ax.axvspan(2.5, 2.7, color="#ffcccc", alpha=0.6)
    ax.plot(qp["time"], qp["tgt_z"] * 1000, "k--", lw=1.8, label="Reference Z")
    ax.plot(pd["time"], pd["ee_z"] * 1000, color="#d62728", lw=1.5, label="PURE_PD (Gravity Sag)")
    ax.plot(qp["time"], qp["ee_z"] * 1000, color="#1f77b4", lw=2.0, label="QP-OSC (Dynamics FF)")
    ax.set_title("Z-Axis Tracking (Gravity Compensation & Impulse Rejection)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Z (mm)")
    ax.set_xlim(0.5, 5.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_obstacle_avoidance(data_dir, out_path):
    qp = load_csv(os.path.join(data_dir, "pick_qp_osc.csv"))
    line = load_csv(os.path.join(data_dir, "pick_no_rrt.csv"))

    fig = plt.figure(figsize=(13, 5.5), dpi=150)
    fig.suptitle(
        "Obstacle Avoidance Pick-and-Place: RRT-Connect + QP-OSC vs. Direct Line Transfer",
        fontsize=13, fontweight="bold",
    )

    # Left: 3D Trajectory over Obstacle Wall
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.plot(qp["ee_x"], qp["ee_y"], qp["ee_z"], color="#1f77b4", lw=2.2, label="QP-OSC + RRT-Connect (0 Collisions)")
    ax1.plot(line["ee_x"], line["ee_y"], line["ee_z"], color="#d62728", ls="--", lw=1.6, label="No RRT / Line (4007 Collisions!)")

    # Draw obstacle wall wireframe box: center (0.19, -0.062, 0.060), half (0.065, 0.008, 0.060)
    xc, yc, zc = 0.19, -0.062, 0.060
    hx, hy, hz = 0.065, 0.008, 0.060
    xs = [xc - hx, xc + hx]
    ys = [yc - hy, yc + hy]
    zs = [0.0, zc + hz]
    for z in zs:
        ax1.plot([xs[0], xs[1], xs[1], xs[0], xs[0]], [ys[0], ys[0], ys[1], ys[1], ys[0]], [z] * 5, color="#2266cc", lw=1.5)
    for x in xs:
        for y in ys:
            ax1.plot([x, x], [y, y], zs, color="#2266cc", lw=1.5)

    ax1.scatter([0.22], [0.0], [0.015], color="red", s=60, label="Red Cube Start")
    ax1.scatter([0.15], [-0.15], [0.010], color="green", s=80, marker="s", label="Green Platform")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.set_title("3D End-Effector Trajectory & Obstacle Wall", pad=12)
    ax1.view_init(elev=22, azim=135)
    ax1.legend(fontsize=8, loc="upper left", bbox_to_anchor=(-0.05, 0.98))

    # Right: Cube Z height trajectory showing clean lift, avoidance, and platform landing
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.axhline(0.120, color="#2266cc", ls=":", lw=1.5, label="Obstacle Wall Top (0.120 m)")
    ax2.axhline(0.025, color="green", ls="-.", lw=1.5, label="Expected Cube Z on Platform (0.025 m)")
    ax2.plot(qp["time"], qp["cube_z"], color="#1f77b4", lw=2.2, label="QP-OSC + RRT-Connect (Lands on Platform)")
    ax2.plot(line["time"], line["cube_z"], color="#d62728", ls="--", lw=1.6, label="No RRT (Knocked off to Floor z=0.015m)")
    ax2.set_title("Carried Red Cube Height Trajectory")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Cube Center Z (m)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.subplots_adjust(wspace=0.24)
    plt.savefig(out_path)
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    plot_stress_comparison("docs/data", "docs/images/stress_benchmark.png")
    plot_obstacle_avoidance("docs/data", "docs/images/obstacle_avoidance.png")

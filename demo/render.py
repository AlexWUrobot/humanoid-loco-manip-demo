"""Render the scenario (3D animation) and the summary figure.

    python -m demo.render                 # outputs/demo.gif, demo.mp4, summary.png
    python -m demo.render --no-video      # summary only
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from .scenario import PUSH_DV, PUSH_T, TABLE, metrics, run  # noqa: E402

GREEN, GREY, BLUE, ORANGE, RED = "#76b900", "#5b6470", "#4f7cac", "#e07b39", "#d64545"


def draw_table(ax):
    (x0, x1), (y0, y1), z = TABLE["x"], TABLE["y"], TABLE["z"]
    top = [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]]
    ax.add_collection3d(Poly3DCollection([top], facecolor="#c8b79e", edgecolor="#8a7a62", alpha=0.85))
    for lx, ly in ((x0 + 0.03, y0 + 0.03), (x1 - 0.03, y0 + 0.03), (x1 - 0.03, y1 - 0.03), (x0 + 0.03, y1 - 0.03)):
        ax.plot([lx, lx], [ly, ly], [0, z], color="#8a7a62", lw=3)


def animate(frames, events, path_gif, path_mp4, title, fps=25, dt=0.005):
    stride = max(1, int(round(1.0 / (fps * dt))))
    F = frames[::stride]
    fig = plt.figure(figsize=(8, 6), dpi=90)
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    def draw(i):
        f = F[i]
        ax.cla()
        cx = f["base_pos"][0]
        ax.set_xlim(cx - 0.9, cx + 0.9)
        ax.set_ylim(-0.9, 0.9)
        ax.set_zlim(0, 1.6)
        ax.set_box_aspect((1.8, 1.8, 1.6))
        ax.view_init(elev=16, azim=-58)
        ax.set_axis_off()
        # ground grid
        for g in np.arange(np.floor(cx - 0.9), cx + 1.0, 0.25):
            ax.plot([g, g], [-0.9, 0.9], [0, 0], color="#dde1e6", lw=0.6)
        for g in np.arange(-0.75, 0.9, 0.25):
            ax.plot([cx - 0.9, cx + 0.9], [g, g], [0, 0], color="#dde1e6", lw=0.6)
        # table + cup
        draw_table(ax)
        cup = f["cup"]
        ax.plot([cup[0], cup[0]], [cup[1], cup[1]], [cup[2] - 0.05, cup[2] + 0.05], color=RED, lw=9, solid_capstyle="butt")
        # past footsteps
        for poly_side in ("l", "r"):
            p = f["foot_poly"][poly_side]
            contact = f["feet"][poly_side][2] < 0.005
            ax.add_collection3d(Poly3DCollection([p], facecolor=GREEN if contact else "#cfd5dc",
                                                 edgecolor=GREY, alpha=0.9 if contact else 0.5))
        # CoM and its projection
        c = f["com"]
        ax.plot([c[0], c[0]], [c[1], c[1]], [0, c[2]], color=BLUE, lw=0.8, ls=":")
        ax.scatter([c[0]], [c[1]], [c[2]], color=BLUE, s=40, depthshade=False)
        ax.scatter([f["com_ref"][0]], [f["com_ref"][1]], [0.002], color=BLUE, s=18, marker="x")
        # skeleton
        for j, (a, b) in enumerate(f["skeleton"]):
            col = "#9aa3ad" if j < 8 else (GREY if j < 16 else "#3d444c")   # left side lighter
            lw = 9 if j == len(f["skeleton"]) - 2 else 4.5                 # torso thicker
            ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color=col, lw=lw, solid_capstyle="round")
        head = f["skeleton"][-1][1]
        ax.scatter([head[0]], [head[1]], [head[2]], color=GREY, s=160, depthshade=False)
        for s, h in f["hands_ref"].items():
            ax.scatter([h[0]], [h[1]], [h[2]], color=ORANGE, s=25, marker="o", depthshade=False)
        # push arrow
        if PUSH_T <= f["t"] <= PUSH_T + 0.6 and any("push" in e for _, e in events):
            d = PUSH_DV / np.linalg.norm(PUSH_DV)
            p0 = c - 0.45 * np.array([d[0], d[1], 0.0])
            ax.quiver(p0[0], p0[1], c[2], d[0] * 0.35, d[1] * 0.35, 0, color=RED, lw=3, arrow_length_ratio=0.35)
        # labels
        last = [e for t, e in events if t <= f["t"]]
        status = "FALL" if f["mode"] == "fallen" else f["mode"]
        ax.text2D(0.03, 0.95, title, transform=ax.transAxes, fontsize=11, weight="bold")
        ax.text2D(0.03, 0.90, f"t = {f['t']:5.2f} s   planner: {status}", transform=ax.transAxes, fontsize=9,
                  color=RED if f["mode"] == "fallen" else "black")
        if last:
            ax.text2D(0.03, 0.86, last[-1], transform=ax.transAxes, fontsize=9, color=GREY)
        ax.text2D(0.03, 0.04, "green = foot in contact   blue = CoM / CoM ref   orange = hand target",
                  transform=ax.transAxes, fontsize=7.5, color=GREY)
        return []

    anim = animation.FuncAnimation(fig, draw, frames=len(F), interval=1000 / fps)
    if path_mp4 and shutil.which("ffmpeg"):
        anim.save(path_mp4, writer=animation.FFMpegWriter(fps=fps, bitrate=1800))
    if path_gif:
        # smaller, lower-fps GIF for the README
        fig.set_dpi(60)
        sub = animation.FuncAnimation(fig, lambda i: draw(2 * i), frames=len(F) // 2, interval=2000 / fps)
        sub.save(path_gif, writer=animation.PillowWriter(fps=fps // 2))
    plt.close(fig)


def summary(runs, path):
    """runs: {label: (stack, frames, events)}"""
    fig = plt.figure(figsize=(13, 7.5), dpi=120)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])
    ax = fig.add_subplot(gs[0, :])
    cols = {list(runs)[0]: GREEN, list(runs)[1]: GREY}
    for label, (st, frames, events) in runs.items():
        col = cols[label]
        com = np.array([f["com"][:2] for f in frames])
        ax.plot(com[:, 0], com[:, 1], color=col, lw=2, label=f"{label}: CoM")
        for t, side, xy in st.planner.log:
            if side == "fall":
                ax.plot(xy[0], xy[1], "x", color=RED, ms=14, mew=3)
                ax.annotate("fall", xy, xytext=(8, 8), textcoords="offset points", color=RED, weight="bold")
                continue
            rect = plt.Rectangle((xy[0] - 0.07, xy[1] - 0.05), 0.22, 0.10, fill=False, ec=col, lw=1.2)
            ax.add_patch(rect)
    ax.add_patch(plt.Rectangle((TABLE["x"][0], TABLE["y"][0]), TABLE["x"][1] - TABLE["x"][0],
                               TABLE["y"][1] - TABLE["y"][0], color="#c8b79e", alpha=0.5))
    ax.text(TABLE["x"][0] + 0.03, TABLE["y"][1] - 0.08, "table", fontsize=9)
    first = list(runs.values())[0]
    pf = next(f for f in first[1] if f["t"] >= PUSH_T)
    ax.annotate("", xy=pf["com"][:2] + 0.3 * PUSH_DV / np.linalg.norm(PUSH_DV), xytext=pf["com"][:2],
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=2))
    ax.text(pf["com"][0] + 0.03, pf["com"][1] + 0.18, f"push {PUSH_DV[1]:.1f} m/s", color=RED, fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]"), ax.set_ylabel("y [m]")
    ax.set_title("Top view: footsteps (boxes) and CoM path, same push for both footstep controllers")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)

    label0 = list(runs)[0]
    st, frames, events = runs[label0]
    t = np.array([f["t"] for f in frames])
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.plot(t, [1e3 * np.linalg.norm(f["com"] - f["com_ref"]) for f in frames], color=BLUE, label="CoM")
    ax1.plot(t, [1e3 * max(np.linalg.norm(f["feet"][s] - f["feet_ref"][s]) for s in "lr") for f in frames],
             color=GREY, lw=0.8, label="feet (swing incl.)")
    ax1.plot(t, [1e3 * np.linalg.norm(f["hands"]["r"] - f["hands_ref"]["r"]) if "r" in f["hands_ref"] else np.nan
                 for f in frames], color=ORANGE, label="right hand")
    ax1.set_title(f"WBC tracking error ({label0})", fontsize=10)
    ax1.set_xlabel("t [s]"), ax1.set_ylabel("mm")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    ax2 = fig.add_subplot(gs[1, 1])
    ax2.plot(t, [f["com"][2] for f in frames], color=BLUE, label="CoM height")
    ax2.plot(t, [f["base_pos"][2] for f in frames], color=GREY, label="pelvis height")
    ax2.plot(t, [f["hands"]["r"][2] for f in frames], color=ORANGE, label="right hand height")
    ax2.set_title("Whole-body motion: crouch, reach, lift", fontsize=10)
    ax2.set_xlabel("t [s]"), ax2.set_ylabel("m")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    ax3 = fig.add_subplot(gs[1, 2])
    us = np.array([f["solve_us"] for f in frames])
    ax3.hist(us, bins=60, color=GREEN, alpha=0.85)
    ax3.axvline(np.percentile(us, 99), color=RED, ls="--", lw=1)
    ax3.text(np.percentile(us, 99), ax3.get_ylim()[1] * 0.9, f" p99 {np.percentile(us, 99):.0f} us", color=RED, fontsize=8)
    ax3.set_title("WBC solve time per 200 Hz tick (Python)", fontsize=10)
    ax3.set_xlabel("us")
    ax3.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    runs = {"PPO + DR footstep policy": run("policy"), "analytic DCM stepping": run("dcm")}
    m = {k: metrics(*v) for k, v in runs.items()}
    with open(os.path.join(args.out, "scenario_metrics.json"), "w") as f:
        json.dump(m, f, indent=1)
    for k, v in m.items():
        print(f"{k}: fell={v['fell']} steps={v['footsteps']} CoM rms {v['com_err_rms_mm']:.2f} mm, "
              f"stance slip max {v['stance_slip_max_mm']:.2f} mm, WBC {v['wbc_solve_us_mean']:.0f} us mean")
    summary(runs, os.path.join(args.out, "summary.png"))
    print(f"wrote {args.out}/summary.png")
    if not args.no_video:
        st, frames, events = runs["PPO + DR footstep policy"]
        animate(frames, events, os.path.join(args.out, "demo.gif"), os.path.join(args.out, "demo.mp4"),
                "RL footstep policy + whole-body controller")
        st, frames, events = runs["analytic DCM stepping"]
        animate(frames[: int(6.0 / 0.005)], events, os.path.join(args.out, "demo_dcm_fall.gif"), None,
                "Analytic DCM stepping (same push)")
        print(f"wrote {args.out}/demo.gif, demo.mp4, demo_dcm_fall.gif")


if __name__ == "__main__":
    main()

"""Loco-manipulation scenario: walk to a table, absorb a push, stop, pick up a cup.

    python -m demo.scenario --controller policy      # RL footstep policy (default)
    python -m demo.scenario --controller dcm         # analytic capture-point stepping
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from hlm.stack import LocoManipStack, make_controller

CUP = np.array([2.00, -0.10, 0.80])          # on a 0.75 m table
TABLE = dict(x=(1.88, 2.40), y=(-0.50, 0.30), z=0.75)
PUSH_T, PUSH_DV = 3.0, np.array([0.0, 0.30])  # lateral shove towards the stance side
T_END = 16.5


def run(controller: str = "policy", policy_path: str | None = None, push=True, log_every=1):
    st = LocoManipStack(make_controller(controller, policy_path))
    phase, t_phase = "wait", 0.0
    frames, events = [], []
    holding = False
    cup = CUP.copy()
    n = int(T_END / st.dt)
    for k in range(n):
        t = st.time
        # ------------------------------------------------ behaviour sequencing
        if phase == "wait" and t >= 0.5:
            phase = "walk"
            events.append((t, "walk: cmd vx = 0.35 m/s"))
        if phase == "walk":
            # steer laterally towards the cup's y (simple P-law on the CoM)
            vy = float(np.clip(1.0 * ((cup[1] + 0.10) - st.planner.com[1]), -0.10, 0.10))
            st.set_cmd(0.35, vy)
            if st.planner.com[0] >= cup[0] - 0.52:
                st.set_cmd(0.0, 0.0)
                phase = "stopping"
                events.append((t, "stop at the table"))
        if phase == "stopping" and st.planner.mode == "stand":
            phase, t_phase = "reach", t
            st.set_com_height(st.com_z - 0.07, 1.2)
            st.set_hand_target("r", cup + np.array([-0.03, 0.0, 0.03]), 1.8)
            events.append((t, "reach: crouch + right hand to cup"))
        if phase == "reach" and t - t_phase > 2.3:
            phase, t_phase, holding = "lift", t, True
            base = st.wbc.base_pos
            st.set_com_height(st.com_z + 0.07, 1.5)
            st.set_hand_target("r", np.array([base[0] + 0.32, base[1] - 0.12, 1.10]), 1.6)
            events.append((t, "grasp + lift"))
        if push and abs(t - PUSH_T) < st.dt / 2:
            st.push(PUSH_DV)
            events.append((t, f"push {PUSH_DV.tolist()} m/s"))

        o = st.step()
        if holding:
            cup = o["hands"]["r"] - np.array([-0.03, 0.0, 0.03])
        if k % log_every == 0:
            o = dict(o)
            o["cup"] = cup.copy()
            o["phase"] = phase
            o["skeleton"] = [(a.copy(), b.copy()) for a, b in st.robot.skeleton(st.wbc.kin)]
            o["foot_poly"] = {s: st.robot.foot_polygon(st.wbc.kin, s) for s in "lr"}
            frames.append(o)
        if o["mode"] == "fallen" and not any("FALL" in e[1] for e in events):
            events.append((t, "FALL: capture point out of reach"))
    return st, frames, events


def metrics(st, frames, events):
    com_err = np.array([np.linalg.norm(f["com"] - f["com_ref"]) for f in frames if f["mode"] != "fallen"])
    foot_err = np.array([max(np.linalg.norm(f["feet"][s] - f["feet_ref"][s]) for s in "lr")
                         for f in frames if f["mode"] != "fallen"])
    stance_slip = []
    for f in frames:
        if f["stance"] in ("l", "r"):
            s = f["stance"]
            stance_slip.append(np.linalg.norm(f["feet"][s] - f["feet_ref"][s]))
    hand = [np.linalg.norm(f["hands"]["r"] - f["hands_ref"]["r"]) for f in frames if "r" in f["hands_ref"]]
    us = np.array([f["solve_us"] for f in frames])
    r = st.robot
    viol = max(max(np.max(f["q"] - r.upper), np.max(r.lower - f["q"])) for f in frames)
    return {
        "fell": any(f["mode"] == "fallen" for f in frames),
        "footsteps": len([e for e in st.planner.log if e[1] in "lr"]),
        "com_err_rms_mm": 1e3 * float(np.sqrt(np.mean(com_err ** 2))),
        "com_err_max_mm": 1e3 * float(com_err.max()),
        "foot_err_max_mm": 1e3 * float(foot_err.max()),
        "stance_slip_max_mm": 1e3 * float(max(stance_slip) if stance_slip else 0.0),
        "hand_err_final_mm": 1e3 * float(hand[-1]) if hand else None,
        "joint_limit_violation_rad": float(max(viol, 0.0)),
        "frames_with_locked_joints": int(sum(f["locked"] > 0 for f in frames)),
        "wbc_solve_us_mean": float(us.mean()), "wbc_solve_us_p99": float(np.percentile(us, 99)),
        "events": [(round(t, 2), e) for t, e in events],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", default="policy", choices=["policy", "dcm"])
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args()
    st, frames, events = run(a.controller, push=not a.no_push)
    print(json.dumps(metrics(st, frames, events), indent=1))

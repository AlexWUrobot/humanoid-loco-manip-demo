"""The full real-time stack in one object (used by the demo and the ROS 2 node).

    velocity cmd ─► FootstepPlanner (RL policy / DCM) ─► CoM + foot references ─┐
    hand target  ─► quintic interpolation ─────────────► hand references ───────┤
                                                                                 ▼
                                              WholeBodyController (task priority) ─► q, base pose
"""
from __future__ import annotations

import os

import numpy as np

from .locomotion import FootstepPlanner, quintic
from .policy import DCMController, PolicyController
from .wbc import WBCRefs, WholeBodyController

DEFAULT_POLICY = os.path.join(os.path.dirname(__file__), "..", "policies", "policy_dr.npz")


def make_controller(kind: str = "policy", policy_path: str | None = None):
    if kind == "dcm":
        return DCMController()
    return PolicyController(policy_path or DEFAULT_POLICY)


class LocoManipStack:
    def __init__(self, controller=None, dt: float = 0.005):
        self.dt = dt
        self.wbc = WholeBodyController()
        self.robot = self.wbc.robot
        feet0 = {}
        for s in "lr":
            p = self.wbc.frame_pos(f"{s}_sole").copy()
            p[2] = 0.0
            feet0[s] = p
        com0 = self.wbc.com()
        self.com_z = float(com0[2])
        self.planner = FootstepPlanner(controller or make_controller(), com0[:2], feet0)
        self.hand_traj: dict = {}
        self.com_z_traj = None
        self.time = 0.0
        self.last = None

    # ------------------------------------------------------------------ commands
    def set_cmd(self, vx, vy=0.0):
        self.planner.set_cmd(vx, vy)

    def push(self, dv_xy):
        self.planner.push(dv_xy)

    def set_com_height(self, z: float, duration: float = 1.0):
        """Raise / lower the CoM (e.g. crouch to reach low objects)."""
        f = quintic(np.array([self.com_z]), np.zeros(1), np.array([z]), duration)
        self.com_z_traj = (self.time, f)

    def set_hand_target(self, side: str, pos, duration: float = 1.5):
        """Move a hand to `pos` (world) along a quintic; pos=None releases the task."""
        if pos is None:
            self.hand_traj.pop(side, None)
            return
        start = self.wbc.frame_pos(f"{side}_hand").copy()
        f = quintic(start, np.zeros(3), np.asarray(pos, float), duration)
        self.hand_traj[side] = (self.time, f, np.asarray(pos, float))

    # ------------------------------------------------------------------ tick
    def step(self) -> dict:
        self.time += self.dt
        out = self.planner.update(self.dt)
        com_vz = 0.0
        if self.com_z_traj is not None:
            t0, f = self.com_z_traj
            z, vz = f(self.time - t0)
            self.com_z, com_vz = float(z[0]), float(vz[0])
        hands, hands_vel = {}, {}
        for side, (t0, f, _) in self.hand_traj.items():
            hands[side], hands_vel[side] = f(self.time - t0)
        ref = WBCRefs(
            feet_pos=out.feet, feet_vel=out.feet_vel,
            com=np.array([out.com[0], out.com[1], self.com_z]),
            com_vel=np.array([out.com_vel[0], out.com_vel[1], com_vz]),
            hands=hands, hands_vel=hands_vel)
        if out.mode != "fallen":   # a fallen robot is frozen (and flagged) rather than driven into its limits
            self.wbc.step(ref, self.dt)
        w = self.wbc
        self.last = {
            "t": self.time, "mode": out.mode, "stance": out.stance,
            "com_ref": ref.com, "com": w.com(),
            "feet_ref": {s: out.feet[s].copy() for s in "lr"},
            "feet": {s: w.frame_pos(f"{s}_sole").copy() for s in "lr"},
            "hands_ref": {s: v.copy() for s, v in hands.items()},
            "hands": {s: w.frame_pos(f"{s}_hand").copy() for s in "lr"},
            "q": w.q.copy(), "base_pos": w.base_pos.copy(), "base_R": w.base_R.copy(),
            "solve_us": w.last_solve_us, "locked": w.last_locked,
        }
        return self.last

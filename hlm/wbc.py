"""Task-priority whole-body controller (velocity level).

Strict hierarchy solved by recursive null-space projection
(Siciliano & Slotine 1991) with damped pseudo-inverses for each level and exact
augmented-Jacobian null-space projectors (Baerlocher & Boulic 2004), plus joint-limit
handling by *saturate-and-resolve*: any joint that would leave its range is
locked at the limit and the whole hierarchy is solved again without it.

Default stack used by the demo (highest priority first):
    1. both feet, 6D each     (contact constraints / swing trajectory)
    2. centre of mass, 3D     (balance: tracks the locomotion layer's CoM plan)
    3. pelvis orientation 3D + hand position(s) 3D   (manipulation)
    4. posture, joint space   (regularisation towards the nominal pose)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .robot import NB, Humanoid, Kin, so3_log


@dataclass
class Task:
    name: str
    J: np.ndarray        # (m, nv)
    xdot: np.ndarray     # (m,) desired task velocity (feed-forward + feedback)


@dataclass
class Level:
    tasks: list[Task]
    damping: float = 1e-3

    def stacked(self):
        return np.vstack([t.J for t in self.tasks]), np.concatenate([t.xdot for t in self.tasks])


def damped_pinv(A: np.ndarray, lam: float) -> np.ndarray:
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return (Vt.T * (s / (s * s + lam * lam))) @ U.T


def null_projector(A: np.ndarray, rtol: float = 1e-6) -> np.ndarray:
    """I - A^+ A with rank decided by a relative singular-value threshold."""
    _, s, Vt = np.linalg.svd(A, full_matrices=True)
    r = int(np.sum(s > rtol * max(s[0], 1e-12))) if len(s) else 0
    Vn = Vt[r:]
    return Vn.T @ Vn


def solve_hierarchy(levels: list[Level], nv: int, q: np.ndarray, lower: np.ndarray,
                    upper: np.ndarray, dt: float, max_iters: int = 4):
    """Returns (dq, n_locked). Base DoFs (first NB) are never limited."""
    stacks = [lv.stacked() for lv in levels]
    free = np.ones(nv, bool)
    dq_fixed = np.zeros(nv)
    n_locked = 0
    for _ in range(max_iters):
        f = np.flatnonzero(free)
        dq_f = np.zeros(len(f))
        N = np.eye(len(f))
        J_aug = np.zeros((0, len(f)))
        for k, ((J, xd), lv) in enumerate(zip(stacks, levels)):
            Jf = J[:, f]
            xd = xd - J[:, ~free] @ dq_fixed[~free]
            Jn = Jf @ N
            P = damped_pinv(Jn, lv.damping)
            dq_f = dq_f + P @ (xd - Jf @ dq_f)
            if k < len(levels) - 1:
                # Exact projector onto the null space of ALL higher levels, from
                # the augmented Jacobian with a truncated SVD. Building it
                # recursively from the damped pseudo-inverses leaks lower-level
                # motion into higher levels and goes unstable in closed loop.
                J_aug = np.vstack([J_aug, Jf])
                N = null_projector(J_aug)
        dq = dq_fixed.copy()
        dq[f] = dq_f
        qn = q + dq[NB:] * dt
        hi = (qn > upper + 1e-9) & free[NB:]
        lo = (qn < lower - 1e-9) & free[NB:]
        if not (hi.any() or lo.any()):
            return dq, n_locked
        for mask, lim in ((hi, upper), (lo, lower)):
            j = np.flatnonzero(mask)
            dq_fixed[NB + j] = (lim[j] - q[j]) / dt
            free[NB + j] = False
            n_locked += len(j)
    return dq, n_locked


@dataclass
class WBCRefs:
    """Per-tick references from the locomotion / manipulation layers."""
    feet_pos: dict          # side -> (3,) desired sole position
    feet_vel: dict          # side -> (3,) feed-forward velocity
    com: np.ndarray         # (3,)
    com_vel: np.ndarray     # (3,)
    hands: dict = field(default_factory=dict)      # side -> (3,) target (absent = posture)
    hands_vel: dict = field(default_factory=dict)
    yaw: float = 0.0


@dataclass
class Gains:
    foot: float = 60.0
    com: float = 40.0
    pelvis: float = 20.0
    hand: float = 12.0
    hand_vmax: float = 0.8
    posture: float = 3.0


class WholeBodyController:
    def __init__(self, robot: Humanoid | None = None, gains: Gains | None = None):
        self.robot = robot or Humanoid()
        self.g = gains or Gains()
        self.q = self.robot.q_nominal.copy()
        self.base_pos = self.robot.standing_base(self.q)
        self.base_R = np.eye(3)
        self.kin: Kin = self.robot.fk(self.base_pos, self.base_R, self.q)
        self.last_solve_us = 0.0
        self.last_locked = 0

    # ------------------------------------------------------------------ helpers
    def frame_pos(self, f):
        return self.robot.frame_pos(self.kin, f)

    def com(self):
        return self.robot.com(self.kin)

    # ------------------------------------------------------------------ tasks
    def build_levels(self, ref: WBCRefs) -> list[Level]:
        r, k, g = self.robot, self.kin, self.g
        from .robot import yaw_rot
        R_des = yaw_rot(ref.yaw)

        feet = []
        for side in "lr":
            fr = f"{side}_sole"
            e_p = ref.feet_pos[side] - r.frame_pos(k, fr)
            e_R = so3_log(R_des @ r.frame_rot(k, fr).T)
            xd = np.concatenate([ref.feet_vel[side] + g.foot * e_p, g.foot * e_R])
            feet.append(Task(f"{side}_foot", r.jac_frame(k, fr), xd))

        com_t = Task("com", r.jac_com(k), ref.com_vel + g.com * (ref.com - r.com(k)))

        l3 = [Task("pelvis_rot", r.jac_rot(k, -1), g.pelvis * so3_log(R_des @ k.base_R.T))]
        for side, target in ref.hands.items():
            fr = f"{side}_hand"
            v = ref.hands_vel.get(side, np.zeros(3)) + g.hand * (target - r.frame_pos(k, fr))
            n = np.linalg.norm(v)
            if n > g.hand_vmax:
                v *= g.hand_vmax / n
            l3.append(Task(f"{side}_hand", r.jac_point(k, r.frames[fr][0], r.frame_pos(k, fr)), v))

        Jp = np.zeros((r.n, r.nv))
        Jp[:, NB:] = np.eye(r.n)
        posture = Task("posture", Jp, g.posture * (r.q_nominal - self.q))

        return [Level(feet, 1e-4), Level([com_t], 1e-3), Level(l3, 3e-3), Level([posture], 1e-2)]

    def step(self, ref: WBCRefs, dt: float):
        t0 = time.perf_counter()
        levels = self.build_levels(ref)
        dq, self.last_locked = solve_hierarchy(levels, self.robot.nv, self.q,
                                               self.robot.lower, self.robot.upper, dt)
        self.last_solve_us = (time.perf_counter() - t0) * 1e6
        self.base_pos, self.base_R, self.q = self.robot.integrate(self.base_pos, self.base_R, self.q, dq, dt)
        self.kin = self.robot.fk(self.base_pos, self.base_R, self.q)
        return dq

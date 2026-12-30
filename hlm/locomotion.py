"""Real-time footstep planner: turns a velocity command into CoM and foot
references for the whole-body controller.

Modes
    stand  -- double support, CoM held between the feet
    shift  -- double support, CoM moves over the first stance foot (gait start)
    walk   -- single support; LIPM CoM flow; at every touchdown the footstep
              controller (RL policy or DCM) picks the next step
    settle -- after the final, parallel step: CoM glides back to mid-stance
    fallen -- capture point out of reach at touchdown; everything freezes

The same normalised observation as in training is built here, including the
one-step history, so the exported policy runs unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import lipm


def quintic(p0, v0, pf, T):
    """Min-jerk-like quintic from (p0, v0, a0=0) to (pf, 0, 0). Returns f(t)->(p, v)."""
    p0, v0, pf = (np.asarray(x, float) for x in (p0, v0, pf))
    a3 = (20 * (pf - p0) - 12 * v0 * T) / (2 * T ** 3)
    a4 = (-30 * (pf - p0) + 16 * v0 * T) / (2 * T ** 4)
    a5 = (12 * (pf - p0) - 6 * v0 * T) / (2 * T ** 5)

    def f(t):
        t = min(max(t, 0.0), T)
        return (p0 + v0 * t + a3 * t ** 3 + a4 * t ** 4 + a5 * t ** 5,
                v0 + 3 * a3 * t ** 2 + 4 * a4 * t ** 3 + 5 * a5 * t ** 4)
    return f


@dataclass
class PlannerOutput:
    com: np.ndarray          # (2,) xy
    com_vel: np.ndarray      # (2,)
    feet: dict               # side -> (3,)
    feet_vel: dict           # side -> (3,)
    stance: str | None       # 'l' / 'r' / None (double support)
    mode: str


class FootstepPlanner:
    def __init__(self, controller, com0_xy, feet0: dict, z_c=lipm.Z_NOMINAL,
                 W=lipm.STEP_WIDTH, step_height=0.07):
        self.ctrl = controller
        self.Tc = lipm.time_constant(z_c)
        self.W = W
        self.h = step_height
        self.feet = {k: np.asarray(v, float).copy() for k, v in feet0.items()}
        self.com = np.asarray(com0_xy, float).copy()
        self.com_vel = np.zeros(2)
        self.cmd = np.zeros(2)
        self.mode = "stand"
        self.stance = None
        self.t = 0.0
        self.T = lipm.T_NOMINAL
        self.traj = None
        self.pending_push = np.zeros(2)
        self.zero_cmd_steps = 0
        self.final_step = False
        self.prev_meas = np.zeros(4)
        self.prev_act = np.array(lipm.step_to_action(0.0, W, lipm.T_NOMINAL, np))
        self.log = []   # (time, side, xy) of every touchdown
        self.time = 0.0

    # ------------------------------------------------------------------ commands
    def set_cmd(self, vx, vy=0.0):
        self.cmd = np.array([vx, vy], float)

    def push(self, dv_xy):
        """External push: CoM velocity impulse applied at the next touchdown
        (the footstep controller replans the following step)."""
        self.pending_push = self.pending_push + np.asarray(dv_xy, float)

    # ------------------------------------------------------------------ internals
    def _sign(self):
        return 1.0 if self.stance == "r" else -1.0

    def _swing(self):
        return "l" if self.stance == "r" else "r"

    def _decide(self):
        s = self._sign()
        st = self.feet[self.stance][:2]
        p = self.com - st
        meas = np.array([p[0], s * p[1], self.com_vel[0], s * self.com_vel[1]])
        cmd_n = np.array([self.cmd[0], s * self.cmd[1]])
        moving = np.linalg.norm(self.cmd) > 1e-3
        self.zero_cmd_steps = 0 if moving else self.zero_cmd_steps + 1
        if not moving and self.zero_cmd_steps >= 3 and abs(self.com_vel[0]) < 0.25:
            # final step: land parallel to the stance foot, x at the capture point
            e = np.exp(lipm.T_NOMINAL / self.Tc)
            ux = float(np.clip((meas[0] + self.Tc * meas[2]) * e, *lipm.UX))
            ux, uy, T = ux, self.W, lipm.T_NOMINAL
            self.final_step = True
        else:
            obs = np.concatenate([meas, cmd_n, self.prev_meas, self.prev_act])
            ux, uy, T = self.ctrl(obs)
        self.prev_meas = meas
        self.prev_act = np.array(lipm.step_to_action(ux, uy, T, np))
        sw = self._swing()
        target = np.array([st[0] + ux, st[1] + s * uy, 0.0])
        self.T = T
        self.swing_start = self.feet[sw].copy()
        self.swing_target = target
        self.t = 0.0

    def _touchdown(self):
        sw = self._swing()
        self.feet[sw] = self.swing_target.copy()
        self.log.append((self.time, sw, self.swing_target[:2].copy()))
        self.com_vel = self.com_vel + self.pending_push
        self.pending_push = np.zeros(2)
        if self.final_step:
            self.final_step = False
            self.mode, self.stance, self.t = "settle", None, 0.0
            mid = 0.5 * (self.feet["l"][:2] + self.feet["r"][:2])
            self.traj = quintic(self.com, self.com_vel, mid, 0.8)
            return
        self.stance = sw
        sg = self._sign()
        p = self.com - self.feet[sw][:2]
        if not lipm.capturable(p[0], sg * p[1], self.com_vel[0], sg * self.com_vel[1], self.Tc):
            # The capture point is out of reach of any legal step: report a fall
            # instead of handing the WBC a CoM reference no leg can support.
            self.mode = "fallen"
            self.log.append((self.time, "fall", self.com.copy()))
            return
        self._decide()

    # ------------------------------------------------------------------ main update
    def update(self, dt) -> PlannerOutput:
        self.time += dt
        zero3 = np.zeros(3)
        feet_vel = {"l": zero3, "r": zero3}

        if self.mode == "stand":
            self.com_vel = np.zeros(2)
            if np.linalg.norm(self.cmd) > 1e-3:
                self.stance = "r" if self.cmd[1] >= 0 else "l"
                e = np.exp(lipm.T_NOMINAL / self.Tc)
                y0 = self.W / (e + 1.0)  # lateral offset that makes the first step a nominal one
                target = self.feet[self.stance][:2] + np.array([0.0, self._sign() * y0])
                self.traj = quintic(self.com, np.zeros(2), target, 0.6)
                self.mode, self.t = "shift", 0.0
                self.zero_cmd_steps = 0

        elif self.mode in ("shift", "settle"):
            self.t += dt
            self.com, self.com_vel = self.traj(self.t)
            if self.t >= 0.6 - 1e-9 and self.mode == "shift":
                self.mode = "walk"
                self.com_vel = np.zeros(2)
                self._decide()
            elif self.t >= 0.8 - 1e-9 and self.mode == "settle":
                self.mode, self.com_vel = "stand", np.zeros(2)

        elif self.mode == "walk":
            st = self.feet[self.stance][:2]
            p = self.com - st
            px, py, vx, vy = lipm.propagate(p[0], p[1], self.com_vel[0], self.com_vel[1], dt, self.Tc, np)
            self.com = st + np.array([px, py])
            self.com_vel = np.array([vx, vy])
            self.t += dt
            if max(abs(px), abs(py)) > 0.30:
                # CoM left the reach of the stance leg mid-step
                self.mode = "fallen"
                self.log.append((self.time, "fall", self.com.copy()))
            elif self.t >= self.T:
                self._touchdown()
            if self.mode == "fallen":
                return PlannerOutput(self.com.copy(), np.zeros(2), dict(self.feet),
                                     feet_vel, self.stance, self.mode)
            if self.mode == "walk":
                sw = self._swing()
                s = min(self.t / self.T, 1.0)
                ds = 1.0 / self.T
                # cycloid profile: zero velocity at lift-off and touchdown
                blend = s - np.sin(2 * np.pi * s) / (2 * np.pi)
                dblend = (1 - np.cos(2 * np.pi * s)) * ds
                d = self.swing_target - self.swing_start
                pos = self.swing_start + d * blend
                vel = d * dblend
                pos[2] = self.h * 0.5 * (1 - np.cos(2 * np.pi * s))
                vel[2] = self.h * np.pi * np.sin(2 * np.pi * s) * ds
                feet = dict(self.feet)
                feet[sw] = pos
                feet_vel = dict(feet_vel)
                feet_vel[sw] = vel
                return PlannerOutput(self.com.copy(), self.com_vel.copy(), feet, feet_vel, self.stance, self.mode)

        return PlannerOutput(self.com.copy(), self.com_vel.copy(), dict(self.feet), feet_vel, None, self.mode)

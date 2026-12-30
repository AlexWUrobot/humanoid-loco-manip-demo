"""GPU-parallel humanoid footstep environment (Isaac-Lab-style vectorised env).

One env step == one footstep. All N environments live in torch tensors on the
same device; resets are masked, never per-env Python loops.

Observation (13, normalised stance frame, see hlm/lipm.py):
    [p_x, p_y, v_x, v_y, cmd_vx, cmd_vy]   CoM pos/vel relative to stance foot
    + previous step's measured [p, v] (4) and action (3)   -- one step of
    history lets the policy infer CoM height and latency (implicit system ID)
Action (3, in [-1, 1]):
    footstep offset (u_x, u_y) and step duration T

Physics per step: LIPM flow for T + actuation delay, foot-placement error at
touchdown, the stance switch, then (sometimes) an external push that the next
footstep has to absorb.

Domain randomisation (`dr=True`) samples, per episode:
    CoM height, actuation delay, foot-placement noise, observation noise.
A `PlantParams` with fixed values models a specific "real" robot for
sim-to-real evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from hlm import lipm


@dataclass
class PlantParams:
    """Ranges (lo, hi) sampled uniformly per episode. lo == hi -> fixed."""
    z_c: tuple = (lipm.Z_NOMINAL, lipm.Z_NOMINAL)
    delay: tuple = (0.0, 0.0)           # s, added to the commanded step time
    foot_noise: tuple = (0.0, 0.0)      # m, std of touchdown placement error
    obs_noise_p: float = 0.0            # m
    obs_noise_v: float = 0.0            # m/s
    push_prob: float = 0.10             # per step
    push_max: float = 0.50              # m/s CoM velocity impulse (sampled in [0.3, 1] x max)


NOMINAL = PlantParams()
DOMAIN_RAND = PlantParams(z_c=(0.68, 0.92), delay=(0.0, 0.06), foot_noise=(0.0, 0.015),
                          obs_noise_p=0.005, obs_noise_v=0.02)
# The robot we deploy on: shorter effective pendulum, 45 ms of actuation /
# communication latency, imperfect foot placement, noisy state estimate.
REAL = PlantParams(z_c=(0.74, 0.74), delay=(0.04, 0.04), foot_noise=(0.01, 0.01),
                   obs_noise_p=0.005, obs_noise_v=0.02)

OBS_DIM, ACT_DIM = 13, 3
EPISODE_STEPS = 40


class SteppingEnv:
    def __init__(self, num_envs: int, device="cuda", params: PlantParams = NOMINAL,
                 cmd_range=((-0.2, 0.7), (-0.10, 0.10)), seed: int = 0,
                 episode_steps: int = EPISODE_STEPS):
        self.n = num_envs
        self.dev = torch.device(device)
        self.P = params
        self.cmd_range = cmd_range
        self.episode_steps = episode_steps
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        z = lambda: torch.zeros(num_envs, device=self.dev)  # noqa: E731
        self.px, self.py, self.vx, self.vy = z(), z(), z(), z()
        self.cmdx, self.cmdy = z(), z()
        self.Tc, self.delay, self.fnoise = z(), z(), z()
        self.t = torch.zeros(num_envs, dtype=torch.long, device=self.dev)
        self.meas = torch.zeros(num_envs, 4, device=self.dev)       # last measured p, v
        self.prev_meas = torch.zeros(num_envs, 4, device=self.dev)
        self.prev_act = torch.zeros(num_envs, 3, device=self.dev)
        self.reset_idx(torch.ones(num_envs, dtype=torch.bool, device=self.dev))

    # ------------------------------------------------------------------ sampling
    def _u(self, lo, hi, m):
        return lo + (hi - lo) * torch.rand(int(m), device=self.dev, generator=self.gen)

    def _n(self, std, m):
        return std * torch.randn(int(m), device=self.dev, generator=self.gen)

    def reset_idx(self, mask: torch.Tensor):
        m = int(mask.sum())
        if m == 0:
            return
        P = self.P
        self.Tc[mask] = lipm.time_constant(self._u(*P.z_c, m))
        self.delay[mask] = self._u(*P.delay, m)
        self.fnoise[mask] = self._u(*P.foot_noise, m)
        (cxl, cxh), (cyl, cyh) = self.cmd_range
        cx, cy = self._u(cxl, cxh, m), self._u(cyl, cyh, m)
        still = torch.rand(m, device=self.dev, generator=self.gen) < 0.15
        self.cmdx[mask] = torch.where(still, 0.0, cx)
        self.cmdy[mask] = torch.where(still, 0.0, cy)
        # 25 %: start from rest after the double-support weight shift,
        # otherwise a random mid-gait state. Mid-gait states are sampled in
        # (CoM, DCM) coordinates so every initial state is recoverable.
        rest = torch.rand(m, device=self.dev, generator=self.gen) < 0.25
        Tc = self.Tc[mask]
        px, py = self._u(-0.08, 0.04, m), self._u(0.02, 0.12, m)
        xix, xiy = self._u(-0.04, 0.12, m), self._u(0.0, 0.07, m)
        self.px[mask] = torch.where(rest, 0.0, px)
        self.py[mask] = torch.where(rest, self._u(0.02, 0.06, m), py)
        self.vx[mask] = torch.where(rest, 0.0, (xix - px) / Tc)
        self.vy[mask] = torch.where(rest, 0.0, (xiy - py) / Tc)
        self.t[mask] = 0
        st = torch.stack([self.px[mask], self.py[mask], self.vx[mask], self.vy[mask]], 1)
        self.prev_meas[mask] = st
        a0 = lipm.step_to_action(0.0, lipm.STEP_WIDTH, lipm.T_NOMINAL, torch)
        self.prev_act[mask] = torch.tensor(a0, device=self.dev)

    # ------------------------------------------------------------------ API
    def obs_raw(self) -> torch.Tensor:
        """Noisy observation. Re-sampling the noise is what a new estimate does,
        and the measurement the decision is based on is kept for the history."""
        n, P = self.n, self.P
        self.meas = torch.stack([
            self.px + self._n(P.obs_noise_p, n), self.py + self._n(P.obs_noise_p, n),
            self.vx + self._n(P.obs_noise_v, n), self.vy + self._n(P.obs_noise_v, n)], dim=1)
        return torch.cat([self.meas, torch.stack([self.cmdx, self.cmdy], 1),
                          self.prev_meas, self.prev_act], dim=1)

    def step_footstep(self, ux, uy, T):
        """Advance all envs one footstep. Returns (reward, fell, timeout, info)."""
        n, P, xp = self.n, self.P, torch
        ux, uy, T = lipm.clip_step(ux, uy, T, xp)
        self.prev_meas = self.meas.clone()
        self.prev_act = torch.stack(lipm.step_to_action(ux, uy, T, xp), 1)
        T_act = T + self.delay
        px0, py0 = self.px, self.py
        px, py, vx, vy = lipm.propagate(self.px, self.py, self.vx, self.vy, T_act, self.Tc, xp)
        # average CoM velocity over the step (tracked quantity)
        avx, avy = (px - px0) / T_act, (py - py0) / T_act
        # touchdown with placement error, switch stance and mirror y
        fx = ux + self._n(1.0, n) * self.fnoise
        fy = uy + self._n(1.0, n) * self.fnoise
        self.px, self.py = px - fx, -(py - fy)
        self.vx, self.vy = vx, -vy
        self.cmdy = -self.cmdy
        self.t += 1
        fell = ~lipm.capturable(self.px, self.py, self.vx, self.vy, self.Tc)

        # External push, applied at touchdown so the *next* footstep can react
        # (models a controller that re-plans the swing foot once the estimator
        # sees the disturbance). Judged by the capture test after that step.
        pushed = torch.rand(n, device=self.dev, generator=self.gen) < P.push_prob
        ang = 2 * torch.pi * torch.rand(n, device=self.dev, generator=self.gen)
        mag = torch.where(pushed, self._u(0.3 * P.push_max, P.push_max, n), 0.0)
        self.vx = self.vx + mag * torch.cos(ang)
        self.vy = self.vy + mag * torch.sin(ang)

        track = torch.exp(-((avx - self.cmdx) ** 2 + (avy + self.cmdy) ** 2) / 0.01)
        rew = (2.0 * track + 0.5
               - 2.0 * (uy - lipm.STEP_WIDTH) ** 2
               - 0.5 * (T - lipm.T_NOMINAL) ** 2
               - 10.0 * fell.float())
        timeout = (self.t >= self.episode_steps) & ~fell
        info = {"track": track, "vel_err": torch.hypot(avx - self.cmdx, avy + self.cmdy),
                "pushed": pushed}
        return rew, fell, timeout, info

    def step(self, action: torch.Tensor):
        ux, uy, T = lipm.action_to_step(action[:, 0], action[:, 1], action[:, 2], torch)
        rew, fell, timeout, info = self.step_footstep(ux, uy, T)
        # terminal observation is needed to bootstrap timeouts
        info["terminal_obs"] = self.obs_raw()
        self.reset_idx(fell | timeout)
        return self.obs_raw(), rew, fell, timeout, info


def dcm_controller(obs: torch.Tensor, z_c: float = lipm.Z_NOMINAL, delay: float = 0.0):
    """Model-based baseline on a batch of raw observations (uses NOMINAL z_c)."""
    Tc = lipm.time_constant(z_c)
    return lipm.dcm_footstep(obs[:, 0], obs[:, 1], obs[:, 2], obs[:, 3], obs[:, 4], obs[:, 5],
                             Tc, torch, delay=delay)

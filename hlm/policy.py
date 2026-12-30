"""Footstep controllers for deployment (numpy only -- no torch on the robot).

The trained actor is exported by rl/ppo.py to a small .npz (weights + input
scaling); inference is a handful of matrix-vector products, ~10 us per call.
"""
from __future__ import annotations

import numpy as np

from . import lipm


class MLPPolicy:
    def __init__(self, path: str):
        d = np.load(path)
        n = len([k for k in d.files if k.startswith("W")])
        self.W = [d[f"W{i}"] for i in range(n)]
        self.b = [d[f"b{i}"] for i in range(n)]
        self.obs_scale = d["obs_scale"]
        self.obs_dim = self.W[0].shape[1]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, float) / self.obs_scale
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = W @ x + b
            if i < len(self.W) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))  # ELU
        return x


class PolicyController:
    """obs (13,) in the normalised stance frame -> footstep (ux, uy, T)."""
    name = "PPO + domain randomisation"

    def __init__(self, path: str):
        self.net = MLPPolicy(path)

    def __call__(self, obs):
        a = self.net(obs)
        return tuple(float(v) for v in lipm.action_to_step(a[0], a[1], a[2], np))


class DCMController:
    name = "DCM (analytic)"

    def __init__(self, z_c: float = lipm.Z_NOMINAL, delay: float = 0.0):
        self.Tc = lipm.time_constant(z_c)
        self.delay = delay

    def __call__(self, obs):
        ux, uy, T = lipm.dcm_footstep(*obs[:6], self.Tc, np, delay=self.delay)
        return tuple(float(v) for v in lipm.clip_step(ux, uy, T, np))

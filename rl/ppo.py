"""Minimal PPO for vectorised GPU environments (single file, ~150 lines).

Same structure as rsl_rl / Isaac Lab's default trainer: fixed-length rollouts
from all envs, GAE(lambda), clipped surrogate, value clipping, adaptive LR on
the KL. Timeouts are bootstrapped with V(terminal_obs) so truncation is not
mistaken for failure.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

# Observation scaling baked into the network (and exported with it)
OBS_SCALE = torch.tensor([0.1, 0.1, 0.5, 0.5, 0.5, 0.1,   # current state + command
                          0.1, 0.1, 0.5, 0.5, 1.0, 1.0, 1.0])  # previous state + action


def mlp(i, o, h=(128, 128)):
    layers, d = [], i
    for w in h:
        layers += [nn.Linear(d, w), nn.ELU()]
        d = w
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(128, 128), init_std=0.5):
        super().__init__()
        self.register_buffer("obs_scale", OBS_SCALE.clone())
        self.actor = mlp(obs_dim, act_dim, hidden)
        self.critic = mlp(obs_dim, 1, hidden)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(np.log(init_std))))
        nn.init.uniform_(self.actor[-1].weight, -1e-3, 1e-3)
        nn.init.zeros_(self.actor[-1].bias)

    def _x(self, obs):
        return obs / self.obs_scale

    def act_mean(self, obs):
        return self.actor(self._x(obs))

    def dist(self, obs):
        return torch.distributions.Normal(self.act_mean(obs), self.log_std.exp())

    def value(self, obs):
        return self.critic(self._x(obs)).squeeze(-1)

    def export_npz(self, path, meta: dict | None = None):
        """Actor weights for numpy-only deployment (ROS 2 node, WBC demo)."""
        lin = [m for m in self.actor if isinstance(m, nn.Linear)]
        arrs = {f"W{i}": m.weight.detach().cpu().numpy() for i, m in enumerate(lin)}
        arrs.update({f"b{i}": m.bias.detach().cpu().numpy() for i, m in enumerate(lin)})
        arrs["obs_scale"] = self.obs_scale.cpu().numpy()
        for k, v in (meta or {}).items():
            arrs[f"meta_{k}"] = np.array(v)
        np.savez(path, **arrs)


@dataclass
class PPOConfig:
    steps_per_env: int = 24
    epochs: int = 5
    minibatches: int = 4
    gamma: float = 0.98
    lam: float = 0.95
    clip: float = 0.2
    lr: float = 1e-3
    value_coef: float = 1.0
    entropy_coef: float = 0.002
    max_grad_norm: float = 1.0
    desired_kl: float = 0.01


class PPO:
    def __init__(self, env, cfg: PPOConfig | None = None, hidden=(128, 128)):
        self.env, self.cfg = env, cfg or PPOConfig()
        self.dev = env.dev
        from .env import ACT_DIM, OBS_DIM
        self.ac = ActorCritic(OBS_DIM, ACT_DIM, hidden).to(self.dev)
        self.opt = torch.optim.Adam(self.ac.parameters(), lr=self.cfg.lr)
        self.lr = self.cfg.lr

    @torch.no_grad()
    def rollout(self, obs):
        c, env, n = self.cfg, self.env, self.env.n
        T = c.steps_per_env
        buf = {k: torch.zeros(T, n, *s, device=self.dev) for k, s in
               (("obs", (obs.shape[1],)), ("act", (3,)), ("logp", ()), ("rew", ()), ("done", ()), ("val", ()))}
        stats = {"ret": [], "falls": 0.0, "episodes": 0.0, "vel_err": []}
        for t in range(T):
            d = self.ac.dist(obs)
            a = d.sample()
            buf["obs"][t], buf["act"][t] = obs, a
            buf["logp"][t] = d.log_prob(a).sum(-1)
            buf["val"][t] = self.ac.value(obs)
            nobs, r, fell, timeout, info = env.step(a)
            r = r + c.gamma * self.ac.value(info["terminal_obs"]) * timeout.float()
            buf["rew"][t], buf["done"][t] = r, (fell | timeout).float()
            stats["falls"] += fell.sum().item()
            stats["episodes"] += (fell | timeout).sum().item()
            stats["vel_err"].append(info["vel_err"][~fell].mean().item())
            stats["ret"].append(r.mean().item())
            obs = nobs
        last_v = self.ac.value(obs)
        adv = torch.zeros_like(buf["rew"])
        gae = torch.zeros(n, device=self.dev)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else buf["val"][t + 1]
            nd = 1.0 - buf["done"][t]
            delta = buf["rew"][t] + c.gamma * nv * nd - buf["val"][t]
            gae = delta + c.gamma * c.lam * nd * gae
            adv[t] = gae
        buf["adv"], buf["ret"] = adv, adv + buf["val"]
        return obs, buf, stats

    def update(self, buf):
        c = self.cfg
        N = buf["obs"].shape[0] * buf["obs"].shape[1]
        flat = {k: v.reshape(N, *v.shape[2:]) for k, v in buf.items()}
        adv = (flat["adv"] - flat["adv"].mean()) / (flat["adv"].std() + 1e-8)
        mb = N // c.minibatches
        kl_mean = 0.0
        for _ in range(c.epochs):
            perm = torch.randperm(N, device=self.dev)
            for i in range(c.minibatches):
                idx = perm[i * mb:(i + 1) * mb]
                d = self.ac.dist(flat["obs"][idx])
                logp = d.log_prob(flat["act"][idx]).sum(-1)
                ratio = (logp - flat["logp"][idx]).exp()
                a = adv[idx]
                pg = -torch.min(ratio * a, ratio.clamp(1 - c.clip, 1 + c.clip) * a).mean()
                v = self.ac.value(flat["obs"][idx])
                v_old = flat["val"][idx]
                v_clip = v_old + (v - v_old).clamp(-c.clip, c.clip)
                ret = flat["ret"][idx]
                vl = torch.max((v - ret) ** 2, (v_clip - ret) ** 2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pg + c.value_coef * vl - c.entropy_coef * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), c.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    kl = (flat["logp"][idx] - logp).mean().item()
                    kl_mean += kl / (c.epochs * c.minibatches)
                    if kl > 2 * c.desired_kl:
                        self.lr = max(1e-5, self.lr / 1.5)
                    elif kl < 0.5 * c.desired_kl:
                        self.lr = min(1e-2, self.lr * 1.5)
                    for g in self.opt.param_groups:
                        g["lr"] = self.lr
        return {"kl": kl_mean, "std": self.ac.log_std.exp().mean().item()}

    def train(self, iters: int, log=print):
        obs = self.env.obs_raw()
        hist = []
        t0 = time.time()
        for it in range(iters):
            obs, buf, st = self.rollout(obs)
            upd = self.update(buf)
            fall = st["falls"] / max(st["episodes"], 1.0)
            row = {"iter": it, "reward": float(np.mean(st["ret"])), "fall_rate": fall,
                   "vel_err": float(np.mean(st["vel_err"])), "time": time.time() - t0,
                   "samples": (it + 1) * self.cfg.steps_per_env * self.env.n, **upd}
            hist.append(row)
            if it % 20 == 0 or it == iters - 1:
                log(f"it {it:4d} | reward {row['reward']:6.3f} | episode fall rate {fall:5.3f} | "
                    f"vel err {row['vel_err']:.3f} m/s | std {upd['std']:.3f} | {row['time']:.1f}s")
        return hist

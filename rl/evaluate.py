"""Sim-to-real evaluation of footstep controllers.

Every controller is run on the same plants with the same random streams:
    nominal  -- the simulator the no-DR policy was trained on
    real     -- the deployment robot (shorter pendulum, 40 ms latency, noise)
and on two sweeps that walk from sim to real along one axis at a time
(actuation latency, CoM-height error).

    python -m rl.evaluate --policies policies --out outputs
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace

import numpy as np
import torch

from hlm import lipm
from .env import NOMINAL, REAL, SteppingEnv, dcm_controller
from .ppo import ActorCritic
from .env import ACT_DIM, OBS_DIM


def load_policy(path, device):
    ac = ActorCritic(OBS_DIM, ACT_DIM).to(device)
    ac.load_state_dict(torch.load(path, map_location=device))
    ac.eval()

    @torch.no_grad()
    def ctrl(obs):
        a = ac.act_mean(obs)
        return lipm.action_to_step(a[:, 0], a[:, 1], a[:, 2], torch)
    return ctrl


@torch.no_grad()
def evaluate(ctrl, params, device, envs=8192, steps=200, seed=123):
    """Falls per 100 footsteps and velocity-tracking error (m/s)."""
    e = SteppingEnv(envs, device, params, seed=seed)
    o = e.obs_raw()
    falls, err = 0.0, []
    for _ in range(steps):
        ux, uy, T = ctrl(o)
        _, fell, timeout, info = e.step_footstep(ux, uy, T)
        e.reset_idx(fell | timeout)
        o = e.obs_raw()
        falls += fell.sum().item()
        err.append(info["vel_err"][~fell].mean().item())
    return {"falls_per_100": 100.0 * falls / (envs * steps), "vel_err": float(np.mean(err))}


def controllers(policy_dir, device):
    c = {"DCM (analytic, nominal model)": dcm_controller,
         "DCM + 40 ms latency compensation": lambda o: dcm_controller(o, delay=0.04)}
    for name, label in (("nodr", "PPO, no domain randomisation"), ("dr", "PPO + domain randomisation")):
        p = os.path.join(policy_dir, f"policy_{name}.pt")
        if os.path.exists(p):
            c[label] = load_policy(p, device)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", default="policies")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--envs", type=int, default=8192)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ctrls = controllers(args.policies, args.device)

    results = {"table": {}, "sweep_delay": {}, "sweep_zc": {}}
    print(f"\n{'controller':36s} | {'nominal sim':>22s} | {'real robot':>22s}")
    print(f"{'':36s} | {'falls/100 · vel err':>22s} | {'falls/100 · vel err':>22s}")
    for name, c in ctrls.items():
        r = {plant: evaluate(c, P, args.device, args.envs) for plant, P in (("nominal", NOMINAL), ("real", REAL))}
        results["table"][name] = r
        f = lambda d: f"{d['falls_per_100']:6.2f} · {d['vel_err']:.3f} m/s"  # noqa: E731
        print(f"{name:36s} | {f(r['nominal']):>22s} | {f(r['real']):>22s}")

    delays = np.linspace(0.0, 0.08, 9)
    zcs = np.linspace(0.62, 1.00, 9)
    for name, c in ctrls.items():
        results["sweep_delay"][name] = [evaluate(c, replace(NOMINAL, delay=(d, d)), args.device, 4096, 120)["falls_per_100"] for d in delays]
        results["sweep_zc"][name] = [evaluate(c, replace(NOMINAL, z_c=(z, z)), args.device, 4096, 120)["falls_per_100"] for z in zcs]
    results["delays"], results["zcs"] = delays.tolist(), zcs.tolist()
    with open(os.path.join(args.out, "sim2real.json"), "w") as f:
        json.dump(results, f, indent=1)
    plot(results, os.path.join(args.out, "sim2real.png"))
    print(f"\nwrote {args.out}/sim2real.json and sim2real.png")


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#8a8f98", "#4f7cac", "#e07b39", "#76b900"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), dpi=130)
    for ax, key, xs, xl, mark in ((axs[0], "sweep_delay", np.array(res["delays"]) * 1000, "actuation latency [ms]", 40),
                                  (axs[1], "sweep_zc", res["zcs"], "true CoM height [m] (model assumes 0.80)", 0.74)):
        for (name, ys), col in zip(res[key].items(), colors):
            ax.plot(xs, ys, "o-", color=col, label=name, lw=2, ms=4)
        ax.axvline(mark, color="k", ls=":", lw=1)
        ax.text(mark, ax.get_ylim()[1] * 0.95, " real robot", va="top", fontsize=8)
        ax.set_xlabel(xl)
        ax.set_ylabel("falls per 100 footsteps")
        ax.grid(alpha=0.3)
    axs[0].set_title("Sim-to-real sweep: latency (pushes on, no noise)")
    axs[1].set_title("Sim-to-real sweep: model error (pushes on, no noise)")
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)


if __name__ == "__main__":
    main()

"""Profiling & benchmarking: where the time goes, and what each optimisation buys.

1. RL environment throughput (env-steps/s vs number of parallel envs)
       numpy (CPU)  |  torch CPU  |  torch CUDA  |  fused CUDA kernel  |  C++ 1 thread
   The last two come from cuda/build/lipm_env_bench --csv outputs/bench_cuda.csv.
2. Real-time control latency per tick
       footstep policy inference (numpy), WBC tick in Python, C++ (SVD), C++ (Cholesky/QR)
   The C++ numbers come from cpp/build/bench_wbc --csv outputs/bench_wbc_cpp.csv.

    python -m benchmarks.bench --out outputs
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from hlm import lipm
from hlm.policy import PolicyController
from hlm.stack import DEFAULT_POLICY, LocoManipStack, make_controller
from rl.env import DOMAIN_RAND, SteppingEnv, dcm_controller


# --------------------------------------------------------------------------- numpy env
class NumpyEnv:
    """Same physics as rl/env.py, plain numpy (the 'before' of GPU vectorisation)."""

    def __init__(self, n, seed=0):
        self.rng = np.random.default_rng(seed)
        r = self.rng
        self.px, self.py = r.uniform(-0.05, 0.05, n), r.uniform(0.02, 0.1, n)
        self.vx, self.vy = r.uniform(0, 0.4, n), r.uniform(-0.3, 0, n)
        self.cmdx, self.cmdy = r.uniform(0, 0.6, n), r.uniform(-0.1, 0.1, n)
        self.Tc = np.sqrt(r.uniform(0.7, 0.9, n) / 9.81)
        self.delay = r.uniform(0, 0.05, n)
        self.n = n

    def step(self):
        n, r = self.n, self.rng
        ux, uy, T = lipm.dcm_footstep(self.px, self.py, self.vx, self.vy, self.cmdx, self.cmdy,
                                      lipm.time_constant(0.8), np)
        ux, uy, T = lipm.clip_step(ux, uy, T, np)
        Ta = T + self.delay
        px, py, vx, vy = lipm.propagate(self.px, self.py, self.vx, self.vy, Ta, self.Tc, np)
        fx, fy = ux + 0.01 * r.standard_normal(n), uy + 0.01 * r.standard_normal(n)
        self.px, self.py, self.vx, self.vy = px - fx, -(py - fy), vx, -vy
        self.cmdy = -self.cmdy
        fell = ~lipm.capturable(self.px, self.py, self.vx, self.vy, self.Tc)
        push = r.random(n) < 0.1
        ang = r.uniform(0, 2 * np.pi, n)
        mag = np.where(push, r.uniform(0.15, 0.5, n), 0.0)
        self.vx, self.vy = self.vx + mag * np.cos(ang), self.vy + mag * np.sin(ang)
        self.px[fell], self.py[fell], self.vx[fell], self.vy[fell] = 0.0, 0.04, 0.0, 0.0


def time_it(fn, min_time=0.6, warmup=3, sync=None):
    for _ in range(warmup):
        fn()
    if sync:
        sync()
    k, t0 = 0, time.perf_counter()
    while True:
        fn()
        k += 1
        if sync:
            sync()
        dt = time.perf_counter() - t0
        if dt > min_time and k >= 5:
            return dt / k


def bench_envs():
    rows = []
    sizes = [2 ** p for p in range(10, 23, 2)]
    for n in sizes:
        if n <= 2 ** 20:
            e = NumpyEnv(n)
            rows.append(("numpy_cpu", n, n / time_it(e.step)))
        for dev in (["cpu"] if n <= 2 ** 20 else []) + (["cuda"] if torch.cuda.is_available() else []):
            env = SteppingEnv(n, dev, DOMAIN_RAND)
            o = env.obs_raw()

            def step(env=env):
                ux, uy, T = dcm_controller(env.obs_raw())
                _, f, to, _ = env.step_footstep(ux, uy, T)
                env.reset_idx(f | to)
            sync = torch.cuda.synchronize if dev == "cuda" else None
            rows.append((f"torch_{dev}", n, n / time_it(step, sync=sync)))
        print("  envs %8d  " % n + "  ".join(f"{r[0]}={r[2]:.2e}" for r in rows if r[1] == n))
    return rows


def bench_latency():
    out = {}
    pol = PolicyController(DEFAULT_POLICY)
    obs = np.zeros(13)
    obs[1], obs[4] = 0.05, 0.3
    out["policy_inference_numpy"] = 1e6 * time_it(lambda: pol(obs), min_time=0.5)
    st = LocoManipStack(make_controller("policy"))
    st.set_cmd(0.35)
    us = []
    for k in range(1600):
        t0 = time.perf_counter()
        st.step()
        us.append((time.perf_counter() - t0) * 1e6)
    us = np.array(us[200:])
    out["python_full_tick_mean"] = float(us.mean())
    out["python_full_tick_p99"] = float(np.percentile(us, 99))
    print(f"  policy inference (numpy): {out['policy_inference_numpy']:.1f} us | "
          f"Python stack tick (planner + WBC + FK): mean {us.mean():.0f} us, p99 {np.percentile(us, 99):.0f} us")
    return out


def plot(env_rows, lat, cuda_csv, cpp_csv, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    series = {}
    for impl, n, sps in env_rows:
        series.setdefault(impl, []).append((n, sps))
    if os.path.exists(cuda_csv):
        with open(cuda_csv) as f:
            for r in csv.DictReader(f):
                series.setdefault(r["impl"], []).append((int(r["num_envs"]), float(r["steps_per_sec"])))
    style = {"numpy_cpu": ("numpy (CPU)", "#8a8f98"), "torch_cpu": ("torch CPU", "#4f7cac"),
             "torch_cuda": ("torch CUDA", "#e07b39"), "cuda_kernel": ("fused CUDA kernel", "#76b900"),
             "cpp_single_thread": ("C++ 1 thread", "#333333")}
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.3), dpi=130, gridspec_kw={"width_ratios": [1.25, 1]})
    for k, (lab, col) in style.items():
        if k in series:
            xs, ys = zip(*sorted(series[k]))
            a.loglog(xs, ys, "o-", label=lab, color=col, lw=2, ms=4)
    a.set_xlabel("parallel environments")
    a.set_ylabel("env steps / s (footsteps)")
    a.set_title("RL environment throughput (DCM actions in the loop)")
    a.grid(alpha=0.3, which="both")
    a.legend(fontsize=8)

    bars = [("policy\ninference\n(numpy)", lat["policy_inference_numpy"], "#4f7cac"),
            ("full tick\nPython", lat["python_full_tick_mean"], "#8a8f98")]
    if os.path.exists(cpp_csv):
        with open(cpp_csv) as f:
            for r in csv.DictReader(f):
                lab = "WBC tick\nC++ (SVD)" if "svd" in r["impl"] else "WBC tick\nC++ (Chol./QR)"
                bars.append((lab, float(r["mean_us"]), "#e07b39" if "svd" in r["impl"] else "#76b900"))
    labs, vals, cols = zip(*bars)
    b.bar(labs, vals, color=cols)
    for i, v in enumerate(vals):
        b.text(i, v * 1.15, f"{v:.0f} us" if v >= 10 else f"{v:.1f} us", ha="center", fontsize=8)
    b.set_yscale("log")
    b.axhline(1000, color="#d64545", ls="--", lw=1)
    b.text(len(vals) - 0.5, 1100, "1 kHz budget", color="#d64545", fontsize=8, ha="right")
    b.axhline(5000, color="#d64545", ls=":", lw=1)
    b.text(len(vals) - 0.5, 5500, "200 Hz budget", color="#d64545", fontsize=8, ha="right")
    b.set_ylabel("microseconds per tick (mean)")
    b.set_title("Real-time control latency")
    b.set_ylim(1, 20000)
    b.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    print("environment throughput:")
    rows = bench_envs()
    print("latency:")
    lat = bench_latency()
    with open(os.path.join(args.out, "bench_python.json"), "w") as f:
        json.dump({"env": rows, "latency_us": lat,
                   "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}, f, indent=1)
    plot(rows, lat, os.path.join(args.out, "bench_cuda.csv"), os.path.join(args.out, "bench_wbc_cpp.csv"),
         os.path.join(args.out, "benchmarks.png"))
    print(f"wrote {args.out}/benchmarks.png")


if __name__ == "__main__":
    main()

"""Train footstep policies with and without domain randomisation.

    python -m rl.train                     # both policies, GPU if available
    python -m rl.train --only dr --iters 400 --envs 16384
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import torch

from .env import DOMAIN_RAND, NOMINAL, SteppingEnv
from .ppo import PPO

VARIANTS = {"dr": DOMAIN_RAND, "nodr": NOMINAL}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(VARIANTS), default=None)
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--envs", type=int, default=8192)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="policies")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)

    for name in ([args.only] if args.only else list(VARIANTS)):
        print(f"\n=== training '{name}' policy: {args.envs} envs on {args.device} ===")
        env = SteppingEnv(args.envs, args.device, VARIANTS[name], seed=args.seed)
        ppo = PPO(env)
        hist = ppo.train(args.iters)
        ppo.ac.export_npz(os.path.join(args.out, f"policy_{name}.npz"),
                          meta={"variant": name, "iters": args.iters, "envs": args.envs})
        torch.save(ppo.ac.state_dict(), os.path.join(args.out, f"policy_{name}.pt"))
        with open(os.path.join(args.out, f"train_{name}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(hist[0]))
            w.writeheader()
            w.writerows(hist)
        last = hist[-1]
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in last.items()}))


if __name__ == "__main__":
    main()

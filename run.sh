#!/usr/bin/env bash
# One-command demo. Creates a project-local .venv on first use so a system
# Python (or a sourced ROS 2 workspace) can't break the run.
#
#   ./run.sh               evaluate bundled policies + render demo + benchmarks  (~3 min)
#   ./run.sh --train       also retrain both policies first (~2.5 min on an RTX 5080)
#   ./run.sh --no-video    skip the 3D animation
#   ./run.sh --test        run the test suite only
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH   # a sourced ROS workspace injects incompatible pytest plugins / packages

if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r requirements.txt
  if command -v nvidia-smi >/dev/null 2>&1; then
    .venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cu128
  else
    .venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
  fi
fi
PY=.venv/bin/python
TRAIN=0; VIDEO=""; for a in "$@"; do
  case "$a" in
    --train) TRAIN=1 ;;
    --no-video) VIDEO="--no-video" ;;
    --test) exec $PY -m pytest -q ;;
  esac
done

[ "$TRAIN" = 1 ] && $PY -m rl.train --out policies
$PY -m pytest -q
$PY -m rl.evaluate --policies policies --out outputs
$PY -m demo.render --out outputs $VIDEO

# native benchmarks (optional: need a C++17 compiler + Eigen, and nvcc for CUDA)
$PY cpp/gen_from_python.py
if cmake -S cpp -B cpp/build >/dev/null && cmake --build cpp/build -j >/dev/null; then
  ./cpp/build/bench_wbc cpp/test_vectors.txt --csv outputs/bench_wbc_cpp.csv
fi
if command -v nvcc >/dev/null 2>&1 || [ -x /usr/local/cuda/bin/nvcc ]; then
  if cmake -S cuda -B cuda/build -DCMAKE_CUDA_COMPILER="$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)" >/dev/null \
     && cmake --build cuda/build -j >/dev/null; then
    ./cuda/build/lipm_env_bench --check --csv outputs/bench_cuda.csv
  fi
fi
$PY -m benchmarks.bench --out outputs
echo "done -> outputs/"

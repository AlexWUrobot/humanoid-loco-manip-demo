# Humanoid Loco-Manipulation Stack
### GPU-parallel RL footstep policy · sim-to-real evaluation · task-priority whole-body control · ROS 2 · C++ / CUDA

![demo](outputs/demo.gif)

A compact, self-contained reference stack for a humanoid that **walks to a table, absorbs a shove, stops, crouches and picks up a cup**. Every layer is built from scratch and can be read in an afternoon:

| Layer | What it does | Where |
|---|---|---|
| **Sim-based RL** | Isaac-Lab-style vectorised env (8192 parallel humanoids on the GPU), PPO, domain randomisation, a policy with one step of observation history for implicit system ID | [`rl/`](rl) |
| **Sim-to-real evaluation** | RL and analytic controllers run on a mismatched "real" plant (shorter pendulum, 40 ms latency, sensor and placement noise), plus sweeps along each gap | [`rl/evaluate.py`](rl/evaluate.py) |
| **Whole-body control** | 28-DoF floating-base humanoid; strict task hierarchy (feet > CoM > pelvis + hand > posture) with exact null-space projectors and saturate-and-resolve joint limits | [`hlm/wbc.py`](hlm/wbc.py) |
| **Loco-manipulation** | footstep planner (stand / shift / walk / settle / fall detection) feeding CoM and swing-foot references; reaching with whole-body crouch | [`hlm/locomotion.py`](hlm/locomotion.py), [`hlm/stack.py`](hlm/stack.py) |
| **Middleware** | ROS 2 Humble node: `/cmd_vel`, `/hand_target`, `/push` → `/joint_states`, TF, markers, `/diagnostics`; URDF generated from the same model | [`ros2/`](ros2) |
| **Performance** | fused CUDA env kernel; C++17/Eigen WBC port at 29 µs per tick; both checked numerically against the Python reference | [`cuda/`](cuda), [`cpp/`](cpp), [`benchmarks/`](benchmarks) |

![architecture](docs/architecture.png)
<sub>Source: [docs/architecture.dot](docs/architecture.dot) · vector: [docs/architecture.svg](docs/architecture.svg)</sub>

## Run

```bash
./run.sh                 # tests, sim-to-real eval, demo render, native + Python benchmarks (~3 min)
./run.sh --train         # retrain both policies first (~75 s each on an RTX 5080 laptop GPU)
./run.sh --no-video      # skip the 3D animation
./run.sh --test          # 17 tests, ~4 s
```

`run.sh` keeps its own `.venv` (numpy, matplotlib, pytest, and torch with CUDA if an NVIDIA GPU is present). Trained policies are committed in [`policies/`](policies), so nothing has to be trained to run the demo. The C++ and CUDA steps are skipped when no compiler is available.

Individual pieces:

```bash
python -m rl.train --envs 8192 --iters 600          # GPU PPO, with and without domain randomisation
python -m rl.evaluate                               # sim-to-real table + sweeps  -> outputs/sim2real.*
python -m demo.scenario --controller policy|dcm     # headless loco-manipulation run, prints metrics
python -m demo.render                               # demo.gif / demo.mp4 / summary.png
python -m benchmarks.bench                          # throughput + latency        -> outputs/benchmarks.png
```

## 1. Sim-to-real: RL footstep policy vs. model-based stepping

The locomotion layer decides **where and when to step**. The training environment is a step-to-step linear inverted pendulum with external pushes, so one env step is one footstep. The policy sees the CoM state relative to the stance foot, the velocity command, and the previous step's state and action (13-D, mirrored so one network serves both legs), and outputs the footstep offset and the step duration.

| Footstep controller | Nominal sim: falls / 100 steps · vel. err | **"Real" robot**: falls / 100 steps · vel. err |
|---|---|---|
| DCM / capture point, analytic (nominal model) | 5.23 · 0.105 m/s | 26.77 · 0.397 m/s |
| DCM + 40 ms latency compensation | 5.22 · 0.175 m/s | 22.47 · 0.354 m/s |
| PPO, no domain randomisation | 2.04 · 0.127 m/s | 5.29 · 0.275 m/s |
| **PPO + domain randomisation** | **1.63** · 0.159 m/s | **4.32** · 0.221 m/s |

<sub>8192 envs × 200 footsteps per cell, same random streams for every controller. "Real" robot = CoM height 0.74 m instead of 0.80, 40 ms actuation latency, 1 cm foot-placement noise, 0.5 cm / 2 cm/s state-estimate noise, random pushes of up to 0.5 m/s.</sub>

![sim2real](outputs/sim2real.png)

What the sweeps show:
* **Latency.** A deadbeat capture-point controller with an unmodelled delay overshoots every step. The lateral error flips sign and grows until the robot falls. Latency compensation fixes this only near the delay it was tuned for. The DR policy stays flat across 0–80 ms.
* **Model error.** The analytic controllers degrade on *both* sides of the assumed CoM height. The DR policy is insensitive, and the one-step history lets it infer the plant.
* **What DR costs.** On the nominal sim the DR policy tracks velocity worse (it runs at about 70 % of the commanded speed, and the no-DR policy tracks almost perfectly). It learned the most robust strategy: short, fast steps (T ≈ 0.28 s), which reduce how much state error grows before the next correction (e^{T/T_c}). This is the usual robustness-versus-performance trade-off. A curriculum or a privileged teacher-student setup is the next step to get the tracking back.

## 2. Whole-body loco-manipulation

![summary](outputs/summary.png)

The same scenario and the same lateral shove (0.3 m/s toward the stance side) were run with both footstep controllers. **The analytic DCM controller falls on the next step** because fixed-timing capture-point stepping cannot fit the required step inside the leg's reach. **The RL policy recovers** with a quick, re-timed step, re-centres on the table and completes the task:

| Metric (PPO + DR run) | Value |
|---|---|
| CoM tracking error, RMS / max | 1.06 mm / 2.99 mm |
| Stance-foot slip, max | 0.47 mm |
| Joint-limit violations | 0 (joints at a limit are locked and the hierarchy is re-solved; this was active in 630 ticks during the crouch) |
| WBC tick in Python (FK + Jacobians + 4-level solve) | 506 µs mean |

The whole-body controller is a velocity-level strict hierarchy:

1. **feet** (6-D each): stance foot fixed, swing foot on a cycloid trajectory
2. **CoM** (3-D): follows the LIPM CoM from the planner, plus a CoM-height command for crouching
3. **pelvis orientation + right hand** (3-D each)
4. **posture**: joint-space regularisation

It initially went unstable when standing still. The cause was the textbook recursive projector N ← N − J⁺N built from *damped* pseudo-inverses: it is not an exact projector, so the posture correction leaked into the CoM task and the loop diverged after about 0.8 s. Building each projector from the augmented Jacobian with a rank-revealing factorisation (Baerlocher & Boulic) fixed it ([`hlm/wbc.py`](hlm/wbc.py); covered by `test_standing_is_stable`).

## 3. Profiling and benchmarks

![benchmarks](outputs/benchmarks.png)

**RL environment throughput** (same env step in every implementation):

| Implementation | 16k envs | 262k envs | 1M envs |
|---|---|---|---|
| numpy (CPU) | 1.4e7 /s | 1.2e7 /s | 1.1e7 /s |
| torch CUDA (unfused, ~70 kernel launches per step) | 1.2e7 /s | 1.9e8 /s | 2.9e8 /s |
| **fused CUDA kernel** (1 launch, Philox RNG, SoA layout) | **4.0e9 /s** | **1.8e10 /s** | **7.9e9 /s** |

* Below about 16k envs, unfused torch is **slower than numpy** because it is bound by launch latency. Fusing the whole step into one kernel gives a 27–300× speed-up over torch-CUDA.
* The kernel peaks when the env state (~15 MB) fits in L2 and drops back to DRAM bandwidth beyond that.
* The CUDA kernel matches the CPU reference to 2e-6 for one step. In closed loop, 7 of 4096 envs sitting exactly on the fall boundary flip under `--use_fast_math`; the check reports these separately instead of hiding them.

**Control latency** (one 28-DoF WBC tick):

| Implementation | Mean | p99 |
|---|---|---|
| Python / numpy (SVD) | ~500 µs | ~1 ms |
| C++17 / Eigen, JacobiSVD | 180 µs | 416 µs |
| **C++17 / Eigen, Cholesky damped-LS + pivoted-QR null spaces** | **29 µs** | **65 µs** |

The C++ result matches Python to 4e-11 on 200 random whole-body states. The robot model is generated into a C++ header from the Python definition ([`cpp/gen_from_python.py`](cpp/gen_from_python.py)), so there is a single source of truth. Moving to C++ alone gave about 3×. Replacing the SVDs with mathematically equivalent Cholesky and QR solves gave another 6×, which fits a 1 kHz loop with margin. Footstep policy inference in numpy takes 16 µs.

## 4. ROS 2

```bash
source /opt/ros/humble/setup.bash
cd ros2 && colcon build --symlink-install && source install/setup.bash
export HLM_ROOT=$(cd .. && pwd)

ros2 launch humanoid_loco_manip_ros demo.launch.py rviz:=true        # controller:=dcm for the baseline
ros2 run humanoid_loco_manip_ros scripted_mission                    # walk, get pushed, stop, reach (topics only)

# or drive it by hand
ros2 topic pub --once /cmd_vel geometry_msgs/Twist "{linear: {x: 0.3}}"
ros2 topic pub --once /push geometry_msgs/Vector3 "{x: 0.0, y: 0.25}"
ros2 topic pub --once /hand_target geometry_msgs/PointStamped "{header: {frame_id: world}, point: {x: 1.8, y: -0.1, z: 0.9}}"
ros2 topic echo /diagnostics          # planner mode, WBC solve time, CoM error, loop jitter, joints at limit
```

The node publishes `/joint_states` at a measured 200.0 Hz. `robot_state_publisher` uses a URDF generated from `hlm.robot.Humanoid.to_urdf()`. `/diagnostics` reports p99 loop jitter of about 3 ms with the rclpy timer. That figure is the argument for running the C++ WBC inside a `ros2_control` real-time controller on hardware, with the Python node kept for prototyping.

## Layout

```
hlm/                  numpy-only runtime (what would run on the robot)
  robot.py            kinematic model, FK, analytic Jacobians, CoM Jacobian, URDF export
  wbc.py              task-priority whole-body controller
  lipm.py             LIPM flow + DCM footstep law, works with both numpy and torch
  locomotion.py       footstep planner state machine
  policy.py           numpy MLP inference for the exported policy, DCM controller
  stack.py            planner + WBC + manipulation goals in one object
rl/                   env.py (vectorised GPU env), ppo.py, train.py, evaluate.py
demo/                 scenario.py (table task), render.py (animation + summary)
cuda/                 fused env-step kernel + CPU reference check + benchmark
cpp/                  header-only Eigen WBC, generated model header, test vectors, benchmark
ros2/                 humanoid_loco_manip_ros (ament_python): node, mission script, launch, RViz
benchmarks/           Python-side throughput / latency + combined plot
tests/                Jacobians vs finite differences, deadbeat DCM, strict priority, joint limits,
                      numpy-vs-torch policy parity, end-to-end walk-and-stop
policies/             trained policies (.pt for torch, .npz for deployment) + training curves
```

## Scope and honest limitations

* The **training dynamics are reduced-order** (LIPM step-to-step), and the WBC is **kinematic**: it assumes perfect joint-velocity tracking, with no contact forces or torque limits. This keeps the whole stack fast and transparent. The natural next steps are training in Isaac Lab on full rigid-body dynamics, with a torque-level WBC (an inverse-dynamics QP with friction cones) and a ZMP or centroidal-momentum task in place of the CoM-velocity task.
* The "real robot" is a **second simulator with deliberately mismatched parameters**, not hardware. It is a controlled sim-to-sim gap, which is what makes the sweeps possible.
* Pushes are applied at touchdown so the next footstep can react. This models a controller that replans the swing foot when the estimator detects a disturbance. Mid-step replanning is a straightforward extension.
* Heading and turning are not modelled: the planner walks with yaw = 0.

MIT licensed.

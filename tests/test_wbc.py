import numpy as np

from hlm.robot import NB
from hlm.wbc import Level, Task, WBCRefs, WholeBodyController, solve_hierarchy


def _refs(w, dfoot=0.0, hand=None):
    feet = {s: w.frame_pos(f"{s}_sole").copy() for s in "lr"}
    feet["l"] = feet["l"] + np.array([0.0, 0.0, dfoot])
    return WBCRefs(feet, {s: np.zeros(3) for s in "lr"}, w.com().copy(), np.zeros(3),
                   {"r": hand} if hand is not None else {}, {})


def test_strict_priority():
    """Lower levels must not disturb higher ones when the higher ones are feasible."""
    w = WholeBodyController()
    ref = _refs(w, hand=w.frame_pos("r_hand") + np.array([0.6, -0.3, 0.4]))  # unreachable hand target
    levels = w.build_levels(ref)
    dq, _ = solve_hierarchy(levels, w.robot.nv, w.q, w.robot.lower - 10, w.robot.upper + 10, 0.005)
    for lv in levels[:2]:  # feet, CoM: feasible -> exactly tracked
        J, xd = lv.stacked()
        assert np.allclose(J @ dq, xd, atol=1e-4)


def test_joint_limits_are_respected():
    w = WholeBodyController()
    r = w.robot
    rng = np.random.default_rng(0)
    Jp = np.zeros((r.n, r.nv))
    Jp[:, NB:] = np.eye(r.n)
    levels = [Level([Task("posture", Jp, rng.normal(0, 200.0, r.n))])]  # absurd joint velocities
    dt = 0.005
    dq, n_locked = solve_hierarchy(levels, r.nv, w.q, r.lower, r.upper, dt)
    qn = w.q + dq[NB:] * dt
    assert n_locked > 0
    assert np.all(qn <= r.upper + 1e-9) and np.all(qn >= r.lower - 1e-9)


def test_standing_is_stable():
    w = WholeBodyController()
    ref = _refs(w)
    for _ in range(800):  # 4 s at 200 Hz
        w.step(ref, 0.005)
    assert np.linalg.norm(w.com() - ref.com) < 1e-6
    assert np.abs(w.q - w.robot.q_nominal).max() < 1e-4


def test_reach_converges():
    w = WholeBodyController()
    target = w.frame_pos("r_hand") + np.array([0.15, 0.05, 0.10])
    ref = _refs(w, hand=target)
    for _ in range(600):
        w.step(ref, 0.005)
    assert np.linalg.norm(w.frame_pos("r_hand") - target) < 1e-3
    assert np.linalg.norm(w.com() - ref.com) < 1e-4

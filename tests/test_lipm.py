import numpy as np
import pytest

from hlm import lipm


def test_flow_composition():
    rng = np.random.default_rng(0)
    p = rng.normal(0, 0.1, (4, 100))
    Tc = lipm.time_constant(0.8)
    a = lipm.propagate(*p, 0.25, Tc, np)
    a = lipm.propagate(*a, 0.15, Tc, np)
    b = lipm.propagate(*p, 0.40, Tc, np)
    assert np.allclose(a, b, atol=1e-12)


def test_dcm_footstep_is_deadbeat():
    """After one DCM step on the nominal plant the gait is at its steady state:
    the next DCM step reproduces the same footstep."""
    Tc = lipm.time_constant(lipm.Z_NOMINAL)
    rng = np.random.default_rng(1)
    for _ in range(20):
        px, py = rng.uniform(-0.05, 0.03), rng.uniform(0.03, 0.1)
        vx, vy = rng.uniform(0.0, 0.4), rng.uniform(-0.3, -0.05)
        cx, cy = rng.uniform(0.0, 0.5), rng.uniform(-0.05, 0.05)
        steps = []
        for _ in range(4):
            ux, uy, T = lipm.dcm_footstep(px, py, vx, vy, cx, cy, Tc, np)
            steps.append((ux, uy))
            px, py, vx, vy = lipm.propagate(px, py, vx, vy, T, Tc, np)
            px, py, vy, cy = px - ux, -(py - uy), -vy, -cy  # touchdown + mirror
        # steps 1 and 3 (same leg) must coincide, as must 2 and 4
        assert np.allclose(steps[1], steps[3], atol=1e-9)
        assert np.allclose(steps[2][0], steps[1][0], atol=1e-9)


def test_action_mapping_roundtrip():
    a = np.linspace(-1, 1, 11)
    back = lipm.step_to_action(*lipm.action_to_step(a, a, a, np), np)
    for b in back:
        assert np.allclose(b, a)


def test_numpy_and_torch_agree():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    x = rng.normal(0, 0.1, (6, 64))
    Tc = 0.28
    ref = lipm.dcm_footstep(*x, Tc, np, delay=0.03)
    out = lipm.dcm_footstep(*[torch.tensor(v) for v in x], Tc, torch, delay=0.03)
    for r, o in zip(ref, out):
        assert np.allclose(r, o.numpy(), atol=1e-12)

import os

import numpy as np
import pytest

from hlm.policy import MLPPolicy
from hlm.stack import DEFAULT_POLICY, LocoManipStack, make_controller

HAS_POLICY = os.path.exists(DEFAULT_POLICY)


@pytest.mark.skipif(not HAS_POLICY, reason="policies/policy_dr.npz not trained yet")
def test_numpy_policy_matches_torch():
    torch = pytest.importorskip("torch")
    from rl.env import ACT_DIM, OBS_DIM
    from rl.ppo import ActorCritic
    ac = ActorCritic(OBS_DIM, ACT_DIM)
    ac.load_state_dict(torch.load(DEFAULT_POLICY.replace(".npz", ".pt"), map_location="cpu"))
    net = MLPPolicy(DEFAULT_POLICY)
    obs = np.random.default_rng(0).normal(0, 0.1, (32, OBS_DIM))
    with torch.no_grad():
        ref = ac.act_mean(torch.tensor(obs, dtype=torch.float32)).numpy()
    out = np.stack([net(o) for o in obs])
    assert np.allclose(out, ref, atol=1e-5)


@pytest.mark.parametrize("kind", ["dcm"] + (["policy"] if HAS_POLICY else []))
def test_walk_and_stop(kind):
    st = LocoManipStack(make_controller(kind))
    st.set_cmd(0.3)
    slip = 0.0
    for k in range(int(5.0 / st.dt)):
        if abs(st.time - 3.5) < st.dt / 2:
            st.set_cmd(0.0)
        o = st.step()
        assert o["mode"] != "fallen"
        if o["stance"] in ("l", "r"):
            s = o["stance"]
            slip = max(slip, np.linalg.norm(o["feet"][s] - o["feet_ref"][s]))
        assert np.linalg.norm(o["com"] - o["com_ref"]) < 0.01
    for _ in range(int(3.0 / st.dt)):
        o = st.step()
    assert o["mode"] == "stand"
    assert o["base_pos"][0] > 0.5           # it actually walked
    assert slip < 2e-3                       # stance foot stays planted

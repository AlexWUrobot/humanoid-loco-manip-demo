import xml.etree.ElementTree as ET

import numpy as np
import pytest

from hlm.robot import Humanoid, so3_exp, so3_log


@pytest.fixture(scope="module")
def robot():
    return Humanoid()


def _random_state(r, seed=0):
    rng = np.random.default_rng(seed)
    q = np.clip(r.q_nominal + rng.normal(0, 0.3, r.n), r.lower, r.upper)
    return r.standing_base() + rng.normal(0, 0.1, 3), so3_exp(rng.normal(0, 0.3, 3)), q


def _numeric_jac(r, f, b, R, q, eps=1e-6):
    k0 = r.fk(b, R, q)
    y0 = f(k0)
    cols = []
    for i in range(r.nv):
        d = np.zeros(r.nv)
        d[i] = eps
        k = r.fk(b + d[:3], so3_exp(d[3:6]) @ R, q + d[6:])
        cols.append((f(k) - y0) / eps)
    return np.array(cols).T


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_jacobians_match_finite_differences(robot, seed):
    r = robot
    b, R, q = _random_state(r, seed)
    k = r.fk(b, R, q)
    assert np.allclose(_numeric_jac(r, r.com, b, R, q), r.jac_com(k), atol=1e-5)
    for fr in ("l_sole", "r_hand", "l_hand"):
        num = _numeric_jac(r, lambda kk: r.frame_pos(kk, fr), b, R, q)
        assert np.allclose(num, r.jac_frame(k, fr)[:3], atol=1e-5), fr
    R0 = r.frame_rot(k, "r_sole")
    num = _numeric_jac(r, lambda kk: so3_log(r.frame_rot(kk, "r_sole") @ R0.T), b, R, q)
    assert np.allclose(num, r.jac_frame(k, "r_sole")[3:], atol=1e-5)


def test_standing_pose(robot):
    k = robot.fk(robot.standing_base(), np.eye(3), robot.q_nominal)
    for s in "lr":
        assert abs(robot.frame_pos(k, f"{s}_sole")[2]) < 1e-12
    assert 0.75 < robot.com(k)[2] < 0.85  # LIPM nominal height is 0.80


def test_so3_log_exp_roundtrip():
    rng = np.random.default_rng(3)
    for _ in range(50):
        w = rng.normal(0, 1.0, 3)
        w *= min(1.0, 3.0 / np.linalg.norm(w))
        assert np.allclose(so3_log(so3_exp(w)), w, atol=1e-8)


def test_urdf_is_consistent(robot):
    root = ET.fromstring(robot.to_urdf())
    joints = [j for j in root.findall("joint") if j.get("type") == "revolute"]
    assert [j.get("name") for j in joints] == robot.names
    links = {l.get("name") for l in root.findall("link")}
    assert {"base_link", "pelvis"} <= links and len(links) == robot.n + 2

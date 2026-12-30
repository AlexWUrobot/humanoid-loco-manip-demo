"""Kinematic humanoid model: floating base (6 DoF) + 22 revolute joints.

All joint frames are aligned with the pelvis frame at q = 0 (x forward, y left,
z up), so a joint is fully described by its parent, a translational offset in
the parent frame and a rotation axis. That keeps forward kinematics, Jacobians
and the URDF export in a few dozen lines and dependency-free (numpy only).

Generalised velocity layout (nv = 28):
    [ v_base (3, world) | w_base (3, world) | qdot (22) ]
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NB = 6  # floating-base velocity dimension


# --------------------------------------------------------------------------- SO(3)
def skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    K = skew(axis)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def so3_exp(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3) + skew(w)
    return axis_angle(w / th, th)


def so3_log(R: np.ndarray) -> np.ndarray:
    """Rotation vector of R (world-frame error when R = R_des @ R_cur.T)."""
    c = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    th = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-6:
        return 0.5 * v
    if np.pi - th < 1e-4:  # near pi: use the symmetric part
        B = 0.5 * (R + np.eye(3))
        axis = np.sqrt(np.clip(np.diag(B), 0.0, None))
        k = int(np.argmax(axis))
        axis = B[:, k] / max(axis[k], 1e-9)
        return th * axis / np.linalg.norm(axis)
    return th / (2.0 * np.sin(th)) * v


def yaw_rot(yaw: float) -> np.ndarray:
    return axis_angle(np.array([0.0, 0.0, 1.0]), yaw)


# --------------------------------------------------------------------------- model
@dataclass
class Joint:
    name: str
    parent: int            # parent joint index, -1 = pelvis
    origin: np.ndarray     # offset in parent frame
    axis: np.ndarray       # unit axis (parent frame == joint frame at q=0)
    lower: float
    upper: float
    mass: float            # mass of the child link
    com: np.ndarray        # child-link COM in the joint frame
    size: tuple            # visual box size (x, y, z) centred on `com`


_X, _Y, _Z = np.eye(3)


def _build_joints() -> list[Joint]:
    J: list[Joint] = []

    def add(name, parent, origin, axis, lo, hi, mass, com, size):
        pidx = -1 if parent is None else [j.name for j in J].index(parent)
        J.append(Joint(name, pidx, np.array(origin, float), axis.copy(), lo, hi,
                       mass, np.array(com, float), size))

    for s, side in ((1, "l"), (-1, "r")):
        add(f"{side}_hip_yaw", None, (0, s * 0.09, -0.05), _Z, -0.5, 0.5, 1.0, (0, 0, -0.03), (0.08, 0.08, 0.06))
        roll = (-0.3, 0.6) if s > 0 else (-0.6, 0.3)
        add(f"{side}_hip_roll", f"{side}_hip_yaw", (0, 0, -0.05), _X, *roll, 1.0, (0, 0, 0), (0.08, 0.08, 0.08))
        add(f"{side}_hip_pitch", f"{side}_hip_roll", (0, 0, 0), _Y, -1.8, 0.6, 3.0, (0, 0, -0.17), (0.09, 0.09, 0.35))
        add(f"{side}_knee", f"{side}_hip_pitch", (0, 0, -0.35), _Y, 0.0, 2.3, 2.0, (0, 0, -0.17), (0.07, 0.07, 0.35))
        add(f"{side}_ankle_pitch", f"{side}_knee", (0, 0, -0.35), _Y, -0.9, 0.6, 0.3, (0, 0, 0), (0.05, 0.05, 0.05))
        add(f"{side}_ankle_roll", f"{side}_ankle_pitch", (0, 0, 0), _X, -0.4, 0.4, 0.6, (0.04, 0, -0.04), (0.22, 0.10, 0.04))

    add("waist_yaw", None, (0, 0, 0.10), _Z, -1.0, 1.0, 1.5, (0, 0, 0.03), (0.16, 0.20, 0.06))
    add("waist_pitch", "waist_yaw", (0, 0, 0.0), _Y, -0.3, 1.2, 10.0, (0, 0, 0.22), (0.18, 0.30, 0.40))
    for s, side in ((1, "l"), (-1, "r")):
        add(f"{side}_shoulder_pitch", "waist_pitch", (0, s * 0.19, 0.38), _Y, -3.0, 1.2, 0.5, (0, 0, 0), (0.06, 0.06, 0.06))
        roll = (-0.2, 2.5) if s > 0 else (-2.5, 0.2)
        add(f"{side}_shoulder_roll", f"{side}_shoulder_pitch", (0, 0, 0), _X, *roll, 0.5, (0, 0, 0), (0.06, 0.06, 0.06))
        add(f"{side}_shoulder_yaw", f"{side}_shoulder_roll", (0, 0, 0), _Z, -1.5, 1.5, 1.0, (0, 0, -0.12), (0.06, 0.06, 0.25))
        add(f"{side}_elbow", f"{side}_shoulder_yaw", (0, 0, -0.25), _Y, -2.4, 0.0, 0.8, (0, 0, -0.12), (0.05, 0.05, 0.25))
    return J


# Frames used by tasks: (parent link index resolved at runtime, local offset)
_FRAMES = {
    "l_sole": ("l_ankle_roll", (0.0, 0.0, -0.06)),
    "r_sole": ("r_ankle_roll", (0.0, 0.0, -0.06)),
    "l_hand": ("l_elbow", (0.0, 0.0, -0.25)),
    "r_hand": ("r_elbow", (0.0, 0.0, -0.25)),
    "torso": ("waist_pitch", (0.0, 0.0, 0.40)),
    "head": ("waist_pitch", (0.0, 0.0, 0.55)),
}

FOOT_X = (-0.07, 0.15)   # sole extent in the foot frame (heel, toe)
FOOT_Y = 0.05            # half width


@dataclass
class Kin:
    """Result of forward kinematics."""
    base_pos: np.ndarray
    base_R: np.ndarray
    o: np.ndarray   # (n, 3) joint origins, world
    R: np.ndarray   # (n, 3, 3) joint frame orientations, world
    a: np.ndarray   # (n, 3) joint axes, world


class Humanoid:
    PELVIS_MASS = 6.0
    PELVIS_COM = np.array([0.0, 0.0, 0.0])

    def __init__(self) -> None:
        self.joints = _build_joints()
        self.n = len(self.joints)
        self.nv = NB + self.n
        self.names = [j.name for j in self.joints]
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.lower = np.array([j.lower for j in self.joints])
        self.upper = np.array([j.upper for j in self.joints])
        self.mass = np.array([j.mass for j in self.joints])
        self.total_mass = self.PELVIS_MASS + self.mass.sum()
        # chain[i, j] = True if joint j moves link i (j is i or an ancestor)
        self.chain = np.zeros((self.n, self.n), bool)
        for i, jt in enumerate(self.joints):
            k = i
            while k >= 0:
                self.chain[i, k] = True
                k = self.joints[k].parent
        self.chains = [np.flatnonzero(self.chain[i]) for i in range(self.n)]
        self.frames = {k: (self.idx[l], np.array(off)) for k, (l, off) in _FRAMES.items()}
        self.q_nominal = self._nominal()

    # ------------------------------------------------------------------ poses
    def _nominal(self) -> np.ndarray:
        q = np.zeros(self.n)
        for side, s in (("l", 1), ("r", -1)):
            q[self.idx[f"{side}_hip_pitch"]] = -0.40
            q[self.idx[f"{side}_knee"]] = 0.80
            q[self.idx[f"{side}_ankle_pitch"]] = -0.40
            q[self.idx[f"{side}_shoulder_roll"]] = s * 0.15
            q[self.idx[f"{side}_elbow"]] = -0.40
        return q

    def standing_base(self, q: np.ndarray | None = None) -> np.ndarray:
        """Pelvis position that puts both soles on z=0 with the pelvis upright."""
        q = self.q_nominal if q is None else q
        kin = self.fk(np.zeros(3), np.eye(3), q)
        z = -0.5 * (self.frame_pos(kin, "l_sole")[2] + self.frame_pos(kin, "r_sole")[2])
        return np.array([0.0, 0.0, z])

    # ------------------------------------------------------------------ kinematics
    def fk(self, base_pos: np.ndarray, base_R: np.ndarray, q: np.ndarray) -> Kin:
        n = self.n
        o = np.empty((n, 3))
        R = np.empty((n, 3, 3))
        a = np.empty((n, 3))
        for i, jt in enumerate(self.joints):
            if jt.parent < 0:
                Rp, pp = base_R, base_pos
            else:
                Rp, pp = R[jt.parent], o[jt.parent]
            o[i] = pp + Rp @ jt.origin
            a[i] = Rp @ jt.axis
            R[i] = Rp @ axis_angle(jt.axis, q[i])
        return Kin(base_pos, base_R, o, R, a)

    def link_pose(self, kin: Kin, link: int):
        if link < 0:
            return kin.base_pos, kin.base_R
        return kin.o[link], kin.R[link]

    def frame_pos(self, kin: Kin, frame: str) -> np.ndarray:
        link, off = self.frames[frame]
        p, R = self.link_pose(kin, link)
        return p + R @ off

    def frame_rot(self, kin: Kin, frame: str) -> np.ndarray:
        return self.link_pose(kin, self.frames[frame][0])[1]

    def jac_point(self, kin: Kin, link: int, p: np.ndarray) -> np.ndarray:
        J = np.zeros((3, self.nv))
        J[:, 0:3] = np.eye(3)
        J[:, 3:6] = -skew(p - kin.base_pos)
        if link >= 0:
            ch = self.chains[link]
            J[:, NB + ch] = np.cross(kin.a[ch], p - kin.o[ch]).T
        return J

    def jac_rot(self, kin: Kin, link: int) -> np.ndarray:
        J = np.zeros((3, self.nv))
        J[:, 3:6] = np.eye(3)
        if link >= 0:
            ch = self.chains[link]
            J[:, NB + ch] = kin.a[ch].T
        return J

    def jac_frame(self, kin: Kin, frame: str) -> np.ndarray:
        """6 x nv: [linear; angular] Jacobian of a named frame."""
        link, _ = self.frames[frame]
        return np.vstack([self.jac_point(kin, link, self.frame_pos(kin, frame)), self.jac_rot(kin, link)])

    def link_coms(self, kin: Kin) -> np.ndarray:
        return kin.o + np.einsum("nij,nj->ni", kin.R, np.array([j.com for j in self.joints]))

    def com(self, kin: Kin) -> np.ndarray:
        c = self.link_coms(kin)
        pelvis = kin.base_pos + kin.base_R @ self.PELVIS_COM
        return (self.PELVIS_MASS * pelvis + self.mass @ c) / self.total_mass

    def jac_com(self, kin: Kin) -> np.ndarray:
        """CoM Jacobian via subtree sums: column j = a_j x (S_j - M_j o_j) / M."""
        c = self.link_coms(kin)
        mc = self.mass[:, None] * c
        S = self.chain.T.astype(float) @ mc            # (n, 3) subtree first moments
        Msub = self.chain.T.astype(float) @ self.mass  # (n,) subtree masses
        com = self.com(kin)
        J = np.zeros((3, self.nv))
        J[:, 0:3] = np.eye(3)
        J[:, 3:6] = -skew(com - kin.base_pos)
        J[:, NB:] = np.cross(kin.a, S - Msub[:, None] * kin.o).T / self.total_mass
        return J

    # ------------------------------------------------------------------ integration
    def integrate(self, base_pos, base_R, q, dq, dt):
        base_pos = base_pos + dq[0:3] * dt
        base_R = so3_exp(dq[3:6] * dt) @ base_R
        q = np.clip(q + dq[NB:] * dt, self.lower, self.upper)
        return base_pos, base_R, q

    # ------------------------------------------------------------------ visualisation helpers
    def skeleton(self, kin: Kin) -> list[tuple[np.ndarray, np.ndarray]]:
        """Line segments (world) for a stick-figure rendering.
        Order: per side (l, then r) 8 segments, then pelvis-waist, torso, neck."""
        segs = []
        P = lambda f: self.frame_pos(kin, f)  # noqa: E731
        o = kin.o
        ix = self.idx
        for side in "lr":
            segs.append((kin.base_pos, o[ix[f"{side}_hip_yaw"]]))
            segs.append((o[ix[f"{side}_hip_yaw"]], o[ix[f"{side}_hip_pitch"]]))
            segs.append((o[ix[f"{side}_hip_pitch"]], o[ix[f"{side}_knee"]]))
            segs.append((o[ix[f"{side}_knee"]], o[ix[f"{side}_ankle_pitch"]]))
            segs.append((o[ix[f"{side}_ankle_pitch"]], P(f"{side}_sole")))
            segs.append((o[ix[f"{side}_shoulder_pitch"]], o[ix[f"{side}_elbow"]]))
            segs.append((o[ix[f"{side}_elbow"]], P(f"{side}_hand")))
            segs.append((P("torso"), o[ix[f"{side}_shoulder_pitch"]]))
        segs.append((kin.base_pos, o[ix["waist_yaw"]]))
        segs.append((o[ix["waist_pitch"]], P("torso")))
        segs.append((P("torso"), P("head")))
        return segs

    def foot_polygon(self, kin: Kin, side: str) -> np.ndarray:
        p = self.frame_pos(kin, f"{side}_sole")
        R = self.frame_rot(kin, f"{side}_sole")
        corners = np.array([[FOOT_X[0], -FOOT_Y, 0], [FOOT_X[1], -FOOT_Y, 0],
                            [FOOT_X[1], FOOT_Y, 0], [FOOT_X[0], FOOT_Y, 0]])
        return p + corners @ R.T

    # ------------------------------------------------------------------ URDF
    def to_urdf(self, name: str = "hlm_humanoid") -> str:
        def inertia(m, s):
            x, y, z = s
            return (f'<inertia ixx="{m*(y*y+z*z)/12:.5f}" iyy="{m*(x*x+z*z)/12:.5f}" '
                    f'izz="{m*(x*x+y*y)/12:.5f}" ixy="0" ixz="0" iyz="0"/>')

        def link(lname, m, com, size, color):
            c = " ".join(f"{v:.4f}" for v in com)
            s = " ".join(f"{v:.4f}" for v in size)
            return (f'  <link name="{lname}">\n'
                    f'    <inertial><origin xyz="{c}"/><mass value="{m}"/>{inertia(m, size)}</inertial>\n'
                    f'    <visual><origin xyz="{c}"/><geometry><box size="{s}"/></geometry>'
                    f'<material name="{color}"/></visual>\n'
                    f'  </link>\n')

        out = [f'<?xml version="1.0"?>\n<!-- generated by hlm.robot.Humanoid.to_urdf() -->\n<robot name="{name}">\n',
               '  <material name="body"><color rgba="0.75 0.77 0.80 1"/></material>\n',
               '  <material name="accent"><color rgba="0.46 0.73 0.0 1"/></material>\n',
               # massless root: KDL / robot_state_publisher reject a root link with inertia
               '  <link name="base_link"/>\n',
               '  <joint name="base_to_pelvis" type="fixed"><parent link="base_link"/><child link="pelvis"/></joint>\n',
               link("pelvis", self.PELVIS_MASS, self.PELVIS_COM, (0.14, 0.24, 0.12), "accent")]
        for jt in self.joints:
            parent = "pelvis" if jt.parent < 0 else self.joints[jt.parent].name + "_link"
            color = "accent" if ("ankle_roll" in jt.name or jt.name == "waist_pitch") else "body"
            out.append(link(jt.name + "_link", jt.mass, jt.com, jt.size, color))
            o = " ".join(f"{v:.4f}" for v in jt.origin)
            ax = " ".join(f"{v:.0f}" for v in jt.axis)
            out.append(f'  <joint name="{jt.name}" type="revolute">\n'
                       f'    <parent link="{parent}"/><child link="{jt.name}_link"/>\n'
                       f'    <origin xyz="{o}"/><axis xyz="{ax}"/>\n'
                       f'    <limit lower="{jt.lower}" upper="{jt.upper}" effort="120" velocity="20"/>\n'
                       f'  </joint>\n')
        out.append("</robot>\n")
        return "".join(out)

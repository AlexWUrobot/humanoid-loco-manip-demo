"""Linear inverted pendulum (LIPM) step-to-step model and DCM footstep control.

Every function here is *array-module agnostic*: pass `xp=numpy` or
`xp=torch` and the same code runs on one robot at 200 Hz or on 16k parallel
RL environments on the GPU (the CUDA kernel in cuda/ implements it a third
time and is checked against this file).

Conventions -- the "normalised" stance frame
    Everything the controllers see is expressed relative to the stance foot,
    mirrored so the stance foot is always the RIGHT one and the swing (left)
    foot lands at +y. When the stance foot is the left one, y is negated.
    One policy therefore serves both legs (a standard symmetry trick).
"""
from __future__ import annotations

import math

G = 9.81
Z_NOMINAL = 0.80          # CoM height of hlm.robot.Humanoid in its nominal pose
STEP_WIDTH = 0.18         # nominal lateral foot spacing (hip spacing)
T_NOMINAL = 0.40          # nominal step duration

# Footstep action limits, normalised frame: (min, max)
UX = (-0.30, 0.45)
UY = (0.10, 0.42)
TS = (0.28, 0.60)


def time_constant(z_c):
    """LIPM time constant sqrt(z/g); works for floats, numpy and torch arrays."""
    return (z_c / G) ** 0.5


def _f(name, x, xp):
    """xp.<name>(x), falling back to math for Python scalars (torch.exp(float) fails)."""
    return getattr(math, name)(x) if isinstance(x, (int, float)) else getattr(xp, name)(x)


def propagate(px, py, vx, vy, t, Tc, xp):
    """Closed-form LIPM flow for duration t (all args broadcastable arrays)."""
    c = _f("cosh", t / Tc, xp)
    s = _f("sinh", t / Tc, xp)
    return (px * c + Tc * vx * s, py * c + Tc * vy * s,
            px / Tc * s + vx * c, py / Tc * s + vy * c)


def dcm_offset(cmd_x, cmd_y, T, Tc, W, xp):
    """Steady-gait DCM offset b relative to the *new* stance foot.

    Two-periodic gait with displacements d1 (new stance -> next) and d2 (next ->
    the one after): b = (d1 e + d2) / (e^2 - 1), e = exp(T / Tc).
    In the normalised frame the new stance is the left foot, so d1_y = -W + vy T.
    """
    e = _f("exp", T / Tc, xp)
    d1x = cmd_x * T
    d1y = -W + cmd_y * T
    d2y = W + cmd_y * T
    den = e * e - 1.0
    return d1x * (e + 1.0) / den, (d1y * e + d2y) / den


def dcm_footstep(px, py, vx, vy, cmd_x, cmd_y, Tc, xp, T=T_NOMINAL, W=STEP_WIDTH, delay=0.0):
    """Analytic capture-point footstep (model-based baseline).

    Predict the DCM at touchdown and place the foot so the DCM ends up at the
    steady-gait offset for the commanded velocity. Returns (ux, uy, T) in the
    normalised frame relative to the current stance foot.

    `delay` is latency compensation: the touchdown is predicted at T + delay
    (the commanded step time stays T). With delay=0 on a plant that has
    latency, the deadbeat update overshoots every step and the lateral error
    grows step after step.
    """
    Te = T + delay
    e = _f("exp", Te / Tc, xp)
    xi_x = (px + Tc * vx) * e
    xi_y = (py + Tc * vy) * e
    bx, by = dcm_offset(cmd_x, cmd_y, Te, Tc, W, xp)
    return xi_x - bx, xi_y - by, T + 0.0 * px


def clip_step(ux, uy, T, xp):
    return (xp.clip(ux, *UX), xp.clip(uy, *UY), xp.clip(T, *TS))


def action_to_step(a0, a1, a2, xp):
    """Policy action in [-1, 1]^3 -> footstep (ux, uy, T)."""
    def lin(a, lim):
        a = xp.clip(a, -1.0, 1.0)
        return lim[0] + (a + 1.0) * 0.5 * (lim[1] - lim[0])
    return lin(a0, UX), lin(a1, UY), lin(a2, TS)


def step_to_action(ux, uy, T, xp):
    """Inverse of action_to_step (used to store the executed step in the history)."""
    def inv(u, lim):
        return 2.0 * (u - lim[0]) / (lim[1] - lim[0]) - 1.0
    return inv(ux, UX), inv(uy, UY), inv(T, TS)


def capturable(px, py, vx, vy, Tc):
    """Boolean mask: is the state recoverable from this stance foot?

    Uses the DCM (capture point) relative to the stance foot. If it lies
    outside what one maximal step can reach -- or on the stance-foot side,
    which would require a cross-over step -- the robot is counted as fallen.
    """
    xi_x = px + Tc * vx
    xi_y = py + Tc * vy
    return ((abs(xi_x) < 0.55) & (xi_y > -0.10) & (xi_y < 0.50)
            & (abs(px) < 0.45) & (abs(py) < 0.45))

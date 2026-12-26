"""Predictions that need no training. A model has to beat these to be worth anything."""
import numpy as np

from .data import FIELD_X, FIELD_Y, FPS, ROLES


def _seconds(play):
    return np.arange(1, play.future.shape[1] + 1, dtype=np.float32) / FPS  # [T]


def stand_still(play):
    return np.repeat(play.history[:, -1:, :2], play.future.shape[1], axis=1)


def constant_velocity(play):
    pos, vel = play.history[:, -1, None, :2], play.history[:, -1, None, 2:4]
    out = pos + vel * _seconds(play)[None, :, None]
    return np.clip(out, 0, (FIELD_X, FIELD_Y)).astype(np.float32)


def receiver_meets_ball(play):
    """Constant velocity, except the targeted receiver curves smoothly to the landing spot."""
    out = constant_velocity(play)
    u = (_seconds(play) / _seconds(play)[-1])[:, None]
    total = _seconds(play)[-1]
    for i in np.flatnonzero(play.roles == ROLES.index("Targeted Receiver")):
        p0, v0 = play.history[i, -1, :2], play.history[i, -1, 2:4] * total
        # The quadratic with the right start position, start velocity and end position.
        out[i] = p0 + v0 * u + (play.ball - p0 - v0) * u**2
    return out


BASELINES = {"Stand still": stand_still, "Constant velocity": constant_velocity,
             "Receiver meets ball": receiver_meets_ball}

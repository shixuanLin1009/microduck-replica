"""The dance as a table: 18.25 s at 50 Hz, both feet planted, back at the stand at the end.

``motion_data/tremendous_v4.csv`` is Tremendous v4 from pollen-robotics/microduck_rl, branch
expressive-motions. Its columns are the time, then CHANNELS as offsets from the standing pose,
then their time derivatives.
"""

from pathlib import Path

import numpy as np
import torch

CHANNELS = ("roll", "pitch", "yaw", "dz", "neck_pitch", "head_pitch", "head_yaw", "head_roll")
"""Trunk roll, pitch (> 0 leans forward) and yaw [rad], trunk height [m], then the four head joints [rad]."""

PERIOD_S = 18.25
SETTLE_FROM, SETTLE_RAMP = 0.962, 0.01
"""Phase at which the legs are pulled back to the standing pose, and how long the pull ramps in."""

_CSV = Path(__file__).parent / "motion_data" / "tremendous_v4.csv"
_cache: dict[torch.device, tuple[float, torch.Tensor, torch.Tensor]] = {}


def _table(device: torch.device) -> tuple[float, torch.Tensor, torch.Tensor]:
    if device not in _cache:
        a = np.loadtxt(_CSV, delimiter=",", comments="#")
        n = len(CHANNELS)
        values, rates = (torch.as_tensor(x, dtype=torch.float32, device=device) for x in (a[:, 1 : n + 1], a[:, n + 1 :]))
        _cache[device] = (float(a[1, 0] - a[0, 0]), values, rates)
    return _cache[device]


def reference(phase: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Interpolated values and rates at each phase in [0, 1). Both have shape (N, 8)."""
    dt, values, rates = _table(phase.device)
    x = (phase * PERIOD_S / dt).clamp(0.0, len(values) - 1.0)
    i = x.floor().long().clamp(max=len(values) - 2)
    f = (x - i).unsqueeze(-1)
    return values[i] * (1.0 - f) + values[i + 1] * f, rates[i] * (1.0 - f) + rates[i + 1] * f


def peak_rate(channel: str) -> float:
    return float(_table(torch.device("cpu"))[2][:, CHANNELS.index(channel)].abs().max())

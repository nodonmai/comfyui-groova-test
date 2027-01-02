# SPDX-License-Identifier: GPL-3.0-only
# Adapted from NidAll/ComfyUI-GroovaMusic-INT8 (GPL-3.0); changes were made.
# See LICENSE and NOTICE.

"""Flow solver schedules and guidance for unified GroovaMusic checkpoints.

Two solvers are provided:
- ``euler`` follows the reference time grid (steps - hold evaluations), with
  CFG-Zero* on the noisy half and momentum-projected guidance on the clean half.
- ``multistep`` spends the same starting hold time and warps the remaining steps
  toward the data using ``t = sway(1 - 1/40) * (1 - i / steps) ** 2.5``.  It uses
  rescaled CFG / plain CFG before the guidance switch and projected guidance after,
  then integrates with a second-order variable-step rule (Adams-Bashforth 2).
"""

from __future__ import annotations

import math

import torch

_HOLD = 1.0 / 40.0
_POWER = 2.5


def sway(u: float) -> float:
    return u + math.cos(0.5 * math.pi * u) - 1.0 + u


def build_plan(steps: int, sampler: str = "multistep", guidance_switch: float = 0.5):
    """Return [(t, dt, projected_guidance), ...] for one patch solve."""
    steps = int(steps)
    if steps < 1:
        raise ValueError("steps must be positive")
    if sampler not in ("euler", "multistep"):
        raise ValueError(f"Unknown sampler {sampler!r}")
    if sampler == "euler" and steps < 2:
        raise ValueError(
            "The euler sampler requires at least 2 steps (with 1 step the reference time grid "
            "performs no model evaluations)."
        )
    switch = max(0.0, min(1.0, float(guidance_switch)))
    if sampler == "euler":
        hold = max(1, int((steps + 1) * 0.04))
        times = [sway(1.0 - i / steps) for i in range(hold, steps + 1)]
        threshold = int(steps * switch)
        projected = [(hold + k) >= threshold for k in range(len(times) - 1)]
        if switch >= 1.0:
            projected = [False] * (len(times) - 1)
    else:
        start = sway(1.0 - _HOLD)
        times = [start * ((1.0 - i / steps) ** _POWER) for i in range(steps + 1)]
        if switch >= 1.0:
            projected = [False] * steps
        else:
            cutoff = sway(switch)
            projected = [t <= cutoff for t in times[:-1]]
    return [(t, t - after, projected[k]) for k, (t, after) in enumerate(zip(times, times[1:]))]


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum((1, 2), keepdim=True)


def rescaled_cfg(cond: torch.Tensor, uncond: torch.Tensor, cfg: float) -> torch.Tensor:
    base = uncond * (_dot(cond, uncond) / (_dot(uncond, uncond) + 1e-8))
    return base + cfg * (cond - base)


def projected_cfg(cond: torch.Tensor, difference: torch.Tensor, cfg: float) -> torch.Tensor:
    return cond + (cfg - 1) * (
        difference - cond * (_dot(difference, cond) / (_dot(cond, cond) + 1e-12))
    )


def solve(velocity, x: torch.Tensor, plan, cfg: float, sampler: str, use_cfg_zero_star: bool = True):
    """Integrate ``x`` [B, P, C] from noise to data.

    ``velocity(i, x)`` returns the conditional velocity when ``cfg == 1`` and the
    concatenated [conditional; unconditional] velocity when guidance is active.
    """
    cfg = float(cfg)
    two_branch = cfg != 1.0
    b = x.shape[0]
    momentum = None
    prev_v = prev_dt = None
    prev_cond = prev_uncond = None
    prev_projected = None
    for i, (_, dt, projected) in enumerate(plan):
        pred = velocity(i, x)
        cond = pred[:b] if two_branch else pred
        uncond = pred[b:] if two_branch else None
        if not two_branch:
            v = cond
        elif not projected:
            if use_cfg_zero_star:
                v = rescaled_cfg(cond, uncond, cfg)
            else:
                v = uncond + cfg * (cond - uncond)
        elif sampler == "euler":
            diff = cond - uncond
            momentum = diff if momentum is None else torch.add(diff, momentum, alpha=-0.5)
            v = projected_cfg(cond, momentum, cfg)
        else:
            v = projected_cfg(cond, (cond - uncond) / 1.5, cfg)
            if prev_v is not None and not prev_projected:
                prev_v = projected_cfg(
                    prev_cond, (prev_cond - prev_uncond) / 1.5, cfg
                )
        if sampler == "euler" or prev_v is None:
            x = torch.sub(x, v, alpha=dt)
        else:
            ratio = dt / (2 * prev_dt)
            x = x - dt * ((1 + ratio) * v - ratio * prev_v)
        prev_v = v
        prev_dt = dt
        prev_projected = projected
        if two_branch:
            prev_cond, prev_uncond = cond, uncond
    return x

"""Helpers for notebook 06 (harder settings and a stronger baseline).

    interpolate_missing   test-time gap filling, the "why not just fill in the joints?" baseline
    then                  chain two (x, mask) transforms, e.g. a corruption followed by interpolation
    missing_fraction      share of joint observations per clip that the mask marks as missing
    mcnemar               exact McNemar test on two models' paired predictions
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.stats import binomtest


def interpolate_missing(x: torch.Tensor, mask: torch.Tensor):
    """Fill missing joints by linear interpolation over time, per joint.

    x (N, 2, T, V), mask (N, T, V) with True = observed.
    A gap between two observed frames is filled linearly, a gap at the start
    or end of the clip copies the nearest observed frame. A joint that is never
    observed in the clip cannot be filled and stays at (0, 0), still marked
    missing. Every filled entry is marked observed in the returned mask, which
    is what a gap-filling preprocessor would hand to the model.
    """
    n, c, t, v = x.shape
    m = mask.permute(0, 2, 1)                                   # (N, V, T)
    steps = torch.arange(t, device=x.device).expand(n, v, t)
    prev = torch.where(m, steps, torch.full_like(steps, -1)).cummax(-1).values
    nxt = torch.where(m, steps, torch.full_like(steps, t)).flip(-1).cummin(-1).values.flip(-1)
    has_prev, has_next = prev >= 0, nxt < t

    xv = x.permute(0, 1, 3, 2)                                  # (N, 2, V, T)
    idx_p = prev.clamp(min=0).unsqueeze(1).expand(n, c, v, t)
    idx_n = nxt.clamp(max=t - 1).unsqueeze(1).expand(n, c, v, t)
    xp, xn = xv.gather(-1, idx_p), xv.gather(-1, idx_n)
    w = ((steps - prev).float() / (nxt - prev).clamp(min=1).float()).unsqueeze(1)

    both, only_p, only_n = (has_prev & has_next).unsqueeze(1), has_prev.unsqueeze(1), has_next.unsqueeze(1)
    filled = torch.where(both, xp + (xn - xp) * w, torch.where(only_p, xp, torch.where(only_n, xn, xv)))
    new_mask = (has_prev | has_next).permute(0, 2, 1)
    return filled.permute(0, 1, 3, 2).contiguous(), new_mask.contiguous()


def then(first, second):
    """Compose two (x, mask) -> (x, mask) transforms; either may be None."""
    def tf(x, mask):
        if first is not None:
            x, mask = first(x, mask)
        if second is not None:
            x, mask = second(x, mask)
        return x, mask
    return tf


def missing_fraction(mask: torch.Tensor) -> np.ndarray:
    """Per-clip share of (frame, joint) entries marked missing."""
    return (1 - mask.float().mean(dim=(1, 2))).cpu().numpy()


def mcnemar(pred_a: np.ndarray, pred_b: np.ndarray, true: np.ndarray):
    """Exact McNemar test. Returns (only_a_right, only_b_right, p_value)."""
    b = int(((pred_a == true) & (pred_b != true)).sum())
    c = int(((pred_a != true) & (pred_b == true)).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, p


def pooled_p(only_a_right: int, only_b_right: int) -> float:
    """Exact McNemar p-value from disagreement counts pooled over seeds."""
    n = only_a_right + only_b_right
    return binomtest(only_a_right, n, 0.5).pvalue if n else 1.0

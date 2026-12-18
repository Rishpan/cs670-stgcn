"""Synthetic test-time corruptions for the robustness experiments.

Every corruption takes a batch (x (N, 2, T, V), mask (N, T, V)) and returns a
damaged copy. A joint that gets hidden is handled the same way as a joint
that was missing in the raw data: its coordinates become 0 and its mask
False. Gated models read the mask, ungated models only see the zeros.

All randomness comes from a seeded torch.Generator on the CPU, so as long as
the test loader is not shuffled, every model is evaluated on exactly the
same damaged skeletons.

Severity levels (0 = clean)
    jitter            Gaussian noise on visible joints, sigma in torso lengths
    limb_dropout      number of whole limbs hidden for the entire clip
    frame_occlusion   fraction of the clip covered by one occlusion window,
                      inside which each joint is hidden with probability 0.5
"""

from __future__ import annotations

import torch

# Penn joint order: limbs are (elbow, wrist) and (knee, ankle).
LIMBS = {
    "l_arm": [3, 5],
    "r_arm": [4, 6],
    "l_leg": [9, 11],
    "r_leg": [10, 12],
}

SEVERITIES = {
    "jitter": [0.0, 0.05, 0.1, 0.2, 0.3],
    "limb_dropout": [0, 1, 2, 3],
    "frame_occlusion": [0.0, 0.2, 0.4, 0.6, 0.8],
}


def _hide(x, mask, hidden):
    """Hide joints where `hidden` (N, T, V) is True."""
    hidden = hidden.to(mask.device)
    return x.masked_fill(hidden[:, None], 0.0), mask & ~hidden


def jitter(x, mask, sigma, g):
    if sigma <= 0:
        return x, mask
    noise = torch.randn(x.shape, generator=g).to(x.device) * sigma
    return x + noise * mask[:, None].float(), mask


def limb_dropout(x, mask, num_limbs, g):
    num_limbs = int(num_limbs)
    if num_limbs <= 0:
        return x, mask
    n, _, t, v = x.shape
    limbs = list(LIMBS.values())
    hidden = torch.zeros(n, t, v, dtype=torch.bool)
    for i in range(n):
        for k in torch.randperm(len(limbs), generator=g)[:num_limbs].tolist():
            hidden[i, :, limbs[k]] = True
    return _hide(x, mask, hidden)


def frame_occlusion(x, mask, fraction, g, joint_prob=0.5):
    if fraction <= 0:
        return x, mask
    n, _, t, v = x.shape
    length = max(1, round(fraction * t))
    starts = torch.randint(0, t - length + 1, (n,), generator=g)
    picked = torch.rand(n, v, generator=g) < joint_prob
    hidden = torch.zeros(n, t, v, dtype=torch.bool)
    for i in range(n):
        s = int(starts[i])
        hidden[i, s:s + length] = picked[i]
    return _hide(x, mask, hidden)


CORRUPTIONS = {
    "jitter": jitter,
    "limb_dropout": limb_dropout,
    "frame_occlusion": frame_occlusion,
}


def make_transform(name: str, severity: float, seed: int = 0):
    """Return a (x, mask) -> (x, mask) function for one corruption setting.

    Create a fresh transform for each model you evaluate so they all start
    from the same random state.
    """
    fn = CORRUPTIONS[name]
    g = torch.Generator().manual_seed(seed)

    def transform(x, mask):
        return fn(x.clone(), mask.clone(), severity, g)

    return transform

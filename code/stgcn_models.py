"""ST-GCN backbone, input streams and multi-stream wrapper.

Layout of a batch throughout this file
    x     (N, C, T, V)   C coordinates, T=64 frames, V=13 joints
    mask  (N, T, V)      True where the value is real (not missing)

Pieces
    tree            parent of each joint in the shared 13-joint skeleton
    make_streams    joint / bone / motion inputs, optionally visibility-gated
    VisibilityAttention  masked spatial + temporal attention pooling
    STGCN           MMAction2 ST-GCN backbone + pooling + linear head
    MultiStream     one STGCN per stream, fused by sum or learned weights
    MODEL_PRESETS   the configurations used in the ablation table
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import preprocess as P

# ----------------------------------------------------------------------------
# Graph
# ----------------------------------------------------------------------------

ROOT = 7  # left hip. Its partner (right hip) hangs directly off it.


def _bfs_tree(edges, num_nodes, root):
    neighbors = {v: [] for v in range(num_nodes)}
    for a, b in edges:
        neighbors[a].append(b)
        neighbors[b].append(a)
    parent, depth = {root: root}, {root: 0}
    queue = deque([root])
    while queue:
        v = queue.popleft()
        for u in neighbors[v]:
            if u not in parent:
                parent[u], depth[u] = v, depth[v] + 1
                queue.append(u)
    return [parent[v] for v in range(num_nodes)], [depth[v] for v in range(num_nodes)]


PARENTS, DEPTH = _bfs_tree(P.EDGES, P.NUM_JOINTS, ROOT)


# ----------------------------------------------------------------------------
# Input streams
# ----------------------------------------------------------------------------

STREAMS = ("joint", "bone", "motion")


def make_streams(x, mask, streams=STREAMS, gate=True):
    """Build each input stream and its own validity mask.

    x (N, 2, T, V) with missing joints already 0, mask (N, T, V) bool.

    joint   the coordinates themselves
    bone    joint minus its parent joint (limb direction and length)
    motion  joint at t+1 minus joint at t

    With gate=True a bone only exists when both of its joints are visible and
    a motion value only when the joint is visible in both frames. Everything
    else is zeroed. With gate=False the differences are taken naively, so a
    joint that drops to (0, 0) creates the large fake jumps described in the
    proposal. That is how standard multi-stream models behave and it is the
    comparison point for the gated model.
    """
    out = {}
    m = mask.float().unsqueeze(1)  # (N, 1, T, V)
    parents = torch.as_tensor(PARENTS, device=x.device)

    for s in streams:
        if s == "joint":
            feat, valid = x, mask
        elif s == "bone":
            feat = x - x[..., parents]
            valid = mask & mask[..., parents]
            feat[..., ROOT] = 0  # the root has no parent
        elif s == "motion":
            feat = torch.zeros_like(x)
            feat[:, :, :-1] = x[:, :, 1:] - x[:, :, :-1]
            valid = torch.zeros_like(mask)
            valid[:, :-1] = mask[:, 1:] & mask[:, :-1]
        else:
            raise ValueError(f"Unknown stream '{s}'")

        if gate:
            feat = feat * valid.float().unsqueeze(1)
        out[s] = (feat, valid)
    return out


# ----------------------------------------------------------------------------
# ST-GCN (OpenMMLab MMAction2 backbone)
# ----------------------------------------------------------------------------

def mmaction_layout() -> dict:
    """Our 13-joint graph in the format MMAction2's Graph class expects.

    `inward` lists each bone pointing toward the body center, and `center`
    is the joint the spatial partitioning measures distance from.
    """
    inward = []
    for a, b in P.EDGES:
        near, far = (a, b) if DEPTH[a] <= DEPTH[b] else (b, a)
        inward.append((far, near))
    return {"num_node": P.NUM_JOINTS, "inward": inward, "center": ROOT}


class VisibilityAttention(nn.Module):
    """Spatial + temporal attention pooling over the backbone's feature map.

    Spatial attention scores each joint (which body parts matter for this
    action), temporal attention scores each frame (which moments matter).
    The final feature is the feature map averaged with weight
    spatial[v] * temporal[t] at every (frame, joint).

    When a mask is given, entries that were never observed get no weight at
    all, so a joint that dropped out (and the fake spike it would otherwise
    create) cannot attract attention. With mask=None every entry is eligible,
    which is the standard, ungated behaviour.
    """

    def __init__(self, channels: int, hidden: int | None = None):
        super().__init__()
        hidden = hidden or max(channels // 4, 16)
        self.spatial = nn.Sequential(nn.Linear(channels, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.temporal = nn.Sequential(nn.Linear(channels, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, f, mask=None):
        """f (N, C, T, V), mask (N, T, V) bool or None -> pooled (N, C), spatial (N, V), temporal (N, T)."""
        n, c, t, v = f.shape
        if mask is None:
            mask = torch.ones(n, t, v, dtype=torch.bool, device=f.device)
        else:
            mask = mask.clone()
            mask[~mask.flatten(1).any(1)] = True  # nothing visible at all: fall back to everything
        m = mask.float()

        # Describe each joint by its average over the frames where it was seen,
        # and each frame by its average over the joints that were seen in it.
        joint_feat = (f * m[:, None]).sum(2) / m.sum(1)[:, None].clamp(min=1)  # (N, C, V)
        frame_feat = (f * m[:, None]).sum(3) / m.sum(2)[:, None].clamp(min=1)  # (N, C, T)
        s_logit = self.spatial(joint_feat.transpose(1, 2)).squeeze(-1)        # (N, V)
        t_logit = self.temporal(frame_feat.transpose(1, 2)).squeeze(-1)       # (N, T)

        s_logit = s_logit.masked_fill(~mask.any(1), float("-inf"))
        t_logit = t_logit.masked_fill(~mask.any(2), float("-inf"))
        spatial, temporal = s_logit.softmax(-1), t_logit.softmax(-1)

        w = temporal[:, :, None] * spatial[:, None, :] * m                   # (N, T, V)
        w = w / w.sum(dim=(1, 2), keepdim=True).clamp(min=1e-8)
        pooled = (f * w[:, None]).sum(dim=(2, 3))
        return pooled, spatial, temporal


def downsample_mask(mask, t_out):
    """(N, T, V) -> (N, t_out, V). A coarse step counts as observed when at
    least half of the frames it covers were observed."""
    n, t, v = mask.shape
    k = t // t_out
    return mask[:, : k * t_out].float().view(n, t_out, k, v).mean(2) >= 0.5


class STGCN(nn.Module):
    """MMAction2 ST-GCN backbone with fresh weights and a linear head.

    Backbone settings are MMAction2's defaults (10 stages, 64 -> 128 -> 256
    channels, frames halved at stages 5 and 8, spatial partitioning), except
    for our 13-joint graph and 2 input channels (x, y).

    attention=False pools by plain averaging (the original ST-GCN head).
    attention=True pools with VisibilityAttention. The weights from the last
    forward pass are kept in `last_attention` for visualization.
    """

    def __init__(self, num_classes, in_channels=2, dropout=0.0, num_stages=10,
                 attention=False, **backbone_kwargs):
        super().__init__()
        from mmaction_stgcn import STGCN as MMSTGCN

        self.backbone = MMSTGCN(
            graph_cfg=dict(layout=mmaction_layout(), mode="stgcn_spatial"),
            in_channels=in_channels,
            num_stages=num_stages,
            tcn_dropout=dropout,
            **backbone_kwargs,
        )
        self.backbone.init_weights()
        self.out_channels = self.backbone.base_channels * self.backbone.ch_ratio ** len(
            self.backbone.inflate_stages)
        self.attention = VisibilityAttention(self.out_channels) if attention else None
        self.fc = nn.Linear(self.out_channels, num_classes)
        self.last_attention = None

    def features(self, x):
        """(N, C, T, V) -> (N, C', T', V) feature map before pooling."""
        x = x.permute(0, 2, 3, 1).unsqueeze(1).contiguous()  # (N, M=1, T, V, C)
        return self.backbone(x)[:, 0]                          # (N, C', T', V)

    def forward(self, x, mask=None):
        f = self.features(x)
        if self.attention is None:
            return self.fc(f.mean(dim=(2, 3)))
        m = downsample_mask(mask, f.shape[2]) if mask is not None else None
        pooled, spatial, temporal = self.attention(f, m)
        self.last_attention = {"spatial": spatial.detach(), "temporal": temporal.detach()}
        return self.fc(pooled)


# ----------------------------------------------------------------------------
# Multi-stream
# ----------------------------------------------------------------------------

class MultiStream(nn.Module):
    """One ST-GCN backbone per input stream, combined into one prediction.

    gate       visibility-aware: gated bone/motion inputs AND masked attention.
               The ungated twin sees the same zero-filled skeletons but never
               the mask, exactly like a standard multi-stream model.
    fusion     "sum" adds the stream scores (2s-AGCN style). "learned" mixes
               them with softmax(stream_weights), trained end to end, so the
               learned weights show how much the model trusts each stream.
    attention  spatial + temporal attention pooling in every stream.
    """

    def __init__(self, num_classes, streams=STREAMS, gate=False, fusion="sum",
                 attention=False, **stgcn_kwargs):
        super().__init__()
        self.streams, self.gate, self.fusion = tuple(streams), gate, fusion
        self.nets = nn.ModuleDict({
            s: STGCN(num_classes, attention=attention, **stgcn_kwargs) for s in self.streams
        })
        if fusion == "learned":
            self.stream_weights = nn.Parameter(torch.zeros(len(self.streams)))
        elif fusion != "sum":
            raise ValueError(f"Unknown fusion '{fusion}'")

    def stream_logits(self, x, mask):
        """(S, N, num_classes) scores, one row per stream."""
        inputs = make_streams(x, mask, self.streams, self.gate)
        return torch.stack([
            self.nets[s](feat, valid if self.gate else None) for s, (feat, valid) in inputs.items()
        ])

    def fusion_weights(self):
        if self.fusion == "learned":
            return self.stream_weights.softmax(0)
        return torch.ones(len(self.streams), device=next(self.parameters()).device)

    def fuse(self, logits):
        return (self.fusion_weights()[:, None, None] * logits).sum(0)

    def forward(self, x, mask):
        return self.fuse(self.stream_logits(x, mask))

    def attention_maps(self):
        """{stream: {"spatial": (N, V'), "temporal": (N, T')}} from the last forward pass."""
        return {s: net.last_attention for s, net in self.nets.items() if net.last_attention}


MODEL_PRESETS = {
    # Ablation config 1. Plain ST-GCN on joint positions.
    "single": dict(streams=("joint",), gate=False, fusion="sum", attention=False),
    # Config 2 (scratch) and config 3 (NTU pretrained). Standard three-stream
    # model with attention and learned fusion, no visibility information.
    "multi": dict(streams=STREAMS, gate=False, fusion="learned", attention=True),
    # Config 4. Identical architecture, plus visibility gating everywhere.
    "multi_gated": dict(streams=STREAMS, gate=True, fusion="learned", attention=True),
}


def build_model(name: str, num_classes: int, **kwargs) -> nn.Module:
    """Build one of MODEL_PRESETS. Extra kwargs override the preset or go to STGCN."""
    if name not in MODEL_PRESETS:
        raise ValueError(f"Unknown model '{name}', choose from {list(MODEL_PRESETS)}")
    return MultiStream(num_classes, **{**MODEL_PRESETS[name], **kwargs})


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

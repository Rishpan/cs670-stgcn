"""ST-GCN backbone, input streams and multi-stream wrapper.

Layout of a batch throughout this file
    x     (N, C, T, V)   C coordinates, T=64 frames, V=13 joints
    mask  (N, T, V)      True where the value is real (not missing)

Pieces
    Graph           adjacency matrix of the shared 13-joint skeleton
    make_streams    joint / bone / motion inputs, optionally visibility-gated
    STGCN           single-stream network (the baseline)
    MultiStream     one STGCN per stream, scores fused by summing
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


def build_adjacency(edges=P.EDGES, num_nodes=P.NUM_JOINTS) -> torch.Tensor:
    """ST-GCN "spatial" partitioning into 3 neighbor groups.

        A[0]  the joint itself
        A[1]  neighbors closer to the body center (e.g. elbow -> shoulder)
        A[2]  neighbors further from the center (e.g. shoulder -> elbow)

    A[k, v, w] = weight with which joint v feeds joint w. Columns are
    normalized so each joint averages over its neighbors in a group.
    """
    A = np.zeros((3, num_nodes, num_nodes), dtype=np.float32)
    A[0] = np.eye(num_nodes)
    for a, b in edges:
        if DEPTH[a] == DEPTH[b]:  # same distance from center, use both groups
            A[1, a, b] = A[1, b, a] = A[2, a, b] = A[2, b, a] = 1
            continue
        near, far = (a, b) if DEPTH[a] < DEPTH[b] else (b, a)
        A[1, near, far] = 1  # far joint receives from the nearer one
        A[2, far, near] = 1  # near joint receives from the further one
    col = A.sum(axis=1, keepdims=True)
    A = np.divide(A, col, out=np.zeros_like(A), where=col > 0)
    return torch.from_numpy(A)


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
# ST-GCN
# ----------------------------------------------------------------------------

class GraphConv(nn.Module):
    """Spatial graph convolution with a learnable weight on every edge."""

    def __init__(self, c_in, c_out, A: torch.Tensor):
        super().__init__()
        self.register_buffer("A", A)
        self.edge_importance = nn.Parameter(torch.ones_like(A))
        self.conv = nn.Conv2d(c_in, c_out * A.shape[0], kernel_size=1)
        self.k = A.shape[0]

    def forward(self, x):
        n, _, t, v = x.shape
        x = self.conv(x).view(n, self.k, -1, t, v)
        return torch.einsum("nkctv,kvw->nctw", x, self.A * self.edge_importance)


class STGCNBlock(nn.Module):
    """Graph conv over joints, then temporal conv over frames, with a residual."""

    def __init__(self, c_in, c_out, A, stride=1, dropout=0.0, residual=True, t_kernel=9):
        super().__init__()
        self.gcn = GraphConv(c_in, c_out, A)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, (t_kernel, 1), (stride, 1), ((t_kernel - 1) // 2, 0)),
            nn.BatchNorm2d(c_out),
            nn.Dropout(dropout, inplace=True),
        )
        if not residual:
            self.residual = lambda x: 0
        elif c_in == c_out and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, (stride, 1)), nn.BatchNorm2d(c_out)
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.tcn(self.gcn(x)) + self.residual(x))


class STGCN(nn.Module):
    """Compact ST-GCN (6 blocks instead of the original 10, sized for Colab).

    Channels 64 -> 128 -> 256, halving the frames at each width change
    (64 -> 32 -> 16 frames). About 2M parameters per stream.
    """

    def __init__(
        self,
        num_classes,
        in_channels=2,
        channels=(64, 64, 128, 128, 256, 256),
        dropout=0.3,
        num_nodes=P.NUM_JOINTS,
    ):
        super().__init__()
        A = build_adjacency()
        self.data_bn = nn.BatchNorm1d(in_channels * num_nodes)
        blocks, c_prev = [], in_channels
        for i, c in enumerate(channels):
            stride = 2 if i > 0 and c != channels[i - 1] else 1
            blocks.append(STGCNBlock(c_prev, c, A, stride=stride,
                                     dropout=dropout if i > 0 else 0.0, residual=i > 0))
            c_prev = c
        self.blocks = nn.ModuleList(blocks)
        self.fc = nn.Linear(c_prev, num_classes)
        self.out_channels = c_prev

    def features(self, x):
        """(N, C, T, V) -> (N, C', T', V) feature map before pooling."""
        n, c, t, v = x.shape
        x = self.data_bn(x.permute(0, 3, 1, 2).reshape(n, v * c, t))
        x = x.view(n, v, c, t).permute(0, 2, 3, 1).contiguous()
        for block in self.blocks:
            x = block(x)
        return x

    def forward(self, x, mask=None):
        return self.fc(self.features(x).mean(dim=(2, 3)))


# ----------------------------------------------------------------------------
# Multi-stream
# ----------------------------------------------------------------------------

class MultiStream(nn.Module):
    """One STGCN per stream. Training uses each stream's own loss, prediction
    sums the streams' scores (the standard 2s/3s-AGCN recipe)."""

    def __init__(self, num_classes, streams=STREAMS, gate=False, **stgcn_kwargs):
        super().__init__()
        self.streams, self.gate = tuple(streams), gate
        self.nets = nn.ModuleDict({s: STGCN(num_classes, **stgcn_kwargs) for s in self.streams})

    def stream_logits(self, x, mask):
        """(S, N, num_classes) scores, one row per stream."""
        inputs = make_streams(x, mask, self.streams, self.gate)
        return torch.stack([self.nets[s](*inputs[s]) for s in self.streams])

    def forward(self, x, mask):
        return self.stream_logits(x, mask).sum(dim=0)


def build_model(name: str, num_classes: int, **kwargs) -> nn.Module:
    """Model registry used by the training script and the ablation table.

    single        joint stream only (ablation config 1)
    multi         joint + bone + motion, naive differences (config 2, and 3 with NTU pretraining)
    multi_gated   same, with visibility-gated streams (starting point for config 4)
    """
    if name == "single":
        return MultiStream(num_classes, streams=("joint",), gate=False, **kwargs)
    if name == "multi":
        return MultiStream(num_classes, streams=STREAMS, gate=False, **kwargs)
    if name == "multi_gated":
        return MultiStream(num_classes, streams=STREAMS, gate=True, **kwargs)
    raise ValueError(f"Unknown model '{name}'")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

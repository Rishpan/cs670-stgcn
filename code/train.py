"""Training and evaluation loop shared by every experiment.

    cfg = TrainConfig(model="single", epochs=60)
    model, summary = run(cfg, "penn_train.pt", "penn_test.pt", out_dir)

Pretrain then fine-tune
    run(TrainConfig(model="multi_gated", max_per_class=100, run_name="ntu_gated"),
        "ntu_train.pt", "ntu_test.pt", out_dir)
    run(TrainConfig(model="multi_gated", init_from=f"{out_dir}/ntu_gated/best.pt"),
        "penn_train.pt", "penn_test.pt", out_dir)

Saves best.pt (highest validation macro-F1), last.pt and a JSON summary
(config, per-epoch history, test top-1 and macro-F1 of the best checkpoint)
to out_dir/<run_name>/.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

import stgcn_models as M

# Left/right joint pairs in Penn order, swapped when a skeleton is mirrored.
_FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11]


@dataclass
class TrainConfig:
    model: str = "single"          # single | multi | multi_gated (see stgcn_models.MODEL_PRESETS)
    epochs: int = 60
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    dropout: float = 0.3
    val_fraction: float = 0.1      # held out from train to watch overfitting
    augment: bool = True
    num_workers: int = 2
    seed: int = 0
    run_name: str = ""
    init_from: str = ""            # checkpoint to fine-tune from (NTU pretraining)
    max_per_class: int = 0         # cap clips per class before splitting (0 = all), e.g. 100 for NTU
    train_fraction: float = 1.0    # keep this share of each class's training clips (low-data runs)
    extra: dict = field(default_factory=dict)

    def name(self) -> str:
        return self.run_name or f"{self.model}_seed{self.seed}"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def load_split(path, max_per_class: int = 0, seed: int = 0):
    """Load a processed .pt file as a TensorDataset of (x, y, mask).

    max_per_class > 0 keeps a random, class-balanced subset of that size.
    """
    d = torch.load(path, weights_only=False)
    x, y, mask = d["x"][..., 0], d["y"], d["mask"]  # drop M=1 -> x (N, 2, T, V)
    if max_per_class > 0:
        rng = np.random.default_rng(seed)
        keep = []
        for c in y.unique().tolist():
            idx = (y == c).nonzero().flatten().numpy()
            keep += rng.permutation(idx)[:max_per_class].tolist()
        keep = torch.tensor(sorted(keep))
        x, y, mask = x[keep], y[keep], mask[keep]
    return TensorDataset(x, y, mask), d["classes"]


def stratified_split(labels: torch.Tensor, fraction: float, seed: int):
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for c in labels.unique().tolist():
        idx = (labels == c).nonzero().flatten().numpy()
        rng.shuffle(idx)
        k = max(1, int(round(len(idx) * fraction))) if fraction > 0 else 0
        val_idx += idx[:k].tolist()
        train_idx += idx[k:].tolist()
    return train_idx, val_idx


def augment(x, mask):
    """Random rotation (+-15 deg), scale (0.9-1.1) and left/right mirror.

    Missing joints stay at exactly 0 because every transform is linear
    around the origin (the hip center).
    """
    n = x.shape[0]
    theta = (torch.rand(n, device=x.device) - 0.5) * (math.pi / 6)
    scale = 0.9 + 0.2 * torch.rand(n, device=x.device)
    cos, sin = torch.cos(theta) * scale, torch.sin(theta) * scale
    rot = torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)  # (N, 2, 2)
    x = torch.einsum("nij,njtv->nitv", rot, x)

    flip = torch.rand(n, device=x.device) < 0.5
    if flip.any():
        x[flip] = x[flip][..., _FLIP]
        x[flip, 0] = -x[flip, 0]
        mask = mask.clone()
        mask[flip] = mask[flip][..., _FLIP]
    return x, mask


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------

def macro_f1(pred: np.ndarray, true: np.ndarray, num_classes: int) -> float:
    f1s = []
    for c in range(num_classes):
        tp = np.sum((pred == c) & (true == c))
        fp = np.sum((pred == c) & (true != c))
        fn = np.sum((pred != c) & (true == c))
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


@torch.no_grad()
def evaluate(model, loader, device, num_classes, transform=None):
    """Top-1 accuracy and macro-F1. `transform(x, mask)` lets the corruption
    experiments damage the test skeletons on the fly."""
    model.eval()
    preds, trues = [], []
    for x, y, mask in loader:
        x, mask = x.to(device), mask.to(device)
        if transform is not None:
            x, mask = transform(x, mask)
        preds.append(model(x, mask).argmax(1).cpu())
        trues.append(y)
    pred, true = torch.cat(preds).numpy(), torch.cat(trues).numpy()
    return {"top1": float((pred == true).mean()), "macro_f1": macro_f1(pred, true, num_classes),
            "pred": pred, "true": true}


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------

def _loss(model, x, y, mask, label_smoothing):
    """Average of each stream's own loss plus the loss of the fused prediction.

    The per-stream terms make every backbone useful on its own, the fused
    term is what trains the learned fusion weights.
    """
    logits = model.stream_logits(x, mask)  # (S, N, K)
    per_stream = sum(F.cross_entropy(l, y, label_smoothing=label_smoothing) for l in logits) / len(logits)
    if len(logits) == 1:
        return per_stream
    return per_stream + F.cross_entropy(model.fuse(logits), y, label_smoothing=label_smoothing)


def run(cfg: TrainConfig, train_path, test_path, out_dir, device=None, verbose=True):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    full_train, classes = load_split(train_path, cfg.max_per_class, cfg.seed)
    test_ds, _ = load_split(test_path)
    tr_idx, val_idx = stratified_split(full_train.tensors[1], cfg.val_fraction, cfg.seed)
    if cfg.train_fraction < 1.0:
        labels = full_train.tensors[1][tr_idx]
        keep, _ = stratified_split(labels, 1.0 - cfg.train_fraction, cfg.seed + 1)
        tr_idx = [tr_idx[i] for i in keep]
    train_ds = Subset(full_train, tr_idx)
    num_classes = len(classes)

    kw = dict(num_workers=cfg.num_workers, pin_memory=device == "cuda")
    train_loader = DataLoader(train_ds, cfg.batch_size, shuffle=True,
                              drop_last=len(train_ds) > cfg.batch_size, **kw)
    val_loader = DataLoader(Subset(full_train, val_idx), 256, **kw) if val_idx else None
    test_loader = DataLoader(test_ds, 256, **kw)

    model = M.build_model(cfg.model, num_classes, dropout=cfg.dropout).to(device)
    if cfg.init_from:
        load_backbone(model, cfg.init_from)
    # The 3 fusion weights get a 10x learning rate and no weight decay, otherwise
    # they barely move from equal weighting and say nothing about the streams.
    fusion = [p for n, p in model.named_parameters() if n == "stream_weights"]
    others = [p for n, p in model.named_parameters() if n != "stream_weights"]
    groups = [{"params": others}]
    if fusion:
        groups.append({"params": fusion, "lr": cfg.lr * 10, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * len(train_loader)
    warmup = max(1, int(0.1 * steps))  # linear warmup for 10% of training, then cosine decay to 0

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    if verbose:
        print(f"[{cfg.name()}] {M.count_parameters(model) / 1e6:.2f}M params, "
              f"{len(train_ds)} train / {len(val_idx)} val / {len(test_ds)} test, {device}")

    history, start = [], time.time()
    best = {"val_f1": -1.0, "epoch": cfg.epochs, "state": None}
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total, correct, seen = 0.0, 0, 0
        for x, y, mask in train_loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            if cfg.augment:
                x, mask = augment(x, mask)
            loss = _loss(model, x, y, mask, cfg.label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(y)
            seen += len(y)

        row = {"epoch": epoch, "loss": total / seen}
        if val_loader:
            v = evaluate(model, val_loader, device, num_classes)
            row.update(val_top1=v["top1"], val_f1=v["macro_f1"])
            # Best checkpoint = highest validation macro-F1 (ties go to the later epoch).
            if v["macro_f1"] >= best["val_f1"]:
                best = {"val_f1": v["macro_f1"], "epoch": epoch,
                        "state": {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}}
            if verbose and (epoch % 5 == 0 or epoch == cfg.epochs):
                print(f"  epoch {epoch:3d}  loss {row['loss']:.3f}  val top-1 {v['top1']:.3f}  "
                      f"val F1 {v['macro_f1']:.3f}  ({time.time() - start:.0f}s)")
        history.append(row)

    run_dir = Path(out_dir) / cfg.name()
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {"config": asdict(cfg), "classes": classes}
    torch.save({**meta, "epoch": cfg.epochs, "state_dict": model.state_dict()}, run_dir / "last.pt")
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    torch.save({**meta, "epoch": best["epoch"], "state_dict": model.state_dict()}, run_dir / "best.pt")

    # The test set is only touched once, with the best-on-validation model.
    test = evaluate(model, test_loader, device, num_classes)
    if verbose:
        print(f"[{cfg.name()}] best epoch {best['epoch']} (val F1 {best['val_f1']:.3f})  "
              f"TEST top-1 {test['top1']:.4f}  macro-F1 {test['macro_f1']:.4f}")

    if hasattr(model, "stream_weights"):
        weights = model.fusion_weights().detach().cpu().tolist()
        meta["fusion_weights"] = dict(zip(model.streams, weights))
        if verbose:
            print("  learned stream weights", {k: round(v, 3) for k, v in meta["fusion_weights"].items()})
    summary = {**meta, "history": history, "best_epoch": best["epoch"],
               "test_top1": test["top1"], "test_macro_f1": test["macro_f1"],
               "minutes": (time.time() - start) / 60}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    np.save(run_dir / "test_predictions.npy", np.stack([test["pred"], test["true"]]))
    return model, summary


def load_run(run_dir, which="best.pt", device="cpu"):
    """Rebuild a trained model from out_dir/<run_name>/ for evaluation."""
    ckpt = torch.load(Path(run_dir) / which, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = M.build_model(cfg["model"], len(ckpt["classes"]), dropout=cfg["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def load_backbone(model, checkpoint_path):
    """Copy every pretrained weight except the classifier heads (class counts differ)."""
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
    state = {k: v for k, v in state.items() if ".fc." not in k}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"  loaded backbone from {checkpoint_path} "
          f"({len(state)} tensors, new heads: {[k for k in missing]})")

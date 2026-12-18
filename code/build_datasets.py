"""Build the training files for NTU RGB+D and Penn Action.

Run in Colab after mounting Drive. Every output .pt file has the same format

    x        float32 (N, 2, 64, 13, 1)   normalized coordinates, missing joints = 0
    mask     bool    (N, 64, 13)         True = joint visible
    y        int64   (N,)                class index into `classes`
    classes  list[str]
    names    list[str]                   source clip for each row (for debugging)
"""

from __future__ import annotations

import random
import shutil
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

import preprocess as P


def _save(path: Path, xs, masks, ys, classes, names) -> None:
    if not ys:
        print(f"  nothing to save for {path.name}")
        return
    torch.save(
        {
            "x": torch.from_numpy(np.stack(xs)),
            "mask": torch.from_numpy(np.stack(masks)),
            "y": torch.tensor(ys, dtype=torch.long),
            "classes": list(classes),
            "names": list(names),
        },
        path,
    )
    counts = np.bincount(ys, minlength=len(classes))
    print(f"  saved {path.name}: {len(ys)} clips, per class min {counts.min()} / max {counts.max()}")


# ----------------------------------------------------------------------------
# NTU
# ----------------------------------------------------------------------------

def build_ntu(
    zip_path: str | Path,
    out_dir: str | Path,
    train_per_class: int = 150,
    test_per_class: int = 50,
    visible_states=P.NTU_VISIBLE_STATES,
    seed: int = 42,
) -> None:
    """Class-balanced single-person NTU subset with the standard cross-subject split."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    with ZipFile(zip_path) as archive:
        by_split = {"train": defaultdict(list), "test": defaultdict(list)}
        for name in archive.namelist():
            if not P.is_single_person_ntu(name):
                continue
            meta = P.parse_ntu_name(name)
            split = "train" if meta["subject"] in P.NTU_TRAIN_SUBJECTS else "test"
            by_split[split][meta["action"]].append(name)

        actions = sorted(set(by_split["train"]) | set(by_split["test"]))
        classes = [f"A{a:03d}" for a in actions]
        quotas = {"train": train_per_class, "test": test_per_class}

        for split, per_class in quotas.items():
            xs, masks, ys, names = [], [], [], []
            skipped = 0
            start = time.time()
            for label, action in enumerate(actions):
                candidates = list(by_split[split][action])
                rng.shuffle(candidates)
                kept = 0
                for name in candidates:
                    if kept == per_class:
                        break
                    result = P.preprocess_ntu(archive.read(name), visible_states)
                    if result is None:
                        skipped += 1
                        continue
                    xs.append(result[0]); masks.append(result[1])
                    ys.append(label); names.append(Path(name).name)
                    kept += 1
                if kept < per_class:
                    print(f"  warning: {split} A{action:03d} has only {kept} usable clips")
                if (label + 1) % 7 == 0:
                    print(f"  {split}: {label + 1}/{len(actions)} classes, "
                          f"{len(ys)} clips, {time.time() - start:.0f}s")
            print(f"  {split}: skipped {skipped} unusable clips")
            _save(out_dir / f"ntu_{split}.pt", xs, masks, ys, classes, names)


# ----------------------------------------------------------------------------
# Penn Action
# ----------------------------------------------------------------------------

def extract_penn_labels(tar_path: str | Path, labels_dir: str | Path) -> Path:
    """Pull only the label .mat files out of Penn_Action.tar.gz (skips the frames).

    The archive has to be streamed end to end, so this takes a few minutes.
    Copying it from Drive to local disk first makes it much faster.
    """
    tar_path, labels_dir = Path(tar_path), Path(labels_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)
    if len(list(labels_dir.glob("*.mat"))) >= 2326:
        print(f"  labels already extracted in {labels_dir}")
        return labels_dir

    if str(tar_path).startswith("/content/drive"):
        local = Path("/content") / tar_path.name
        if not local.exists() or local.stat().st_size != tar_path.stat().st_size:
            print("  copying Penn archive from Drive to local disk...")
            shutil.copyfile(tar_path, local)
        tar_path = local

    count = 0
    with tarfile.open(tar_path, "r|gz", bufsize=1024 * 1024) as archive:
        for member in archive:
            path = Path(member.name)
            if member.isfile() and path.parent.name == "labels" and path.suffix == ".mat":
                with archive.extractfile(member) as src, (labels_dir / path.name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                count += 1
                if count % 500 == 0:
                    print(f"  extracted {count} labels")
    print(f"  extracted {count} labels to {labels_dir}")
    return labels_dir


def build_penn(labels_dir: str | Path, out_dir: str | Path) -> None:
    """Penn train and test files using the official split flag and human visibility labels."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    label_of = {c: i for i, c in enumerate(P.PENN_CLASSES)}
    splits = {True: ([], [], [], []), False: ([], [], [], [])}
    skipped = []

    for path in sorted(Path(labels_dir).glob("*.mat")):
        result = P.preprocess_penn(path)
        if result is None:
            skipped.append(path.name)
            continue
        x, mask, action, is_train = result
        if action not in label_of:
            raise ValueError(f"Unexpected Penn action '{action}' in {path.name}")
        xs, masks, ys, names = splits[is_train]
        xs.append(x); masks.append(mask); ys.append(label_of[action]); names.append(path.name)

    print(f"  skipped {len(skipped)} unusable clips {skipped[:10]}")
    for is_train, split in ((True, "train"), (False, "test")):
        _save(out_dir / f"penn_{split}.pt", *splits[is_train][:3], P.PENN_CLASSES, splits[is_train][3])


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

def load_split(path: str | Path) -> torch.utils.data.TensorDataset:
    """Load a saved split as a TensorDataset yielding (x, y, mask)."""
    d = torch.load(path, weights_only=False)
    return torch.utils.data.TensorDataset(d["x"], d["y"], d["mask"])

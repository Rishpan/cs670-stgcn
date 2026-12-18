"""Shared preprocessing for NTU RGB+D and Penn Action.

Both datasets go through the exact same steps so a model pretrained on NTU
can be fine-tuned on Penn without any format changes.

    raw clip -> 13 joints in Penn order (NaN where missing)
             -> normalize (center on hips, scale by torso length)
             -> resample to 64 frames
             -> x (C=2, T=64, V=13, M=1) float32 and mask (T=64, V=13) bool

Only numpy and scipy are needed here, so the module is easy to test anywhere.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------
# Shared 13-joint skeleton (Penn Action order)
# ----------------------------------------------------------------------------

JOINT_NAMES = [
    "head",
    "l_shoulder", "r_shoulder",
    "l_elbow", "r_elbow",
    "l_wrist", "r_wrist",
    "l_hip", "r_hip",
    "l_knee", "r_knee",
    "l_ankle", "r_ankle",
]
NUM_JOINTS = len(JOINT_NAMES)  # 13
NUM_FRAMES = 64

# Bones of the shared graph, as (joint, joint) index pairs in Penn order.
# The ST-GCN adjacency matrix and the bone stream are both built from this list.
EDGES = [
    (0, 1), (0, 2), (1, 2),            # head and shoulders
    (1, 3), (3, 5), (2, 4), (4, 6),    # arms
    (1, 7), (2, 8), (7, 8),            # torso and hips
    (7, 9), (9, 11), (8, 10), (10, 12),  # legs
]

# Zero-based NTU (Kinect V2) joint index for each Penn joint, in Penn order.
# NTU: 3 head, 4/8 shoulders, 5/9 elbows, 6/10 wrists, 12/16 hips,
#      13/17 knees, 14/18 ankles (left/right).
NTU_TO_PENN = [3, 4, 8, 5, 9, 6, 10, 12, 16, 13, 17, 14, 18]

# Indices used for normalization (Penn order).
_L_SHOULDER, _R_SHOULDER, _L_HIP, _R_HIP = 1, 2, 7, 8

# ----------------------------------------------------------------------------
# NTU RGB+D
# ----------------------------------------------------------------------------

# Standard NTU-60 cross-subject training subjects (Shahroudy et al., 2016).
NTU_TRAIN_SUBJECTS = {
    1, 2, 4, 5, 8, 9, 13, 14, 15, 16,
    17, 18, 19, 25, 27, 28, 31, 34, 35, 38,
}
NTU_SINGLE_PERSON_ACTIONS = range(1, 50)  # A001-A049; A050-A060 are two-person

# Kinect tracking state per joint: 0 = not tracked, 1 = inferred, 2 = tracked.
# Kinect almost never reports 0. When it loses a joint it marks it "inferred"
# and guesses a position, so only state 2 counts as truly visible by default.
NTU_VISIBLE_STATES = (2,)

# Columns of a joint row in a .skeleton file.
_NTU_COLOR_X, _NTU_COLOR_Y, _NTU_STATE = 5, 6, 11


def parse_ntu_name(name: str) -> dict:
    """'S001C003P004R002A038.skeleton' -> setup, camera, subject, replication, action."""
    stem = Path(name).stem
    return {
        "setup": int(stem[1:4]),
        "camera": int(stem[5:8]),
        "subject": int(stem[9:12]),
        "replication": int(stem[13:16]),
        "action": int(stem[17:20]),
    }


def is_single_person_ntu(name: str) -> bool:
    if not str(name).endswith(".skeleton"):
        return False
    try:
        return parse_ntu_name(name)["action"] in NTU_SINGLE_PERSON_ACTIONS
    except ValueError:
        return False


def parse_ntu_skeleton(text: str | bytes) -> tuple[int, dict]:
    """Parse a .skeleton file.

    Returns (num_frames, bodies) where bodies maps body_id to a dict with
        frames  list of frame indices where this body appears
        xy      (len(frames), 25, 2) color-image pixel coordinates
        state   (len(frames), 25) Kinect tracking state
    """
    if isinstance(text, bytes):
        text = text.decode()
    lines = iter(text.splitlines())
    num_frames = int(next(lines))
    bodies: dict = {}

    for t in range(num_frames):
        for _ in range(int(next(lines))):
            body_id = next(lines).split()[0]
            num_joints = int(next(lines))
            rows = np.array([next(lines).split() for _ in range(num_joints)], dtype=np.float64)
            if num_joints != 25:
                continue
            body = bodies.setdefault(body_id, {"frames": [], "xy": [], "state": []})
            body["frames"].append(t)
            body["xy"].append(rows[:, [_NTU_COLOR_X, _NTU_COLOR_Y]])
            body["state"].append(rows[:, _NTU_STATE].astype(np.int8))

    for body in bodies.values():
        body["xy"] = np.asarray(body["xy"], dtype=np.float32)
        body["state"] = np.asarray(body["state"], dtype=np.int8)
    return num_frames, bodies


def _body_score(body: dict) -> float:
    """Pick the real actor over spurious detections.

    Kinect sometimes reports extra "bodies" (furniture, a second person in the
    background). The actor is usually the body that is tracked for many frames
    AND moves a lot, so score = frames tracked x spatial spread of the joints.
    """
    xy = body["xy"]
    spread = float(np.nanstd(xy.reshape(-1, 2), axis=0).sum())
    return len(body["frames"]) * spread


def _hip_center_and_torso(body: dict) -> tuple[np.ndarray, float]:
    """Median hip position and torso length (pixels) of one NTU body track."""
    xy = body["xy"]
    hips = xy[:, [12, 16]].mean(axis=1)
    shoulders = xy[:, [4, 8]].mean(axis=1)
    torso = float(np.median(np.linalg.norm(shoulders - hips, axis=1)))
    return np.median(hips, axis=0), max(torso, 1.0)


def _merge_tracks(tracks: list[dict]) -> dict:
    order = np.argsort(np.concatenate([t["frames"] for t in tracks]))
    return {
        "frames": list(np.concatenate([t["frames"] for t in tracks])[order]),
        "xy": np.concatenate([t["xy"] for t in tracks])[order],
        "state": np.concatenate([t["state"] for t in tracks])[order],
    }


def select_actor(bodies: dict, max_gap_torsos: float = 1.0) -> dict:
    """Return the main actor's track, stitching broken tracks back together.

    Kinect often loses a person and re-detects them under a new body ID, which
    splits one actor into two tracks that never overlap in time. Starting from
    each track, we chain on other tracks that (a) share no frames with the chain
    and (b) stand within about one torso length of it. The best-scoring chain
    is the actor.
    """
    tracks = list(bodies.values())
    best, best_score = None, -1.0
    for seed in tracks:
        center, torso = _hip_center_and_torso(seed)
        chain, used = [seed], set(seed["frames"])
        for other in sorted(tracks, key=_body_score, reverse=True):
            if other is seed or used & set(other["frames"]):
                continue
            other_center, _ = _hip_center_and_torso(other)
            if np.linalg.norm(other_center - center) <= max_gap_torsos * torso:
                chain.append(other)
                used |= set(other["frames"])
        merged = _merge_tracks(chain) if len(chain) > 1 else seed
        score = _body_score(merged)
        if score > best_score:
            best, best_score = merged, score
    return best


def ntu_to_penn_arrays(
    text: str | bytes,
    visible_states: tuple[int, ...] = NTU_VISIBLE_STATES,
) -> tuple[np.ndarray, np.ndarray] | None:
    """NTU clip -> (xy (T, 13, 2) with NaN where missing, valid (T, 13) bool)."""
    num_frames, bodies = parse_ntu_skeleton(text)
    if num_frames == 0 or not bodies:
        return None

    body = select_actor(bodies)
    xy = np.full((num_frames, NUM_JOINTS, 2), np.nan, dtype=np.float32)
    valid = np.zeros((num_frames, NUM_JOINTS), dtype=bool)

    frames = np.asarray(body["frames"])
    joints_xy = body["xy"][:, NTU_TO_PENN]
    joints_state = body["state"][:, NTU_TO_PENN]

    seen = np.isin(joints_state, visible_states)
    seen &= np.isfinite(joints_xy).all(axis=-1)
    seen &= ~(joints_xy == 0).all(axis=-1)  # (0, 0) is Kinect's "no position"

    xy[frames] = np.where(seen[..., None], joints_xy, np.nan)
    valid[frames] = seen
    return xy, valid


# ----------------------------------------------------------------------------
# Penn Action
# ----------------------------------------------------------------------------

PENN_CLASSES = [
    "baseball_pitch", "baseball_swing", "bench_press", "bowl", "clean_and_jerk",
    "golf_swing", "jump_rope", "jumping_jacks", "pullup", "pushup",
    "situp", "squat", "strum_guitar", "tennis_forehand", "tennis_serve",
]


def load_penn_mat(path: str | Path) -> dict:
    """Load one Penn Action label file.

    Returns xy (T, 13, 2) with NaN where not visible, valid (T, 13) bool,
    action (str) and train (bool).
    """
    from scipy.io import loadmat

    mat = loadmat(str(path))
    xy = np.stack([mat["x"], mat["y"]], axis=-1).astype(np.float32)
    valid = mat["visibility"].astype(bool) & np.isfinite(xy).all(axis=-1)
    xy[~valid] = np.nan
    return {
        "xy": xy,
        "valid": valid,
        "action": str(mat["action"].item()).strip(),
        "train": int(mat["train"].item()) == 1,
    }


# ----------------------------------------------------------------------------
# Shared steps (identical for both datasets)
# ----------------------------------------------------------------------------

def normalize_pose(xy: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center on the median hip position and divide by the median torso length.

    This removes camera distance, image resolution and body size, so a pixel
    skeleton from NTU (1920x1080) and one from Penn (smaller videos) end up on
    the same scale. Missing joints are set to 0.
    """
    valid = valid & np.isfinite(xy).all(axis=-1)
    if not valid.any():
        raise ValueError("Clip has no valid joints.")

    def visible_mean(a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
        # Midpoint of a joint pair, or the single visible one if the other is hidden.
        # Requiring both would throw away most frames where one shoulder is occluded.
        w = valid[:, [a, b]].astype(np.float32)[..., None]
        pts = np.nan_to_num(xy[:, [a, b]])
        count = w.sum(axis=1)
        return (pts * w).sum(axis=1) / np.maximum(count, 1), count[:, 0] > 0

    hips, hips_ok = visible_mean(_L_HIP, _R_HIP)
    shoulders, shoulders_ok = visible_mean(_L_SHOULDER, _R_SHOULDER)
    torso_ok = hips_ok & shoulders_ok

    points = xy[valid]
    center = np.median(hips[hips_ok], axis=0) if hips_ok.any() else np.median(points, axis=0)

    torso = np.linalg.norm(shoulders[torso_ok] - hips[torso_ok], axis=1)
    torso = torso[torso > 1e-6]
    if torso.size:
        scale = np.median(torso)
    else:
        # No frame shows a shoulder and a hip. A torso is roughly a third of
        # the visible body height, so fall back to that.
        heights = [np.ptp(xy[t, valid[t], 1]) for t in range(len(xy)) if valid[t].sum() >= 2]
        scale = np.median(heights) / 3 if heights else 1.0
    scale = max(float(scale), 1e-6)

    out = np.zeros_like(xy, dtype=np.float32)
    out[valid] = (xy[valid] - center) / scale
    return out, valid


def resample_pose(
    xy: np.ndarray, valid: np.ndarray, num_frames: int = NUM_FRAMES
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly resample a clip to a fixed number of frames.

    A new frame's joint is only kept when the joint is visible in both source
    frames it is blended from, so missing joints are never invented.
    """
    positions = np.linspace(0, len(xy) - 1, num_frames)
    left = np.floor(positions).astype(int)
    right = np.ceil(positions).astype(int)
    w = (positions - left).astype(np.float32)[:, None, None]

    out = (1 - w) * xy[left] + w * xy[right]
    out_valid = valid[left] & valid[right]
    out[~out_valid] = 0.0
    return out.astype(np.float32), out_valid


def to_model_format(xy: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(T, V, C) -> x (C, T, V, M=1) float32, mask (T, V) bool."""
    x = np.ascontiguousarray(xy.transpose(2, 0, 1)[..., None], dtype=np.float32)
    return x, valid.astype(bool)


def finish_clip(xy, valid, min_valid_frac: float = 0.25):
    """Normalize, resample and format. Returns None for unusable clips."""
    if valid.mean() < min_valid_frac * 0.5:  # cheap early reject on raw clip
        return None
    try:
        xy, valid = normalize_pose(xy, valid)
    except ValueError:
        return None
    xy, valid = resample_pose(xy, valid)
    if valid.mean() < min_valid_frac:
        return None
    return to_model_format(xy, valid)


def preprocess_ntu(text, visible_states=NTU_VISIBLE_STATES, min_valid_frac=0.25):
    arrays = ntu_to_penn_arrays(text, visible_states)
    if arrays is None:
        return None
    return finish_clip(*arrays, min_valid_frac=min_valid_frac)


def preprocess_penn(path, min_valid_frac=0.25):
    clip = load_penn_mat(path)
    result = finish_clip(clip["xy"], clip["valid"], min_valid_frac=min_valid_frac)
    if result is None:
        return None
    x, mask = result
    return x, mask, clip["action"], clip["train"]

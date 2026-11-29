import numpy as np
from scipy.signal import savgol_filter

# COCO-17 indices
L_SH, R_SH = 5, 6
L_HIP, R_HIP = 11, 12
L_ANKLE, R_ANKLE = 15, 16
FLIP_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]


def clean_track(kpts: np.ndarray, conf_thr: float = 0.3, smooth: int = 9) -> np.ndarray:
    """(T, 17, 3) -> (T, 17, 2): interpolate missing joints, then SavGol smooth."""
    T = len(kpts)
    xy = kpts[..., :2].astype(np.float32).copy()
    bad = kpts[..., 2] < conf_thr
    t = np.arange(T)

    for j in range(17):
        ok = ~bad[:, j]
        if ok.sum() == 0:
            xy[:, j] = np.nan
        elif ok.sum() < T:
            for c in range(2):
                xy[:, j, c] = np.interp(t, t[ok], xy[ok, j, c])
        if T >= smooth and ok.sum() > 0:
            xy[:, j] = savgol_filter(xy[:, j], smooth, 2, axis=0)
    return xy


def extract_foot_points(kpts: np.ndarray, boxes: np.ndarray, conf_thr: float = 0.3) -> np.ndarray:
    """
    (T, 17, 3), (T, 4) -> (T, 2): ground contact point per frame.
    Uses midpoint of visible ankles; falls back to single ankle, then bbox bottom-center.
    """
    T = len(kpts)
    feet = np.zeros((T, 2), dtype=np.float32)
    la_ok = kpts[:, L_ANKLE, 2] >= conf_thr
    ra_ok = kpts[:, R_ANKLE, 2] >= conf_thr

    both = la_ok & ra_ok
    only_l = la_ok & ~ra_ok
    only_r = ~la_ok & ra_ok
    neither = ~(la_ok | ra_ok)

    feet[both] = 0.5 * (kpts[both, L_ANKLE, :2] + kpts[both, R_ANKLE, :2])
    feet[only_l] = kpts[only_l, L_ANKLE, :2]
    feet[only_r] = kpts[only_r, R_ANKLE, :2]
    feet[neither, 0] = 0.5 * (boxes[neither, 0] + boxes[neither, 2])
    feet[neither, 1] = boxes[neither, 3]
    return feet


def normalize_seq(xy: np.ndarray) -> np.ndarray:
    """Center each frame on its hip midpoint, scale window by median torso height."""
    hip = 0.5 * (xy[:, L_HIP] + xy[:, R_HIP])
    sh = 0.5 * (xy[:, L_SH] + xy[:, R_SH])
    torso = np.nanmedian(np.linalg.norm(sh - hip, axis=1))
    if not np.isfinite(torso) or torso < 1e-3:
        torso = 1.0
    return ((xy - hip[:, None, :]) / torso).astype(np.float32)


def make_windows(xy: np.ndarray, length: int = 30, stride: int = 5) -> np.ndarray:
    """(T, 17, 2) -> (N, length, 17, 2) clean normalized windows."""
    out = []
    for s in range(0, len(xy) - length + 1, stride):
        w = xy[s:s + length]
        if np.isnan(w).mean() < 0.1:
            out.append(normalize_seq(np.nan_to_num(w, nan=0.0)))
    if not out:
        return np.empty((0, length, 17, 2), dtype=np.float32)
    return np.stack(out, axis=0)


def augment_window(w: np.ndarray) -> np.ndarray:
    """
    Augment a normalized window (L, 17, 2) for angle & distance invariance:
    temporal speed jitter, horizontal flip (with L/R swap), scale, rotation, noise, joint dropout.
    """
    w = w.copy()
    L = len(w)

    
    # 1. Gentle temporal stretch (0.88x to 1.0x) without freezing end frames
    if np.random.rand() < 0.5:
        factor = np.random.uniform(0.88, 1.0)
        t_src = np.arange(L, dtype=np.float32)
        t_dst = np.linspace(0, (L - 1) * factor, L, dtype=np.float32)
        flat = w.reshape(L, -1)
        resampled = np.column_stack([np.interp(t_dst, t_src, flat[:, c]) for c in range(flat.shape[1])])
        w = resampled.reshape(L, 17, 2).astype(np.float32)

    # 2. Horizontal flip + anatomical joint swap
    if np.random.rand() < 0.5:
        w[..., 0] = -w[..., 0]
        for l_idx, r_idx in FLIP_PAIRS:
            w[:, [l_idx, r_idx]] = w[:, [r_idx, l_idx]]

    # 3. 2D rotation (+/- 15 deg) around hip center
    if np.random.rand() < 0.5:
        theta = np.deg2rad(np.random.uniform(-15.0, 15.0))
        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        w = w @ rot.T

    # 4. Random scale (0.85x to 1.15x)
    w *= np.random.uniform(0.85, 1.15)

    # 5. Gaussian jitter
    w += np.random.normal(0.0, 0.02, size=w.shape).astype(np.float32)

    # 6. Joint dropout (10-20% joints masked -> simulates distance/occlusion)
    if np.random.rand() < 0.5:
        drop_p = np.random.uniform(0.10, 0.20)
        mask = (np.random.rand(L, 17, 1) > drop_p).astype(np.float32)
        w *= mask

    return w
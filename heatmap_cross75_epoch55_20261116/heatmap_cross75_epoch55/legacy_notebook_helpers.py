import numpy as np
from scipy import ndimage as ndi
import re
MODE_LABEL={'Left':1,'Right':2,'Commissural':3}

def select_components_by_attn(binary_mask: np.ndarray,
                              attn2d: np.ndarray,
                              topk: int = 1,
                              min_area: int = 30,
                              min_ratio: float = 0.0,
                              score_mode: str = "mean") -> np.ndarray:
    lab, ncc = ndi.label(binary_mask)
    if ncc == 0:
        return np.zeros_like(binary_mask, dtype=bool)

    total = int(binary_mask.sum())
    comps = []
    for cc in range(1, ncc + 1):
        m = (lab == cc)
        area = int(m.sum())
        if area < min_area:
            continue
        if total > 0 and (area / total) < min_ratio:
            continue

        vals = attn2d[m]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue

        if score_mode == "mean":
            score = float(vals.mean())
        elif score_mode == "max":
            score = float(vals.max())
        elif score_mode == "mean_x_area":
            score = float(vals.mean() * area)
        else:
            raise ValueError("score_mode must be 'mean', 'max', or 'mean_x_area'")

        comps.append((score, area, m))

    if not comps:
        return np.zeros_like(binary_mask, dtype=bool)

    comps.sort(key=lambda x: (-x[0], -x[1]))
    out = np.zeros_like(binary_mask, dtype=bool)
    for _, _, m in comps[:topk]:
        out |= m
    return out

def is_commissural_name_strict(name: str) -> bool:
    low = name.lower()
    if "comm" in low:
        return True
    if re.search(r"(^|_)cc\d+(_|$)", low):
        return True
    if re.search(r"(^|_)cc(_|$)", low):
        return True
    return False

def resample_polyline(points_xyz: np.ndarray, m: int = 40) -> np.ndarray:
    if points_xyz.shape[0] <= 2 or m is None:
        return points_xyz
    seg = np.linalg.norm(points_xyz[1:] - points_xyz[:-1], axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    if total <= 0:
        return points_xyz[:1].repeat(m, axis=0)
    t = np.linspace(0.0, total, m)
    out = np.zeros((m, 3), dtype=points_xyz.dtype)
    for k in range(3):
        out[:, k] = np.interp(t, s, points_xyz[:, k])
    return out

def geo_mode_from_points(points_xyz: np.ndarray,
                         mid_x: float,
                         pthresh: float = 0.6,
                         delta: float = 0.0) -> int:
    x = points_xyz[:, 0] - mid_x
    left_mask = (x < -delta)
    right_mask = (x > +delta)
    nL = int(left_mask.sum())
    nR = int(right_mask.sum())
    denom = nL + nR
    if denom == 0:
        return MODE_LABEL["Commissural"]
    rL = nL / denom
    rR = nR / denom
    if rL >= pthresh:
        return MODE_LABEL["Left"]
    if rR >= pthresh:
        return MODE_LABEL["Right"]
    return MODE_LABEL["Commissural"]

def make_brain_mask(base2d: np.ndarray):
    pos = base2d[base2d > 0]

    if pos.size == 0:
        return base2d > 0

    thr = np.percentile(pos, 1)

    m = base2d > thr
    m = ndi.binary_closing(m, iterations=2)
    m = ndi.binary_fill_holes(m)

    return m.astype(bool)

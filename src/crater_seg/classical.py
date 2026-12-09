"""Classical non-learned crater detection & segmentation baseline:
Two-scale Hough Circle Transform + local illumination-dipole contrast verification + NMS.
"""

from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np
from skimage.draw import disk


@dataclass
class ClassicalParams:
    clahe_clip: float = 2.5
    bg_sigma: float = 18.0
    hough_param1_small: int = 75
    hough_param2_small: int = 20
    hough_param1_large: int = 65
    hough_param2_large: int = 24
    dipole_thr: float = 0.55
    nms_dist_frac: float = 0.65
    min_area_px: int = 20


def local_z_normalize(clahe_img: np.ndarray, bg_sigma: float = 18.0) -> np.ndarray:
    """Remove regional mare/highland albedo shifts via local mean & std normalization."""
    f = clahe_img.astype(np.float32)
    m = cv2.GaussianBlur(f, (0, 0), bg_sigma)
    s = np.sqrt(np.maximum(cv2.GaussianBlur(f * f, (0, 0), bg_sigma) - m * m, 25.0))
    return (f - m) / s


def circle_dipole_score(norm_img: np.ndarray, cx: int, cy: int, r: int) -> float:
    """
    Measure shadow-highlight asymmetry inside 0.85*r across E-W and N-S axes.
    Real sunlit craters exhibit opposing dark shadow and bright sunlit inner walls.
    """
    h, w = norm_img.shape
    x0, x1 = max(0, cx - r), min(w, cx + r + 1)
    y0, y1 = max(0, cy - r), min(h, cy + r + 1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return 0.0
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dx = xx - cx
    dy = yy - cy
    inner = (dx * dx + dy * dy) <= (0.85 * r) ** 2
    patch = norm_img[y0:y1, x0:x1]

    left = inner & (dx < 0)
    right = inner & (dx > 0)
    ew = abs(float(patch[left].mean() - patch[right].mean())) if (left.sum() >= 4 and right.sum() >= 4) else 0.0

    top = inner & (dy < 0)
    bot = inner & (dy > 0)
    ns = abs(float(patch[top].mean() - patch[bot].mean())) if (top.sum() >= 4 and bot.sum() >= 4) else 0.0
    return max(ew, ns)


def detect_classical_candidates(image_u8: np.ndarray, params: ClassicalParams) -> tuple[np.ndarray, list[tuple[int, int, int, float]]]:
    """Run two-scale Hough circle detection and return (norm_img, [(cx, cy, r, dipole_score), ...])."""
    clahe = cv2.createCLAHE(clipLimit=params.clahe_clip, tileGridSize=(8, 8)).apply(image_u8)
    norm = local_z_normalize(clahe, params.bg_sigma)

    b_small = cv2.GaussianBlur(clahe, (3, 3), 0.8)
    b_large = cv2.GaussianBlur(clahe, (7, 7), 2.0)

    c_s = cv2.HoughCircles(
        b_small, cv2.HOUGH_GRADIENT, dp=1.2, minDist=9,
        param1=params.hough_param1_small, param2=params.hough_param2_small,
        minRadius=5, maxRadius=14,
    )
    c_l = cv2.HoughCircles(
        b_large, cv2.HOUGH_GRADIENT, dp=1.2, minDist=16,
        param1=params.hough_param1_large, param2=params.hough_param2_large,
        minRadius=14, maxRadius=60,
    )

    h, w = image_u8.shape
    cands: list[tuple[int, int, int, float]] = []
    for arr in (c_s, c_l):
        if arr is not None:
            for cx, cy, rad in np.round(arr[0]).astype(int):
                if 0 <= cx < w and 0 <= cy < h:
                    sc = circle_dipole_score(norm, int(cx), int(cy), int(rad))
                    cands.append((int(cx), int(cy), int(rad), sc))
    return norm, cands


def circles_to_segmentation(
    cands: list[tuple[int, int, int, float]],
    shape: tuple[int, int],
    params: ClassicalParams,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Filter candidates by dipole_thr, apply NMS, and rasterize into foreground & instance masks."""
    filtered = [c for c in cands if c[3] >= params.dipole_thr]
    filtered.sort(key=lambda t: -t[3])

    kept: list[tuple[int, int, int, float]] = []
    for cx, cy, rad, sc in filtered:
        if any(
            ((cx - kx) ** 2 + (cy - ky) ** 2) < (params.nms_dist_frac * max(rad, kr)) ** 2
            and min(rad, kr) / max(rad, kr) > 0.5
            for kx, ky, kr, _ in kept
        ):
            continue
        kept.append((cx, cy, rad, sc))

    # Draw largest first so nested smaller craters retain separate instance IDs
    kept.sort(key=lambda t: -t[2])
    fg = np.zeros(shape, dtype=np.uint8)
    raw_labels = np.zeros(shape, dtype=np.int32)
    nid = 1
    for cx, cy, rad, _ in kept:
        rr, cc = disk((cy, cx), rad, shape=shape)
        if len(rr) < params.min_area_px:
            continue
        fg[rr, cc] = 1
        raw_labels[rr, cc] = nid
        nid += 1

    clean_labels = np.zeros(shape, dtype=np.int32)
    instances: list[dict] = []
    fid = 1
    for k_id in range(1, nid):
        m_k = raw_labels == k_id
        area = int(m_k.sum())
        if area < params.min_area_px:
            continue
        ys, xs = np.where(m_k)
        clean_labels[m_k] = fid
        instances.append(
            {
                "pred_id": fid,
                "area": area,
                "cy": float(ys.mean()),
                "cx": float(xs.mean()),
                "est_diam_km": float(2.0 * np.sqrt(area / np.pi) * 0.1),
                "bbox": (int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1),
            }
        )
        fid += 1

    return fg, clean_labels, instances


def predict_classical(image_u8: np.ndarray, params: ClassicalParams) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Run full classical crater detection & segmentation pipeline on a single uint8 tile."""
    _, cands = detect_classical_candidates(image_u8, params)
    return circles_to_segmentation(cands, image_u8.shape, params)

"""Controlled photometric, resolution, noise, and compression shifts for Step 4 robustness study."""

from __future__ import annotations
import cv2
import numpy as np


def shift_gain(img_u8: np.ndarray, gain: float) -> np.ndarray:
    """Synthetic illumination gain shift: scale image DN by `gain`."""
    if gain == 1.0:
        return img_u8.copy()
    return np.clip(img_u8.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)


def shift_gamma(img_u8: np.ndarray, gamma: float) -> np.ndarray:
    """Synthetic non-linear gamma exposure shift."""
    if gamma == 1.0:
        return img_u8.copy()
    x = np.clip(img_u8.astype(np.float32) / 255.0, 0.0, 1.0)
    return np.clip(np.power(x, gamma) * 255.0, 0.0, 255.0).astype(np.uint8)


def shift_directional_shading(img_u8: np.ndarray, strength: float, angle_rad: float = 0.35) -> np.ndarray:
    """
    Synthetic directional shading ramp simulating uneven solar incidence across a tile.
    `strength=0.0` is identity; `strength=0.6` scales irradiance from (1 - 0.3) to (1 + 0.3)
    across the tile along `angle_rad`.
    """
    if strength == 0.0:
        return img_u8.copy()
    h, w = img_u8.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx = (xx / max(w - 1, 1)) - 0.5
    yy = (yy / max(h - 1, 1)) - 0.5
    ramp = np.clip(1.0 + strength * (np.cos(angle_rad) * xx + np.sin(angle_rad) * yy), 0.15, 1.85)
    return np.clip(img_u8.astype(np.float32) * ramp, 0.0, 255.0).astype(np.uint8)


def shift_resolution(img_u8: np.ndarray, factor: int) -> np.ndarray:
    """
    Resolution degradation: area-averaged downsampling by `factor` (e.g., 2x, 4x, 8x)
    followed by bicubic upsampling back to original tile size.
    """
    if factor <= 1:
        return img_u8.copy()
    h, w = img_u8.shape
    new_w = max(4, w // factor)
    new_h = max(4, h // factor)
    down = cv2.resize(img_u8, (new_w, new_h), interpolation=cv2.INTER_AREA)
    up = cv2.resize(down, (w, h), interpolation=cv2.INTER_CUBIC)
    return up


def shift_gaussian_noise(img_u8: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    """Additive zero-mean Gaussian sensor noise with deterministic seed per tile."""
    if sigma <= 0.0:
        return img_u8.copy()
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=img_u8.shape).astype(np.float32)
    return np.clip(img_u8.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)


def shift_jpeg(img_u8: np.ndarray, quality: int) -> np.ndarray:
    """Lossy JPEG compression/decompression artifact simulation."""
    if quality >= 100:
        return img_u8.copy()
    ok, buf = cv2.imencode(".jpg", img_u8, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    decoded = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return decoded


def get_shift_suite() -> list[dict]:
    """Define the full Step 4 evaluation shift sweep."""
    suite = [{"family": "clean", "level": 0.0, "label": "clean", "fn": lambda im, idx: im.copy()}]

    for g in [0.5, 0.7, 1.3, 1.6]:
        suite.append({"family": "illum_gain_synthetic", "level": g, "label": f"gain_{g}", "fn": lambda im, idx, g=g: shift_gain(im, g)})

    for gm in [0.5, 0.7, 1.5, 2.0]:
        suite.append({"family": "illum_gamma_synthetic", "level": gm, "label": f"gamma_{gm}", "fn": lambda im, idx, gm=gm: shift_gamma(im, gm)})

    for st in [0.3, 0.6, 0.9]:
        suite.append({"family": "illum_shading_synthetic", "level": st, "label": f"shade_{st}", "fn": lambda im, idx, st=st: shift_directional_shading(im, st, angle_rad=0.35 + (idx % 4) * 0.7)})

    for f in [2, 4, 8]:
        suite.append({"family": "resolution_factor", "level": float(f), "label": f"res_{f}x", "fn": lambda im, idx, f=f: shift_resolution(im, f)})

    for sig in [5.0, 10.0, 15.0]:
        suite.append({"family": "gaussian_noise_sigma", "level": sig, "label": f"noise_{int(sig)}", "fn": lambda im, idx, sig=sig: shift_gaussian_noise(im, sig, seed=10000 + idx)})

    for q in [75, 50, 30]:
        suite.append({"family": "jpeg_quality", "level": float(q), "label": f"jpeg_q{q}", "fn": lambda im, idx, q=q: shift_jpeg(im, q)})

    return suite

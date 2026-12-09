"""Rasterization of Robbins crater catalogue entries into 2-channel segmentation masks."""

from __future__ import annotations
import numpy as np
import pandas as pd
from affine import Affine
from skimage.draw import ellipse

from .projection import crater_axes_px, latlon_to_pixel, wrap_lon_180


def filter_craters_for_bounds(
    df: pd.DataFrame,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    min_diam_km: float = 1.0,
    max_diam_km: float = 50.0,
    pad_deg: float = 1.5,
) -> pd.DataFrame:
    """Filter crater dataframe to geographic bounds (+padding for craters straddling edges)."""
    lon_180 = wrap_lon_180(df["LON_CIRC_IMG"].to_numpy(dtype=np.float64))
    lat = df["LAT_CIRC_IMG"].to_numpy(dtype=np.float64)
    diam = df["DIAM_CIRC_IMG"].to_numpy(dtype=np.float64)
    mask = (
        (lat >= lat_min - pad_deg)
        & (lat <= lat_max + pad_deg)
        & (lon_180 >= lon_min - pad_deg)
        & (lon_180 <= lon_max + pad_deg)
        & (diam >= min_diam_km)
        & (diam <= max_diam_km)
    )
    sub = df.loc[mask].copy()
    sub["LON_180"] = lon_180[mask]
    return sub


def rasterize_crater_masks(
    craters_df: pd.DataFrame,
    height: int,
    width: int,
    transform: Affine,
    rim_width_px: int = 2,
    moon_radius_m: float = 1737400.0,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """
    Rasterize craters into:
      - interior_mask: uint8 (H, W), 1 inside crater rim
      - rim_mask: uint8 (H, W), 1 on crater rim annulus (thickness ~rim_width_px)
      - instances: list of dict with pixel center/radii/diameter for region craters

    Craters are drawn largest-to-smallest so smaller craters overlapping larger ones
    still retain their rim boundary in rim_mask, enabling watershed separation.
    """
    interior = np.zeros((height, width), dtype=np.uint8)
    rim = np.zeros((height, width), dtype=np.uint8)

    if len(craters_df) == 0:
        return interior, rim, []

    lats = craters_df["LAT_CIRC_IMG"].to_numpy(dtype=np.float64)
    lons = craters_df["LON_CIRC_IMG"].to_numpy(dtype=np.float64)
    diams = craters_df["DIAM_CIRC_IMG"].to_numpy(dtype=np.float64)
    ids = craters_df["CRATER_ID"].astype(str).to_numpy()

    cols, rows = latlon_to_pixel(lats, lons, transform, moon_radius_m=moon_radius_m)
    rx_all, ry_all = crater_axes_px(diams, lats, transform)

    # Sort descending by diameter so small nested craters preserve their rims
    order = np.argsort(-diams)
    instances: list[dict] = []

    for idx in order:
        cx, cy = float(cols[idx]), float(rows[idx])
        rx, ry = float(rx_all[idx]), float(ry_all[idx])
        if cx + rx < 0 or cx - rx >= width or cy + ry < 0 or cy - ry >= height:
            continue

        rr_out, cc_out = ellipse(cy, cx, ry, rx, shape=(height, width))
        if len(rr_out) == 0:
            continue
        interior[rr_out, cc_out] = 1

        # Rim annulus: outer ellipse minus shrunk inner ellipse
        rx_in = max(0.0, rx - rim_width_px)
        ry_in = max(0.0, ry - rim_width_px)
        if rx_in > 1.0 and ry_in > 1.0:
            # Use bounding box slice for speed instead of full-image bool array
            r0 = max(0, int(np.floor(cy - ry - 1)))
            r1 = min(height, int(np.ceil(cy + ry + 2)))
            c0 = max(0, int(np.floor(cx - rx - 1)))
            c1 = min(width, int(np.ceil(cx + rx + 2)))
            rr_o, cc_o = ellipse(cy - r0, cx - c0, ry, rx, shape=(r1 - r0, c1 - c0))
            rr_i, cc_i = ellipse(cy - r0, cx - c0, ry_in, rx_in, shape=(r1 - r0, c1 - c0))
            patch = np.zeros((r1 - r0, c1 - c0), dtype=np.uint8)
            patch[rr_o, cc_o] = 1
            patch[rr_i, cc_i] = 0
            rim[r0:r1, c0:c1] |= patch
        else:
            rim[rr_out, cc_out] = 1

        if 0 <= cx < width and 0 <= cy < height:
            instances.append(
                {
                    "crater_id": ids[idx],
                    "cx": cx,
                    "cy": cy,
                    "rx": rx,
                    "ry": ry,
                    "diam_km": float(diams[idx]),
                    "lat": float(lats[idx]),
                    "lon_180": float(wrap_lon_180(lons[idx])),
                }
            )

    return interior, rim, instances

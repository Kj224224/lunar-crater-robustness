"""Lunar SimpleCylindrical (equirectangular) projection & pixel-scale utilities."""

from __future__ import annotations
import math
import numpy as np
from affine import Affine

MOON_RADIUS_M = 1737400.0


def wrap_lon_180(lon_deg: float | np.ndarray) -> float | np.ndarray:
    """Convert positive-east longitude from [0, 360) or any real degree to [-180, 180)."""
    return ((np.asarray(lon_deg) + 180.0) % 360.0) - 180.0


def latlon_to_simple_cylindrical_xy(
    lat_deg: float | np.ndarray,
    lon_deg: float | np.ndarray,
    moon_radius_m: float = MOON_RADIUS_M,
    center_lon_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert planetocentric (lat, lon) in degrees to SimpleCylindrical meters (x, y)."""
    lon_wrapped = wrap_lon_180(np.asarray(lon_deg, dtype=np.float64) - center_lon_deg)
    lat_rad = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lon_rad = np.deg2rad(lon_wrapped)
    x = moon_radius_m * lon_rad
    y = moon_radius_m * lat_rad
    return x, y


def simple_cylindrical_xy_to_latlon(
    x_m: float | np.ndarray,
    y_m: float | np.ndarray,
    moon_radius_m: float = MOON_RADIUS_M,
    center_lon_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert SimpleCylindrical meters (x, y) back to planetocentric (lat, lon) degrees."""
    lat_deg = np.rad2deg(np.asarray(y_m, dtype=np.float64) / moon_radius_m)
    lon_deg = wrap_lon_180(np.rad2deg(np.asarray(x_m, dtype=np.float64) / moon_radius_m) + center_lon_deg)
    return lat_deg, lon_deg


def crater_axes_px(
    diam_km: float | np.ndarray,
    lat_deg: float | np.ndarray,
    transform: Affine,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute crater semi-axes (rx_px, ry_px) in SimpleCylindrical raster pixels.

    In SimpleCylindrical projection with standard parallel = 0 deg:
      - meridional (y) ground scale = |transform.e| (100 m/px)
      - zonal (x) pixel width in meters at latitude phi = |transform.a| * cos(phi)
    Thus a circular crater of diameter D foreshortens horizontally in degrees/pixels
    by 1 / cos(phi): rx_px = (D_m / 2) / (|a| * cos(phi)), ry_px = (D_m / 2) / |e|.
    """
    px_w_m = abs(float(transform.a))
    px_h_m = abs(float(transform.e))
    radius_m = np.asarray(diam_km, dtype=np.float64) * 500.0
    cos_lat = np.clip(np.cos(np.deg2rad(np.asarray(lat_deg, dtype=np.float64))), 1e-3, 1.0)
    rx_px = radius_m / (px_w_m * cos_lat)
    ry_px = radius_m / px_h_m
    return rx_px, ry_px


def latlon_to_pixel(
    lat_deg: float | np.ndarray,
    lon_deg: float | np.ndarray,
    transform: Affine,
    moon_radius_m: float = MOON_RADIUS_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert planetocentric (lat, lon) degrees to floating-point (col, row) pixel coordinates."""
    x_m, y_m = latlon_to_simple_cylindrical_xy(lat_deg, lon_deg, moon_radius_m=moon_radius_m)
    inv = ~transform
    col, row = inv @ (x_m, y_m)
    return np.asarray(col, dtype=np.float64), np.asarray(row, dtype=np.float64)

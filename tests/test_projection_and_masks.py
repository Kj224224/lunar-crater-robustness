"""Unit tests for lunar projection, mask rasterization, and geographically disjoint splits."""

import numpy as np
import pandas as pd
import pytest
from affine import Affine

from src.crater_seg.config import load_config
from src.crater_seg.masks import filter_craters_for_bounds, rasterize_crater_masks
from src.crater_seg.projection import (
    MOON_RADIUS_M,
    crater_axes_px,
    latlon_to_pixel,
    latlon_to_simple_cylindrical_xy,
    simple_cylindrical_xy_to_latlon,
    wrap_lon_180,
)
from src.crater_seg.tiling import check_splits_disjoint


def test_wrap_lon_180():
    assert wrap_lon_180(0.0) == pytest.approx(0.0)
    assert wrap_lon_180(180.0) == pytest.approx(-180.0)
    assert wrap_lon_180(359.0) == pytest.approx(-1.0)
    assert wrap_lon_180(264.757) == pytest.approx(-95.243)
    assert wrap_lon_180(-45.0) == pytest.approx(-45.0)


def test_simple_cylindrical_roundtrip():
    lats = np.array([-30.0, 0.0, 20.5, 45.0])
    lons = np.array([350.0, 0.0, 145.25, -120.0])
    x, y = latlon_to_simple_cylindrical_xy(lats, lons, moon_radius_m=MOON_RADIUS_M)
    lat_back, lon_back = simple_cylindrical_xy_to_latlon(x, y, moon_radius_m=MOON_RADIUS_M)
    np.testing.assert_allclose(lat_back, lats, atol=1e-9)
    np.testing.assert_allclose(lon_back, wrap_lon_180(lons), atol=1e-9)


def test_cos_lat_ellipse_scaling():
    transform = Affine(100.0, 0.0, -5458203.08, 0.0, -100.0, 2729101.54)
    # At equator (lat=0): rx == ry == 10 km / 2 / 0.1 km = 50 px
    rx0, ry0 = crater_axes_px(10.0, 0.0, transform)
    assert rx0 == pytest.approx(50.0)
    assert ry0 == pytest.approx(50.0)

    # At lat=60 deg: cos(60) = 0.5 -> rx = 100 px, ry = 50 px
    rx60, ry60 = crater_axes_px(10.0, 60.0, transform)
    assert rx60 == pytest.approx(100.0, rel=1e-5)
    assert ry60 == pytest.approx(50.0, rel=1e-5)


def test_rasterize_crater_masks_geometry_and_nested_rims():
    # Create a 200x200 tile centered at (lat=0, lon=0) at 100 m/px
    transform = Affine(100.0, 0.0, -10000.0, 0.0, -100.0, 10000.0)
    df = pd.DataFrame(
        [
            # Large crater: diameter 8 km -> radius 40 px centered at (0, 0) -> pixel (100, 100)
            {"CRATER_ID": "C_BIG", "LAT_CIRC_IMG": 0.0, "LON_CIRC_IMG": 0.0, "DIAM_CIRC_IMG": 8.0},
            # Nested small crater inside it: diameter 2 km -> radius 10 px at pixel (100, 100)
            {"CRATER_ID": "C_SMALL", "LAT_CIRC_IMG": 0.0, "LON_CIRC_IMG": 360.0, "DIAM_CIRC_IMG": 2.0},
        ]
    )
    interior, rim, instances = rasterize_crater_masks(df, height=200, width=200, transform=transform, rim_width_px=2)
    assert interior.shape == (200, 200)
    assert rim.shape == (200, 200)
    assert len(instances) == 2

    # Center pixel (100, 100) should be interior=1 and rim=0 (rim is at r~8..10 and r~38..40)
    assert interior[100, 100] == 1
    assert rim[100, 100] == 0
    # Nested small crater rim at ~9 px from center should be preserved
    assert rim[100, 109] == 1
    # Outer crater rim at ~39 px from center should also be marked
    assert rim[100, 139] == 1
    # Outside big crater (50 px away) should be 0
    assert interior[100, 150] == 0
    assert rim[100, 150] == 0


def test_filter_craters_lon_360_wrap():
    df = pd.DataFrame(
        [
            {"CRATER_ID": "A", "LAT_CIRC_IMG": 0.0, "LON_CIRC_IMG": 330.0, "DIAM_CIRC_IMG": 2.0},  # -30 deg
            {"CRATER_ID": "B", "LAT_CIRC_IMG": 0.0, "LON_CIRC_IMG": 30.0, "DIAM_CIRC_IMG": 2.0},   # +30 deg
        ]
    )
    sub = filter_craters_for_bounds(df, -3, 3, -40, -20, pad_deg=0.0)
    assert list(sub["CRATER_ID"]) == ["A"]


def test_configured_splits_are_geographically_disjoint():
    cfg = load_config("configs/default.yaml")
    check_splits_disjoint(cfg["regions"])

    # Also verify overlapping splits trigger an error
    bad = [
        {"name": "a", "split": "train", "lat_min": 0, "lat_max": 5, "lon_min": 0, "lon_max": 5},
        {"name": "b", "split": "test", "lat_min": 4, "lat_max": 8, "lon_min": 4, "lon_max": 8},
    ]
    with pytest.raises(ValueError, match="Geographic overlap"):
        check_splits_disjoint(bad)

"""Data download and regional GeoTIFF extraction utilities."""

from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import subprocess
import zipfile

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window

from .projection import MOON_RADIUS_M, latlon_to_pixel


def ensure_robbins_csv(cfg: dict) -> Path:
    """Download and extract Robbins lunar crater CSV if not already present."""
    csv_path = Path(cfg["data"]["robbins_csv"])
    if csv_path.exists():
        return csv_path

    zip_path = Path("data/raw/lunar_crater_database_robbins_2018.zip")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        url = cfg["data"]["robbins_zip_url"]
        print(f"Downloading Robbins crater bundle from {url} ...")
        subprocess.run(["curl.exe", "-fL", "-o", str(zip_path), url], check=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extract("lunar_crater_database_robbins_2018_bundle/data/lunar_crater_database_robbins_2018.csv", "data/raw/")
    return csv_path


def download_regions(cfg: dict, force: bool = False) -> list[Path]:
    """
    Stream only the required latitude bands from the official LROC WAC GeoTIFF via /vsicurl/
    (HTTP Range requests) and save each geographically disjoint region as a local GeoTIFF.
    """
    regions_dir = Path(cfg["data"]["regions_dir"])
    regions_dir.mkdir(parents=True, exist_ok=True)
    regions = cfg["regions"]

    pending = [r for r in regions if force or not (regions_dir / f"{r['name']}.tif").exists()]
    if not pending:
        return [regions_dir / f"{r['name']}.tif" for r in regions]

    # Group by (lat_min, lat_max) so each scanline-stripped latitude band is read once
    bands: dict[tuple[float, float], list[dict]] = defaultdict(list)
    for r in pending:
        bands[(float(r["lat_min"]), float(r["lat_max"]))].append(r)

    url = cfg["data"]["wac_vsicurl_url"]
    moon_r = float(cfg["project"].get("moon_radius_m", MOON_RADIUS_M))

    env_opts = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_CHUNK_SIZE": "4194304",
        "VSI_CACHE": "TRUE",
        "VSI_CACHE_SIZE": "67108864",
    }
    with rasterio.Env(**env_opts):
        with rasterio.open(url) as src:
            for (lat_min, lat_max), band_regions in bands.items():
                _, row_top_f = latlon_to_pixel(lat_max, 0.0, src.transform, moon_radius_m=moon_r)
                _, row_bot_f = latlon_to_pixel(lat_min, 0.0, src.transform, moon_radius_m=moon_r)
                r0 = max(0, int(np.floor(row_top_f)))
                r1 = min(src.height, int(np.ceil(row_bot_f)))
                band_win = Window(col_off=0, row_off=r0, width=src.width, height=r1 - r0)
                print(
                    f"Streaming WAC band lat=[{lat_min}, {lat_max}] "
                    f"(rows {r0}:{r1}, ~{(r1-r0)*src.width/1e6:.1f} MB) for {len(band_regions)} regions..."
                )
                band_arr = src.read(1, window=band_win)

                for reg in band_regions:
                    c_left_f, _ = latlon_to_pixel(lat_min, reg["lon_min"], src.transform, moon_radius_m=moon_r)
                    c_right_f, _ = latlon_to_pixel(lat_min, reg["lon_max"], src.transform, moon_radius_m=moon_r)
                    c0 = max(0, int(np.floor(c_left_f)))
                    c1 = min(src.width, int(np.ceil(c_right_f)))
                    crop = band_arr[:, c0:c1]

                    crop_win = Window(col_off=c0, row_off=r0, width=c1 - c0, height=r1 - r0)
                    crop_transform: Affine = src.window_transform(crop_win)
                    out_path = regions_dir / f"{reg['name']}.tif"
                    profile = src.profile.copy()
                    profile.update(
                        driver="GTiff",
                        height=crop.shape[0],
                        width=crop.shape[1],
                        transform=crop_transform,
                        compress="lzw",
                        tiled=True,
                        blockxsize=256,
                        blockysize=256,
                    )
                    with rasterio.open(out_path, "w", **profile) as dst:
                        dst.write(crop, 1)
                    print(f"  Saved {out_path} ({crop.shape[1]}x{crop.shape[0]} px)")

    return [regions_dir / f"{r['name']}.tif" for r in regions]

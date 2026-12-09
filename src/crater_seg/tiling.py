"""Tile regional GeoTIFFs and Robbins crater masks into cached numpy archives + metadata."""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio

from .masks import filter_craters_for_bounds, rasterize_crater_masks
from .projection import MOON_RADIUS_M, simple_cylindrical_xy_to_latlon


def check_splits_disjoint(regions: list[dict]) -> None:
    """Assert that no two regions from different splits overlap geographically."""
    for i in range(len(regions)):
        for j in range(i + 1, len(regions)):
            a, b = regions[i], regions[j]
            if a["split"] == b["split"]:
                continue
            lat_overlap = (a["lat_min"] < b["lat_max"]) and (b["lat_min"] < a["lat_max"])
            lon_overlap = (a["lon_min"] < b["lon_max"]) and (b["lon_min"] < a["lon_max"])
            if lat_overlap and lon_overlap:
                raise ValueError(
                    f"Geographic overlap between {a['name']} ({a['split']}) and {b['name']} ({b['split']})"
                )


def build_tiles_and_metadata(cfg: dict) -> pd.DataFrame:
    """Rasterize crater masks per region, tile into 256x256 .npz files, and save metadata + dataset card."""
    check_splits_disjoint(cfg["regions"])

    data_cfg = cfg["data"]
    regions_dir = Path(data_cfg["regions_dir"])
    out_dir = Path(data_cfg["processed_dir"])
    tiles_dir = out_dir / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    tile_size = int(data_cfg["tile_size"])
    train_stride = int(data_cfg["train_stride"])
    eval_stride = int(data_cfg["eval_stride"])
    min_valid_frac = float(data_cfg["min_valid_fraction"])
    min_diam = float(data_cfg["min_crater_diam_km"])
    max_diam = float(data_cfg["max_crater_diam_km"])
    rim_w = int(data_cfg["rim_width_px"])
    moon_r = float(cfg["project"].get("moon_radius_m", MOON_RADIUS_M))

    print("Loading Robbins crater catalogue CSV...")
    robbins_df = pd.read_csv(
        data_cfg["robbins_csv"],
        usecols=["CRATER_ID", "LAT_CIRC_IMG", "LON_CIRC_IMG", "DIAM_CIRC_IMG"],
    )

    records: list[dict] = []
    all_region_instances: dict[str, list[dict]] = {}

    for reg in cfg["regions"]:
        name = reg["name"]
        split = reg["split"]
        tif_path = regions_dir / f"{name}.tif"
        stride = train_stride if split == "train" else eval_stride

        with rasterio.open(tif_path) as src:
            img = src.read(1)
            transform = src.transform
            nodata = src.nodata if src.nodata is not None else 0

        h, w = img.shape
        craters_sub = filter_craters_for_bounds(
            robbins_df,
            lat_min=reg["lat_min"],
            lat_max=reg["lat_max"],
            lon_min=reg["lon_min"],
            lon_max=reg["lon_max"],
            min_diam_km=min_diam,
            max_diam_km=max_diam,
        )
        interior_mask, rim_mask, instances = rasterize_crater_masks(
            craters_sub, height=h, width=w, transform=transform, rim_width_px=rim_w, moon_radius_m=moon_r
        )
        all_region_instances[name] = instances

        # Save region-level masks for inspection/visualization
        region_cache_dir = out_dir / "regions"
        region_cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            region_cache_dir / f"{name}_masks.npz",
            interior=interior_mask,
            rim=rim_mask,
        )

        # Build tile grid
        split_tile_dir = tiles_dir / split
        split_tile_dir.mkdir(parents=True, exist_ok=True)

        tile_idx = 0
        for r0 in range(0, h - tile_size + 1, stride):
            for c0 in range(0, w - tile_size + 1, stride):
                img_t = img[r0 : r0 + tile_size, c0 : c0 + tile_size]
                valid_frac = float(np.mean(img_t != nodata))
                if valid_frac < min_valid_frac:
                    continue

                int_t = interior_mask[r0 : r0 + tile_size, c0 : c0 + tile_size]
                rim_t = rim_mask[r0 : r0 + tile_size, c0 : c0 + tile_size]

                # Tile center lat/lon
                x_c, y_c = transform * (c0 + tile_size / 2.0, r0 + tile_size / 2.0)
                lat_c, lon_c = simple_cylindrical_xy_to_latlon(x_c, y_c, moon_radius_m=moon_r)

                # Craters overlapping this tile (flagging whether center is inside tile)
                tile_craters = []
                n_centered = 0
                for inst in instances:
                    cx_t = inst["cx"] - c0
                    cy_t = inst["cy"] - r0
                    if (
                        cx_t + inst["rx"] >= 0
                        and cx_t - inst["rx"] < tile_size
                        and cy_t + inst["ry"] >= 0
                        and cy_t - inst["ry"] < tile_size
                    ):
                        centered = (0 <= cx_t < tile_size) and (0 <= cy_t < tile_size)
                        if centered:
                            n_centered += 1
                        tile_craters.append(
                            {
                                "crater_id": inst["crater_id"],
                                "cx": cx_t,
                                "cy": cy_t,
                                "rx": inst["rx"],
                                "ry": inst["ry"],
                                "diam_km": inst["diam_km"],
                                "center_in_tile": centered,
                            }
                        )

                tile_id = f"{name}_{tile_idx:04d}"
                npz_path = split_tile_dir / f"{tile_id}.npz"
                np.savez_compressed(
                    npz_path,
                    image=img_t.astype(np.uint8),
                    interior=int_t.astype(np.uint8),
                    rim=rim_t.astype(np.uint8),
                )

                records.append(
                    {
                        "tile_id": tile_id,
                        "region": name,
                        "split": split,
                        "terrain": reg["terrain"],
                        "row_off": r0,
                        "col_off": c0,
                        "center_lat": float(lat_c),
                        "center_lon": float(lon_c),
                        "resolution_m_px": abs(float(transform.a)),
                        "valid_frac": valid_frac,
                        "crater_pixel_frac": float(np.mean(int_t > 0)),
                        "rim_pixel_frac": float(np.mean(rim_t > 0)),
                        "n_craters_centered": n_centered,
                        "craters_json": json.dumps(tile_craters),
                        "path": str(npz_path.as_posix()),
                    }
                )
                tile_idx += 1

        print(f"Region {name:18s} ({split:5s}): {tile_idx:4d} tiles, {len(instances):4d} craters centered in region")

    meta_df = pd.DataFrame(records)
    meta_path = out_dir / "tiles_metadata.csv"
    meta_df.to_csv(meta_path, index=False)

    # Save dataset card stats JSON
    card = {}
    for sp, grp in meta_df.groupby("split"):
        card[sp] = {
            "n_tiles": int(len(grp)),
            "n_regions": int(grp["region"].nunique()),
            "mean_crater_pixel_frac": float(grp["crater_pixel_frac"].mean()),
            "mean_rim_pixel_frac": float(grp["rim_pixel_frac"].mean()),
            "tiles_with_zero_craters": int((grp["n_craters_centered"] == 0).sum()),
            "total_craters_centered": int(grp["n_craters_centered"].sum()),
        }
    with open(out_dir / "dataset_card.json", "w", encoding="utf-8") as f:
        json.dump(card, f, indent=2)
    print("Dataset card summary:", json.dumps(card, indent=2))
    return meta_df

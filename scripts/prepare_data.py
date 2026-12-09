"""Step 1 entrypoint: download regional LROC WAC GeoTIFFs, verify Robbins CSV, and build tiled dataset."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.crater_seg.config import load_config
from src.crater_seg.download import download_regions, ensure_robbins_csv
from src.crater_seg.tiling import build_tiles_and_metadata


def main() -> None:
    cfg = load_config("configs/default.yaml")
    ensure_robbins_csv(cfg)
    download_regions(cfg)
    build_tiles_and_metadata(cfg)


if __name__ == "__main__":
    main()

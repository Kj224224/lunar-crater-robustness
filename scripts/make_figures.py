"""Generate all figures and print final test summary tables."""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.crater_seg.config import load_config
from src.crater_seg.visualize import generate_failure_gallery, plot_robustness_curves, plot_training_curves


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    p1 = plot_training_curves(Path("outputs"))
    p2 = plot_robustness_curves(Path("outputs/robustness_all.csv"), Path("outputs/figures"), metric_col="obj_f1", ylabel="Object F1 (IoU >= 0.3)", filename="robustness_obj_f1.png")
    p2b = plot_robustness_curves(Path("outputs/robustness_all.csv"), Path("outputs/figures"), metric_col="pixel_dice", ylabel="Pixel Dice", filename="robustness_pixel_dice.png")
    p3 = generate_failure_gallery(cfg, seed=int(cfg["project"]["seeds"][0]), out_dir=Path("outputs/figures"))
    print("Generated figures:", p1, p2, p2b, p3)

    df = pd.read_csv("outputs/robustness_all.csv")
    clean = df[df["family"] == "clean"]
    print("\n=== Clean Test Performance (mean +/- std across seeds) ===")
    cols = ["pixel_iou", "pixel_dice", "pixel_precision", "pixel_recall", "obj_precision", "obj_recall", "obj_f1", "obj_f1_iou05"]
    for m_name, grp in clean.groupby("model"):
        parts = []
        for c in cols:
            mu = grp[c].mean()
            sd = grp[c].std(ddof=1) if len(grp) > 1 else 0.0
            parts.append(f"{c}={mu:.4f}+/-{sd:.4f}")
        print(f"  {m_name:10s}: " + " | ".join(parts))


if __name__ == "__main__":
    main()

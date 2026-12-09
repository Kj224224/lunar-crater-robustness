"""Train ResNet18-UNet across 3 fixed seeds (standard and/or robust-augmented mitigation)."""

import argparse
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.crater_seg.config import load_config
from src.crater_seg.train import train_single_run


def summarize_runs(runs: list[dict]) -> dict:
    keys = ["pixel_iou", "pixel_dice", "pixel_precision", "pixel_recall", "obj_precision", "obj_recall", "obj_f1", "obj_f1_iou05"]
    agg = {}
    for k in keys:
        vals = [r[k] for r in runs]
        agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
    bins = {}
    for b_lbl in runs[0]["diameter_bins"].keys():
        bins[b_lbl] = {}
        for mk in ["precision", "recall", "f1"]:
            vals = [r["diameter_bins"][b_lbl][mk] for r in runs]
            bins[b_lbl][mk] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
    agg["diameter_bins"] = bins
    return agg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--augment-robust", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seeds = [int(s) for s in cfg["project"]["seeds"]]
    variant = "unet_aug" if args.augment_robust else "unet_base"
    out_root = Path("outputs") / variant
    out_root.mkdir(parents=True, exist_ok=True)

    runs = []
    for seed in seeds:
        print(f"\n=== Training {variant} | seed={seed} ===")
        res = train_single_run(cfg, seed=seed, run_dir=out_root / f"seed_{seed}", augment_robust=args.augment_robust)
        runs.append(res)

    summary = {"variant": variant, "seeds": seeds, "val_summary": summarize_runs(runs), "per_seed": runs}
    with open(out_root / "val_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n{variant} validation summary (mean +/- std):")
    for k, v in summary["val_summary"].items():
        if k != "diameter_bins":
            print(f"  {k:16s}: {v['mean']:.4f} +/- {v['std']:.4f}")


if __name__ == "__main__":
    main()

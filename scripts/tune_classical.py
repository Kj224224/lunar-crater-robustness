"""Tune classical crater baseline strictly on the full validation split (357 tiles)."""

from dataclasses import asdict
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.crater_seg.classical import (
    ClassicalParams,
    circles_to_segmentation,
    detect_classical_candidates,
)
from src.crater_seg.config import load_config
from src.crater_seg.metrics import CraterMetricsAccumulator


def main() -> None:
    cfg = load_config("configs/default.yaml")
    meta = pd.read_csv(Path(cfg["data"]["processed_dir"]) / "tiles_metadata.csv")
    val_df = meta[meta["split"] == "val"].reset_index(drop=True)

    best_score = -1.0
    best_params = None
    best_metrics = None

    for p2_s, p2_l in [(18, 22), (20, 24), (22, 26), (25, 28)]:
        base_p = ClassicalParams(hough_param2_small=p2_s, hough_param2_large=p2_l)
        # Cache candidate circles once per Hough setting so dipole_thr sweep is instant
        cached = []
        for _, row in val_df.iterrows():
            d = np.load(row["path"])
            _, cands = detect_classical_candidates(d["image"], base_p)
            cached.append((cands, d["interior"], row["craters_json"]))

        for dip_thr in [0.40, 0.55, 0.70, 0.85]:
            p = ClassicalParams(hough_param2_small=p2_s, hough_param2_large=p2_l, dipole_thr=dip_thr)
            acc = CraterMetricsAccumulator(iou_thr=0.3, iou_thr_strict=0.5, min_gt_area_px=20)
            for cands, gt_int, cjson in cached:
                fg, labels, insts = circles_to_segmentation(cands, gt_int.shape, p)
                acc.update(fg, gt_int, labels, insts, cjson)
            s = acc.summary()
            combo = 0.5 * s["pixel_dice"] + 0.5 * s["obj_f1"]
            print(
                f"p2=({p2_s},{p2_l}) dip={dip_thr:.2f} -> "
                f"px_iou={s['pixel_iou']:.4f} px_dice={s['pixel_dice']:.4f} "
                f"obj_P={s['obj_precision']:.4f} obj_R={s['obj_recall']:.4f} obj_F1={s['obj_f1']:.4f} "
                f"(combo={combo:.4f})"
            )
            if combo > best_score:
                best_score = combo
                best_params = p
                best_metrics = s

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "classical_best_params.json", "w", encoding="utf-8") as f:
        json.dump({"params": asdict(best_params), "val_metrics": best_metrics}, f, indent=2)
    print("\nBest classical params (validation):", asdict(best_params))
    print("Best classical validation metrics:", json.dumps(best_metrics, indent=2))


if __name__ == "__main__":
    main()

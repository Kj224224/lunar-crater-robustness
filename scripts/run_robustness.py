"""Evaluate classical baseline, U-Net base (3 seeds), and U-Net augmented (3 seeds) on test & shifts."""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.crater_seg.classical import ClassicalParams, predict_classical
from src.crater_seg.config import load_config
from src.crater_seg.dataset import normalize_image
from src.crater_seg.metrics import CraterMetricsAccumulator, extract_predicted_instances
from src.crater_seg.model import ResNet18UNet
from src.crater_seg.robustness import get_shift_suite


def eval_classical_suite(test_df: pd.DataFrame, params: ClassicalParams, suite: list[dict], iou_thr: float, min_area: int) -> list[dict]:
    rows = []
    # Preload test arrays once
    tiles = [(np.load(r["path"])["image"], np.load(r["path"])["interior"], r["craters_json"]) for _, r in test_df.iterrows()]
    for cond in suite:
        acc = CraterMetricsAccumulator(iou_thr=iou_thr, iou_thr_strict=0.5, min_gt_area_px=min_area)
        for idx, (img, gt_int, cjson) in enumerate(tiles):
            shifted = cond["fn"](img, idx)
            fg, labels, insts = predict_classical(shifted, params)
            acc.update(fg, gt_int, labels, insts, cjson)
        s = acc.summary()
        rows.append({"model": "classical", "seed": 0, "family": cond["family"], "level": cond["level"], "label": cond["label"], "metrics": s})
        print(f"[classical | {cond['label']:10s}] px_iou={s['pixel_iou']:.4f} px_dice={s['pixel_dice']:.4f} obj_F1={s['obj_f1']:.4f}")
    return rows


@torch.no_grad()
def eval_unet_suite(
    variant_dir: Path,
    variant_name: str,
    seeds: list[int],
    test_df: pd.DataFrame,
    suite: list[dict],
    pixel_thr: float,
    iou_thr: float,
    min_area: int,
    batch_size: int = 16,
) -> list[dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tiles = [(r["tile_id"], np.load(r["path"])["image"], np.load(r["path"])["interior"], r["craters_json"]) for _, r in test_df.iterrows()]
    rows = []

    for seed in seeds:
        ckpt_path = variant_dir / f"seed_{seed}" / "best.pt"
        if not ckpt_path.exists():
            print(f"Skipping missing {ckpt_path}")
            continue
        model = ResNet18UNet(pretrained=False, out_channels=2).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        for cond in suite:
            acc = CraterMetricsAccumulator(iou_thr=iou_thr, iou_thr_strict=0.5, min_gt_area_px=min_area)
            # Batch inference on GPU
            n = len(tiles)
            for start in range(0, n, batch_size):
                batch = tiles[start : start + batch_size]
                xs = []
                for j, (_, img, _, _) in enumerate(batch):
                    shifted = cond["fn"](img, start + j)
                    xs.append(normalize_image(shifted)[None, ...])
                x_t = torch.from_numpy(np.stack(xs, axis=0).astype(np.float32)).to(device)
                probs = torch.sigmoid(model(x_t)).cpu().numpy()

                for b_i, (_, _, gt_int, cjson) in enumerate(batch):
                    p_int, p_rim = probs[b_i, 0], probs[b_i, 1]
                    pred_fg = p_int >= pixel_thr
                    labels, insts = extract_predicted_instances(p_int, p_rim, pixel_thr=pixel_thr, min_area_px=min_area)
                    acc.update(pred_fg, gt_int, labels, insts, cjson)

            s = acc.summary()
            rows.append({"model": variant_name, "seed": seed, "family": cond["family"], "level": cond["level"], "label": cond["label"], "metrics": s})
            print(f"[{variant_name} seed={seed} | {cond['label']:10s}] px_iou={s['pixel_iou']:.4f} px_dice={s['pixel_dice']:.4f} obj_F1={s['obj_f1']:.4f}")
    return rows


def flatten_rows(rows: list[dict]) -> pd.DataFrame:
    flat = []
    for r in rows:
        m = r["metrics"]
        d = {
            "model": r["model"],
            "seed": r["seed"],
            "family": r["family"],
            "level": r["level"],
            "label": r["label"],
            "pixel_iou": m["pixel_iou"],
            "pixel_dice": m["pixel_dice"],
            "pixel_precision": m["pixel_precision"],
            "pixel_recall": m["pixel_recall"],
            "obj_precision": m["obj_precision"],
            "obj_recall": m["obj_recall"],
            "obj_f1": m["obj_f1"],
            "obj_f1_iou05": m["obj_f1_iou05"],
        }
        for b_lbl, b_vals in m["diameter_bins"].items():
            key_prefix = b_lbl.replace(" ", "_").replace("+", "plus").replace("-", "_")
            d[f"bin_{key_prefix}_f1"] = b_vals["f1"]
            d[f"bin_{key_prefix}_recall"] = b_vals["recall"]
            d[f"bin_{key_prefix}_precision"] = b_vals["precision"]
        flat.append(d)
    return pd.DataFrame(flat)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--models", nargs="+", default=["classical", "unet_base", "unet_aug"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    meta = pd.read_csv(Path(cfg["data"]["processed_dir"]) / "tiles_metadata.csv")
    test_df = meta[meta["split"] == "test"].reset_index(drop=True)

    ecfg = cfg["evaluation"]
    iou_thr = float(ecfg["object_iou_threshold"])
    pixel_thr = float(ecfg["pixel_threshold"])
    min_area = int(ecfg["min_object_area_px"])
    seeds = [int(s) for s in cfg["project"]["seeds"]]
    suite = get_shift_suite()

    out_dir = Path("outputs")
    all_rows = []

    if "classical" in args.models:
        with open(out_dir / "classical_best_params.json", "r", encoding="utf-8") as f:
            c_cfg = json.load(f)["params"]
        c_params = ClassicalParams(**c_cfg)
        c_rows = eval_classical_suite(test_df, c_params, suite, iou_thr=iou_thr, min_area=min_area)
        with open(out_dir / "robustness_classical.json", "w", encoding="utf-8") as f:
            json.dump(c_rows, f, indent=2)
        all_rows.extend(c_rows)

    if "unet_base" in args.models:
        u_rows = eval_unet_suite(out_dir / "unet_base", "unet_base", seeds, test_df, suite, pixel_thr, iou_thr, min_area)
        with open(out_dir / "robustness_unet_base.json", "w", encoding="utf-8") as f:
            json.dump(u_rows, f, indent=2)
        all_rows.extend(u_rows)

    if "unet_aug" in args.models:
        a_rows = eval_unet_suite(out_dir / "unet_aug", "unet_aug", seeds, test_df, suite, pixel_thr, iou_thr, min_area)
        with open(out_dir / "robustness_unet_aug.json", "w", encoding="utf-8") as f:
            json.dump(a_rows, f, indent=2)
        all_rows.extend(a_rows)

    # Merge any previously saved robustness JSONs for combined CSV
    combined = []
    for fname in ["robustness_classical.json", "robustness_unet_base.json", "robustness_unet_aug.json"]:
        p = out_dir / fname
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                combined.extend(json.load(f))
    if combined:
        df = flatten_rows(combined)
        df.to_csv(out_dir / "robustness_all.csv", index=False)
        print(f"\nSaved combined robustness table to {out_dir / 'robustness_all.csv'} ({len(df)} rows)")


if __name__ == "__main__":
    main()

"""Pixel-level and diameter-binned object-level crater evaluation metrics."""

from __future__ import annotations
import json
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from skimage.draw import ellipse
from skimage.feature import peak_local_max
from skimage.measure import regionprops
from skimage.segmentation import watershed


DIAMETER_BINS = [(1.0, 2.0, "1-2 km"), (2.0, 5.0, "2-5 km"), (5.0, 15.0, "5-15 km"), (15.0, 100.0, "15+ km")]


def _bin_label(diam_km: float) -> str:
    for lo, hi, lbl in DIAMETER_BINS:
        if lo <= diam_km < hi:
            return lbl
    return "15+ km"


def extract_predicted_instances(
    prob_interior: np.ndarray,
    prob_rim: np.ndarray | None = None,
    pixel_thr: float = 0.5,
    rim_thr: float = 0.35,
    min_area_px: int = 20,
    min_peak_dist: int = 6,
) -> tuple[np.ndarray, list[dict]]:
    """
    Convert pixel probability maps into separated instance masks via watershed.

    When `prob_rim` is provided, cores are seeded by `(prob_interior > pixel_thr) & (prob_rim < rim_thr)`
    augmented with distance-transform peaks so touching/nested craters separate cleanly.
    """
    fg = prob_interior >= pixel_thr
    if not np.any(fg):
        return np.zeros(prob_interior.shape, dtype=np.int32), []

    edt = ndimage.distance_transform_edt(fg)
    edt_smooth = ndimage.gaussian_filter(edt, sigma=1.0)

    if prob_rim is not None:
        core = fg & (prob_rim < rim_thr) & (edt >= 1.5)
        labeled_core, n_core = ndimage.label(core)
        if n_core > 0:
            markers = labeled_core
        else:
            coords = peak_local_max(edt_smooth, min_distance=min_peak_dist, labels=fg.astype(np.int32), exclude_border=False)
            markers = np.zeros(prob_interior.shape, dtype=np.int32)
            for i, (r, c) in enumerate(coords, start=1):
                markers[r, c] = i
    else:
        coords = peak_local_max(edt_smooth, min_distance=min_peak_dist, labels=fg.astype(np.int32), exclude_border=False)
        markers = np.zeros(prob_interior.shape, dtype=np.int32)
        for i, (r, c) in enumerate(coords, start=1):
            markers[r, c] = i

    if markers.max() == 0:
        labels_raw, _ = ndimage.label(fg)
    else:
        # Elevate watershed basins along predicted rims when available
        surface = -edt
        if prob_rim is not None:
            surface = surface + 3.0 * prob_rim
        labels_raw = watershed(surface, markers, mask=fg)

    # Filter tiny specks and re-index 1..K
    clean_labels = np.zeros_like(labels_raw, dtype=np.int32)
    instances: list[dict] = []
    next_id = 1
    for prop in regionprops(labels_raw):
        if prop.area < min_area_px:
            continue
        clean_labels[labels_raw == prop.label] = next_id
        # Equivalent diameter in km assuming 100 m/px (0.1 km/px)
        est_diam_km = 2.0 * np.sqrt(prop.area / np.pi) * 0.1
        instances.append(
            {
                "pred_id": next_id,
                "area": int(prop.area),
                "cy": float(prop.centroid[0]),
                "cx": float(prop.centroid[1]),
                "est_diam_km": float(est_diam_km),
                "bbox": prop.bbox,
            }
        )
        next_id += 1
    return clean_labels, instances


def _rasterize_gt_crater(crater: dict, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), dtype=bool)
    rr, cc = ellipse(crater["cy"], crater["cx"], crater["ry"], crater["rx"], shape=shape)
    mask[rr, cc] = True
    return mask


class CraterMetricsAccumulator:
    """Accumulates global pixel confusion counts and object-level crater matches across tiles."""

    def __init__(self, iou_thr: float = 0.3, iou_thr_strict: float = 0.5, min_gt_area_px: int = 20):
        self.iou_thr = iou_thr
        self.iou_thr_strict = iou_thr_strict
        self.min_gt_area_px = min_gt_area_px

        self.px_tp = 0
        self.px_fp = 0
        self.px_fn = 0

        self.obj_tp = 0
        self.obj_fp = 0
        self.obj_fn = 0
        self.obj_tp_strict = 0

        self.bin_stats = {lbl: {"tp": 0, "fp": 0, "fn": 0} for _, _, lbl in DIAMETER_BINS}

    def update(
        self,
        pred_fg: np.ndarray,
        gt_interior: np.ndarray,
        pred_labels: np.ndarray,
        pred_instances: list[dict],
        craters_json: str | list[dict],
    ) -> dict:
        pred_b = pred_fg.astype(bool)
        gt_b = gt_interior.astype(bool)

        tp = int(np.sum(pred_b & gt_b))
        fp = int(np.sum(pred_b & ~gt_b))
        fn = int(np.sum(~pred_b & gt_b))
        self.px_tp += tp
        self.px_fp += fp
        self.px_fn += fn

        craters = json.loads(craters_json) if isinstance(craters_json, str) else craters_json
        h, w = gt_b.shape

        gt_centered = []
        gt_border = []
        for c in craters:
            m = _rasterize_gt_crater(c, (h, w))
            area = int(m.sum())
            if area < self.min_gt_area_px:
                continue
            entry = {"mask": m, "diam_km": float(c["diam_km"]), "bin": _bin_label(float(c["diam_km"]))}
            if c.get("center_in_tile", True):
                gt_centered.append(entry)
            else:
                gt_border.append(entry)

        # Build IoU matrix between predicted instances and centered GT craters
        n_p = len(pred_instances)
        n_g = len(gt_centered)
        matched_pred = set()
        matched_gt = set()

        if n_p > 0 and n_g > 0:
            iou_mat = np.zeros((n_p, n_g), dtype=np.float64)
            for i, p in enumerate(pred_instances):
                p_mask = pred_labels == p["pred_id"]
                p_area = p["area"]
                r0, c0, r1, c1 = p["bbox"]
                for j, g in enumerate(gt_centered):
                    g_mask = g["mask"]
                    inter = int(np.sum(p_mask[r0:r1, c0:c1] & g_mask[r0:r1, c0:c1]))
                    if inter == 0:
                        continue
                    union = p_area + int(g_mask.sum()) - inter
                    iou_mat[i, j] = inter / union if union > 0 else 0.0

            row_ind, col_ind = linear_sum_assignment(-iou_mat)
            for i, j in zip(row_ind, col_ind):
                iou_val = iou_mat[i, j]
                if iou_val >= self.iou_thr:
                    matched_pred.add(i)
                    matched_gt.add(j)
                    self.obj_tp += 1
                    self.bin_stats[gt_centered[j]["bin"]]["tp"] += 1
                    if iou_val >= self.iou_thr_strict:
                        self.obj_tp_strict += 1

        # Unmatched GTs -> FN
        tile_fn = 0
        for j, g in enumerate(gt_centered):
            if j not in matched_gt:
                self.obj_fn += 1
                self.bin_stats[g["bin"]]["fn"] += 1
                tile_fn += 1

        # Unmatched preds -> ignore if they match a partial border GT crater, else FP
        tile_fp = 0
        for i, p in enumerate(pred_instances):
            if i in matched_pred:
                continue
            p_mask = pred_labels == p["pred_id"]
            p_area = p["area"]
            r0, c0, r1, c1 = p["bbox"]
            is_border_match = False
            for bg in gt_border:
                g_mask = bg["mask"]
                inter = int(np.sum(p_mask[r0:r1, c0:c1] & g_mask[r0:r1, c0:c1]))
                if inter > 0:
                    union = p_area + int(g_mask.sum()) - inter
                    if union > 0 and (inter / union) >= self.iou_thr:
                        is_border_match = True
                        break
            if not is_border_match:
                self.obj_fp += 1
                self.bin_stats[_bin_label(p["est_diam_km"])]["fp"] += 1
                tile_fp += 1

        return {"tile_tp": len(matched_pred), "tile_fp": tile_fp, "tile_fn": tile_fn}

    def summary(self) -> dict:
        eps = 1e-8
        px_iou = self.px_tp / (self.px_tp + self.px_fp + self.px_fn + eps)
        px_dice = 2 * self.px_tp / (2 * self.px_tp + self.px_fp + self.px_fn + eps)
        px_prec = self.px_tp / (self.px_tp + self.px_fp + eps)
        px_rec = self.px_tp / (self.px_tp + self.px_fn + eps)

        obj_prec = self.obj_tp / (self.obj_tp + self.obj_fp + eps)
        obj_rec = self.obj_tp / (self.obj_tp + self.obj_fn + eps)
        obj_f1 = 2 * obj_prec * obj_rec / (obj_prec + obj_rec + eps)

        obj_prec_strict = self.obj_tp_strict / (self.obj_tp + self.obj_fp + eps)
        obj_rec_strict = self.obj_tp_strict / (self.obj_tp + self.obj_fn + eps)
        obj_f1_strict = 2 * obj_prec_strict * obj_rec_strict / (obj_prec_strict + obj_rec_strict + eps)

        bins_out = {}
        for _, _, lbl in DIAMETER_BINS:
            s = self.bin_stats[lbl]
            tp, fp, fn = s["tp"], s["fp"], s["fn"]
            p = tp / (tp + fp + eps)
            r = tp / (tp + fn + eps)
            f1 = 2 * p * r / (p + r + eps)
            bins_out[lbl] = {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}

        return {
            "pixel_iou": float(px_iou),
            "pixel_dice": float(px_dice),
            "pixel_precision": float(px_prec),
            "pixel_recall": float(px_rec),
            "obj_precision": float(obj_prec),
            "obj_recall": float(obj_rec),
            "obj_f1": float(obj_f1),
            "obj_f1_iou05": float(obj_f1_strict),
            "obj_tp": self.obj_tp,
            "obj_fp": self.obj_fp,
            "obj_fn": self.obj_fn,
            "diameter_bins": bins_out,
        }

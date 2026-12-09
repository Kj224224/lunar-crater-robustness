"""Unit tests for pixel and object-level crater evaluation metrics."""

import json
import numpy as np
import pytest
from skimage.draw import ellipse

from src.crater_seg.metrics import CraterMetricsAccumulator, extract_predicted_instances


def test_metrics_perfect_match_and_border_ignore():
    h, w = 256, 256
    # One centered crater at (128, 128) diam=2.0 km (r=10 px), one border crater at (2, 128) r=10 px
    craters = [
        {"crater_id": "C1", "cx": 128.0, "cy": 128.0, "rx": 10.0, "ry": 10.0, "diam_km": 2.0, "center_in_tile": True},
        {"crater_id": "C_EDGE", "cx": -2.0, "cy": 128.0, "rx": 10.0, "ry": 10.0, "diam_km": 2.0, "center_in_tile": False},
    ]
    gt = np.zeros((h, w), dtype=np.uint8)
    for c in craters:
        rr, cc = ellipse(c["cy"], c["cx"], c["ry"], c["rx"], shape=(h, w))
        gt[rr, cc] = 1

    prob = gt.astype(np.float32)
    labels, insts = extract_predicted_instances(prob, pixel_thr=0.5, min_area_px=20)
    assert len(insts) == 2

    acc = CraterMetricsAccumulator(iou_thr=0.3)
    res = acc.update(gt, gt, labels, insts, json.dumps(craters))
    s = acc.summary()
    assert res["tile_tp"] == 1
    assert res["tile_fp"] == 0  # border crater matched C_EDGE so not penalized as FP
    assert res["tile_fn"] == 0
    assert s["pixel_iou"] == pytest.approx(1.0)
    assert s["obj_f1"] == pytest.approx(1.0)
    assert s["diameter_bins"]["2-5 km"]["tp"] == 1


def test_metrics_miss_and_false_positive():
    h, w = 256, 256
    craters = [
        {"crater_id": "C1", "cx": 60.0, "cy": 60.0, "rx": 10.0, "ry": 10.0, "diam_km": 2.0, "center_in_tile": True},
    ]
    gt = np.zeros((h, w), dtype=np.uint8)
    rr, cc = ellipse(60.0, 60.0, 10.0, 10.0, shape=(h, w))
    gt[rr, cc] = 1

    # Predict a disjoint crater at (180, 180)
    pred = np.zeros((h, w), dtype=np.uint8)
    rr2, cc2 = ellipse(180.0, 180.0, 10.0, 10.0, shape=(h, w))
    pred[rr2, cc2] = 1

    labels, insts = extract_predicted_instances(pred.astype(np.float32), pixel_thr=0.5, min_area_px=20)
    acc = CraterMetricsAccumulator(iou_thr=0.3)
    res = acc.update(pred, gt, labels, insts, json.dumps(craters))
    s = acc.summary()
    assert res["tile_tp"] == 0
    assert res["tile_fp"] == 1
    assert res["tile_fn"] == 1
    assert s["obj_f1"] == pytest.approx(0.0)

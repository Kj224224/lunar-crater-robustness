"""Training and evaluation utilities for ResNet18-UNet crater segmentation."""

from __future__ import annotations
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import set_seed
from .dataset import CraterTileDataset
from .metrics import CraterMetricsAccumulator, extract_predicted_instances
from .model import CraterSegLoss, ResNet18UNet


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    pixel_thr: float = 0.5,
    rim_thr: float = 0.35,
    iou_thr: float = 0.3,
    min_area_px: int = 20,
    compute_objects: bool = True,
) -> tuple[dict, list[dict]]:
    """Evaluate model on a DataLoader and return (metrics_dict, per_tile_records)."""
    model.eval()
    acc = CraterMetricsAccumulator(iou_thr=iou_thr, iou_thr_strict=0.5, min_gt_area_px=min_area_px)
    tile_records: list[dict] = []

    px_tp = px_fp = px_fn = 0
    for x, y, info in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        probs = torch.sigmoid(logits).cpu().numpy()
        y_np = y.numpy()

        for b in range(x.shape[0]):
            p_int = probs[b, 0]
            p_rim = probs[b, 1]
            gt_int = y_np[b, 0] > 0.5
            pred_fg = p_int >= pixel_thr

            if compute_objects:
                labels, insts = extract_predicted_instances(
                    p_int, p_rim, pixel_thr=pixel_thr, rim_thr=rim_thr, min_area_px=min_area_px
                )
                t_res = acc.update(pred_fg, gt_int, labels, insts, info["craters_json"][b])
                tile_records.append(
                    {
                        "tile_id": info["tile_id"][b],
                        **t_res,
                        "px_iou": float(np.sum(pred_fg & gt_int) / max(1, np.sum(pred_fg | gt_int))),
                    }
                )
            else:
                px_tp += int(np.sum(pred_fg & gt_int))
                px_fp += int(np.sum(pred_fg & ~gt_int))
                px_fn += int(np.sum(~pred_fg & gt_int))

    if compute_objects:
        return acc.summary(), tile_records

    eps = 1e-8
    return {
        "pixel_iou": float(px_tp / (px_tp + px_fp + px_fn + eps)),
        "pixel_dice": float(2 * px_tp / (2 * px_tp + px_fp + px_fn + eps)),
        "pixel_precision": float(px_tp / (px_tp + px_fp + eps)),
        "pixel_recall": float(px_tp / (px_tp + px_fn + eps)),
    }, []


def train_single_run(
    cfg: dict,
    seed: int,
    run_dir: Path,
    augment_robust: bool = False,
) -> dict:
    """Train ResNet18UNet for one fixed seed and save checkpoint, curves, and val metrics."""
    set_seed(seed)
    run_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = pd.read_csv(Path(cfg["data"]["processed_dir"]) / "tiles_metadata.csv")

    tcfg = cfg["training"]
    ecfg = cfg["evaluation"]

    train_ds = CraterTileDataset(meta, "train", augment_geom=True, augment_robust=augment_robust, seed=seed)
    val_ds = CraterTileDataset(meta, "val", augment_geom=False, augment_robust=False, seed=seed)

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=int(tcfg["batch_size"]), shuffle=True,
        num_workers=int(tcfg["num_workers"]), pin_memory=True, generator=g,
    )
    val_loader = DataLoader(
        val_ds, batch_size=int(tcfg["batch_size"]), shuffle=False,
        num_workers=int(tcfg["num_workers"]), pin_memory=True,
    )

    model = ResNet18UNet(pretrained=bool(tcfg["pretrained_encoder"]), out_channels=2).to(device)
    criterion = CraterSegLoss(
        bce_weight=float(tcfg["bce_weight"]),
        dice_weight=float(tcfg["dice_weight"]),
        rim_loss_weight=float(tcfg["rim_loss_weight"]),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"]))
    epochs = int(tcfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    use_amp = bool(tcfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_dice = -1.0
    best_ckpt = run_dir / "best.pt"
    history: list[dict] = []

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
            loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_loss = running_loss / max(1, n_batches)
        val_px, _ = evaluate_model(
            model, val_loader, device,
            pixel_thr=float(ecfg["pixel_threshold"]),
            compute_objects=False,
        )
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_pixel_iou": val_px["pixel_iou"],
            "val_pixel_dice": val_px["pixel_dice"],
            "val_pixel_precision": val_px["pixel_precision"],
            "val_pixel_recall": val_px["pixel_recall"],
            "lr": float(scheduler.get_last_lr()[0]),
        }
        history.append(row)

        if val_px["pixel_dice"] > best_dice:
            best_dice = val_px["pixel_dice"]
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "seed": seed, "val_pixel_dice": best_dice}, best_ckpt)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"[seed={seed} | aug={augment_robust}] Epoch {epoch:02d}/{epochs} | "
                f"loss={train_loss:.4f} | val_iou={val_px['pixel_iou']:.4f} val_dice={val_px['pixel_dice']:.4f} "
                f"(best={best_dice:.4f}, {time.time()-t0:.1f}s)"
            )

    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

    # Load best checkpoint and run full pixel + object-level validation evaluation
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    val_full, _ = evaluate_model(
        model, val_loader, device,
        pixel_thr=float(ecfg["pixel_threshold"]),
        iou_thr=float(ecfg["object_iou_threshold"]),
        min_area_px=int(ecfg["min_object_area_px"]),
        compute_objects=True,
    )
    val_full["best_epoch"] = int(ckpt["epoch"])
    val_full["seed"] = seed
    val_full["augment_robust"] = augment_robust
    with open(run_dir / "val_metrics.json", "w", encoding="utf-8") as f:
        json.dump(val_full, f, indent=2)
    return val_full

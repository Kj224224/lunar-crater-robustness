"""Generate training curves, robustness plots, and failure-case gallery."""

from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .classical import ClassicalParams, predict_classical
from .dataset import normalize_image
from .metrics import CraterMetricsAccumulator, extract_predicted_instances
from .model import ResNet18UNet


def plot_training_curves(out_dir: Path = Path("outputs")) -> Path:
    """Plot train loss and validation IoU/Dice across 3 seeds for base and augmented U-Net."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for variant, label, color in [
        ("unet_base", "ResNet18-UNet (Standard)", "#1f77b4"),
        ("unet_aug", "ResNet18-UNet (Illum+Scale Aug)", "#2ca02c"),
    ]:
        vdir = out_dir / variant
        histories = [pd.read_csv(p) for p in sorted(vdir.glob("seed_*/history.csv"))]
        if not histories:
            continue
        epochs = histories[0]["epoch"].to_numpy()
        losses = np.stack([h["train_loss"].to_numpy() for h in histories], axis=0)
        dices = np.stack([h["val_pixel_dice"].to_numpy() for h in histories], axis=0)

        m_loss, s_loss = losses.mean(axis=0), losses.std(axis=0)
        m_dice, s_dice = dices.mean(axis=0), dices.std(axis=0)

        axes[0].plot(epochs, m_loss, label=label, color=color, linewidth=2)
        axes[0].fill_between(epochs, m_loss - s_loss, m_loss + s_loss, color=color, alpha=0.2)

        axes[1].plot(epochs, m_dice, label=label, color=color, linewidth=2)
        axes[1].fill_between(epochs, m_dice - s_dice, m_dice + s_dice, color=color, alpha=0.2)

    axes[0].set_title("Training Loss (mean +/- std across 3 seeds)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE + Dice Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Validation Pixel Dice (mean +/- std across 3 seeds)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Pixel Dice")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig_path = out_dir / "figures" / "training_curves.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)
    return fig_path


def plot_robustness_curves(
    csv_path: Path = Path("outputs/robustness_all.csv"),
    out_dir: Path = Path("outputs/figures"),
    metric_col: str = "obj_f1",
    ylabel: str = "Object F1 (IoU >= 0.3)",
    filename: str = "robustness_obj_f1.png",
) -> Path:
    """Plot a metric vs. shift magnitude across classical, base U-Net, and augmented U-Net."""
    df = pd.read_csv(csv_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    families = [
        ("illum_gain_synthetic", "Synthetic Gain (brightness factor)", "Gain Factor"),
        ("illum_gamma_synthetic", "Synthetic Gamma (tone curve)", "Gamma"),
        ("illum_shading_synthetic", "Synthetic Directional Shading", "Shading Strength"),
        ("resolution_factor", "Resolution Downsampling", "Downsample Factor (x)"),
        ("gaussian_noise_sigma", "Additive Gaussian Noise", "Sigma (DN)"),
        ("jpeg_quality", "JPEG Compression Quality", "JPEG Quality (lower = stronger)"),
    ]

    model_styles = [
        ("classical", "Classical (2-Scale Hough+Dipole)", "#d62728", "--", "o"),
        ("unet_base", "ResNet18-UNet (Standard, 3 seeds)", "#1f77b4", "-", "s"),
        ("unet_aug", "ResNet18-UNet (Aug Mitigation, 3 seeds)", "#2ca02c", "-", "^"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    clean_df = df[df["family"] == "clean"]

    for ax, (fam, title, xlabel) in zip(axes.flat, families):
        sub_fam = df[df["family"] == fam]
        for m_name, m_lbl, color, ls, marker in model_styles:
            m_sub = sub_fam[sub_fam["model"] == m_name]
            if m_sub.empty:
                continue
            # Include clean baseline point at appropriate x
            c_pt = clean_df[clean_df["model"] == m_name].copy()
            if fam in ("illum_gain_synthetic", "illum_gamma_synthetic", "resolution_factor"):
                c_pt["level"] = 1.0
            elif fam in ("illum_shading_synthetic", "gaussian_noise_sigma"):
                c_pt["level"] = 0.0
            elif fam == "jpeg_quality":
                c_pt["level"] = 100.0
            merged = pd.concat([c_pt, m_sub], ignore_index=True)

            grp = merged.groupby("level")[metric_col].agg(["mean", "std"]).reset_index().sort_values("level")
            x = grp["level"].to_numpy()
            y = grp["mean"].to_numpy()
            err = grp["std"].fillna(0.0).to_numpy()
            ax.plot(x, y, label=m_lbl, color=color, linestyle=ls, marker=marker, linewidth=2)
            if np.any(err > 0):
                ax.fill_between(x, y - err, y + err, color=color, alpha=0.18)

        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_ylim(0.0, max(0.75, df[metric_col].max() + 0.08))
        ax.grid(alpha=0.3)
        if fam == "jpeg_quality":
            ax.invert_xaxis()

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.99), frameon=True)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig_path = out_dir / filename
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)
    return fig_path


@torch.no_grad()
def generate_failure_gallery(cfg: dict, seed: int = 42, out_dir: Path = Path("outputs/figures")) -> Path:
    """Create a gallery of test tiles showing GT, Classical, and U-Net predictions across failure/success modes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(Path(cfg["data"]["processed_dir"]) / "tiles_metadata.csv")
    test_df = meta[meta["split"] == "test"].reset_index(drop=True)

    with open("outputs/classical_best_params.json", "r", encoding="utf-8") as f:
        c_params = ClassicalParams(**json.load(f)["params"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet18UNet(pretrained=False, out_channels=2).to(device)
    ckpt = torch.load(f"outputs/unet_base/seed_{seed}/best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    pixel_thr = float(cfg["evaluation"]["pixel_threshold"])
    iou_thr = float(cfg["evaluation"]["object_iou_threshold"])
    min_area = int(cfg["evaluation"]["min_object_area_px"])

    tile_stats = []
    for idx, row in test_df.iterrows():
        d = np.load(row["path"])
        img, gt_int = d["image"], d["interior"]
        x_t = torch.from_numpy(normalize_image(img)[None, None, ...].astype(np.float32)).to(device)
        probs = torch.sigmoid(model(x_t)).cpu().numpy()[0]
        p_int, p_rim = probs[0], probs[1]
        u_fg = p_int >= pixel_thr
        u_lbl, u_inst = extract_predicted_instances(p_int, p_rim, pixel_thr=pixel_thr, min_area_px=min_area)
        acc = CraterMetricsAccumulator(iou_thr=iou_thr, min_gt_area_px=min_area)
        res = acc.update(u_fg, gt_int, u_lbl, u_inst, row["craters_json"])
        s = acc.summary()
        tile_stats.append({
            "idx": idx,
            "tile_id": row["tile_id"],
            "terrain": row["terrain"],
            "n_gt": int(row["n_craters_centered"]),
            "obj_f1": s["obj_f1"],
            "tp": res["tile_tp"],
            "fp": res["tile_fp"],
            "fn": res["tile_fn"],
        })

    st_df = pd.DataFrame(tile_stats)
    # Pick 4 informative cases: (1) high-F1 mare, (2) high-F1 highland, (3) high-FP mare (unlabelled <1km craters), (4) high-FN degraded/nested highland
    picks = [
        ("Strong Mare", st_df[(st_df.terrain == "mare") & (st_df.n_gt >= 3)].sort_values("obj_f1", ascending=False).iloc[0]),
        ("Strong Highland", st_df[(st_df.terrain == "highland") & (st_df.n_gt >= 10)].sort_values("obj_f1", ascending=False).iloc[0]),
        ("High-FP Mare (<1km)", st_df[(st_df.terrain == "mare") & (st_df.fp >= 3)].sort_values("fp", ascending=False).iloc[0]),
        ("High-FN Degraded/Small", st_df[(st_df.n_gt >= 8) & (st_df.fn >= 5)].sort_values("fn", ascending=False).iloc[0]),
    ]

    fig, axes = plt.subplots(len(picks), 4, figsize=(15, 14))
    col_titles = ["Input (LROC WAC 100m)", "Robbins GT (Interior+Rim)", "Classical (Hough+Dipole)", f"ResNet18-UNet (seed {seed})"]
    for c_i, t in enumerate(col_titles):
        axes[0, c_i].set_title(t, fontsize=10, fontweight="bold")

    for r_i, (tag, info) in enumerate(picks):
        row = test_df.iloc[int(info["idx"])]
        d = np.load(row["path"])
        img, gt_int, gt_rim = d["image"], d["interior"], d["rim"]
        c_fg, _, _ = predict_classical(img, c_params)

        x_t = torch.from_numpy(normalize_image(img)[None, None, ...].astype(np.float32)).to(device)
        probs = torch.sigmoid(model(x_t)).cpu().numpy()[0]
        u_fg = probs[0] >= pixel_thr

        # Panel 0: raw input
        axes[r_i, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[r_i, 0].set_ylabel(f"{tag}\n{row['tile_id']}\nTP={info['tp']} FP={info['fp']} FN={info['fn']}", fontsize=8)

        # Panel 1: GT overlay
        rgb_gt = np.stack([img, img, img], axis=-1).astype(np.float32) / 255.0
        rgb_gt[gt_int > 0, 1] = np.clip(rgb_gt[gt_int > 0, 1] * 0.65 + 0.35, 0, 1)
        rgb_gt[gt_rim > 0] = [1.0, 0.25, 0.15]
        axes[r_i, 1].imshow(rgb_gt)

        # Panel 2: Classical TP/FP/FN overlay (green=TP, red=FP, blue=FN)
        axes[r_i, 2].imshow(_overlay_tp_fp_fn(img, c_fg > 0, gt_int > 0))

        # Panel 3: U-Net TP/FP/FN overlay
        axes[r_i, 3].imshow(_overlay_tp_fp_fn(img, u_fg > 0, gt_int > 0))

        for c_i in range(4):
            axes[r_i, c_i].set_xticks([])
            axes[r_i, c_i].set_yticks([])

    # Legend note
    fig.suptitle("Test Failure & Success Gallery (Green=TP, Red=FP, Blue=FN pixels)", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = out_dir / "failure_gallery.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _overlay_tp_fp_fn(img_u8: np.ndarray, pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    rgb = np.stack([img_u8, img_u8, img_u8], axis=-1).astype(np.float32) / 255.0
    tp = pred & gt
    fp = pred & ~gt
    fn = ~pred & gt
    rgb[tp] = rgb[tp] * 0.45 + np.array([0.0, 0.55, 0.0], dtype=np.float32)
    rgb[fp] = rgb[fp] * 0.45 + np.array([0.65, 0.0, 0.0], dtype=np.float32)
    rgb[fn] = rgb[fn] * 0.45 + np.array([0.0, 0.25, 0.65], dtype=np.float32)
    return np.clip(rgb, 0.0, 1.0)

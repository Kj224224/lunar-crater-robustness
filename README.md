# Lunar Impact Crater Segmentation & Shift-Robustness Study

A reproducible planetary remote-sensing benchmark comparing a classical non-learned baseline against a dual-head `ResNet18-UNet` on **LROC WAC 100 m/px** lunar optical imagery labelled from the **Robbins (2018/2019) Moon Crater Database v1**, with a controlled robustness study across **synthetic illumination shifts, resolution degradation, sensor noise, and compression artifacts**.

---

## 1. Problem Statement & Motivation

Automated crater detection algorithms (CDAs) in planetary science face two recurring domain shifts:
1. **Illumination & photometric variations** (solar incidence, albedo contrast between dark basaltic mare and bright highlands, non-linear sensor response).
2. **Spatial resolution & transmission degradation** (coarse-scale mapping, downsampling, sensor noise, lossy compression).

This project evaluates how a classical geometric/photometric detector compares with a lightweight U-Net across geographically disjoint lunar regions, how both degrade under controlled shifts without retraining, and whether physics-motivated augmentation mitigates those drops.

---

## 2. Data Sources & Licences

Full provenance, access dates (`2026-12-09`), projection math, and dataset class-balance statistics are documented in [DATA.md](DATA.md).

- **Imagery:** NASA LRO LROC WAC Global Morphology Mosaic (100 m/px, June 2013, `SimpleCylindrical MOON`, Public Domain — NASA/GSFC/ASU/USGS). Streamed regionally via HTTP Range requests across 12 disjoint `6° × 15°` blocks (`~596 MB` transferred).
- **Labels:** Robbins Moon Crater Database v1 (Public Domain — USGS Astrogeology / PDS, `1,296,796` craters $\ge 1.0\text{ km}$, Robbins 2019).
- **Geographic Disjointness:** Train (6 regions, `1,242` tiles), validation (3 regions, `357` non-overlapping tiles), and test (3 regions, `357` non-overlapping tiles) each mix mare, mixed, and highland terrains and are separated by $\ge 10^\circ$ longitude ($\sim 303\text{ km}$) or $\ge 13^\circ$ latitude ($\sim 394\text{ km}$).
- **Projection & Masks:** Robbins `[0°, 360°)` longitudes are wrapped to `[-180°, +180°)`; circular diameters $D \in [1.0, 50.0]\text{ km}$ are scaled by $1/\cos(\phi)$ horizontally in SimpleCylindrical projection and rasterized largest-to-smallest into a 2-channel target: `[crater_interior, 2px_rim]`.

---

## 3. Methods

### 3.1 Classical Non-Learned Baseline (`src/crater_seg/classical.py`)
1. **CLAHE + Local Z-Normalization** (`bg_sigma=18 px`) to remove regional mare/highland albedo differences.
2. **Two-Scale Circular Hough Transform** (`r=5–14 px` with `sigma=0.8` blur; `r=14–60 px` with `sigma=2.0` blur).
3. **Illumination-Dipole Contrast Verification** (requiring opposing dark/bright inner-wall asymmetry across E–W or N–S axes) + **Non-Maximum Suppression (NMS)** (`dist_frac=0.65`).
4. Hyperparameters (`param2=(18, 22)`, `dipole_thr=0.55`) were selected strictly on the validation set (`scripts/tune_classical.py`).

### 3.2 Deep Segmentation Model (`src/crater_seg/model.py`)
- **Architecture:** `ResNet18-UNet` (ImageNet-pretrained encoder, 4 skip-connected decoder stages) predicting 2 channels (`[interior, rim]`).
- **Loss:** `0.5 * BCE + 0.5 * SoftDice` on `interior`, plus `0.5 * (0.5 * BCE(pos_weight=5) + 0.5 * SoftDice)` on `rim`.
- **Training:** `fp32` (`batch_size=8`, `AdamW lr=3e-4`, cosine schedule, `20` epochs; ~1.3 GB peak VRAM on an NVIDIA GTX 1650 4 GB). Best checkpoints saved by validation pixel Dice across 3 fixed seeds (`42, 1337, 2026`).
- **Instance Extraction (`src/crater_seg/metrics.py`):** Predicted `(prob_interior >= 0.5)` cores (`prob_rim < 0.35`) feed marker-controlled watershed, matched 1-to-1 to ground-truth crater ellipses via Hungarian assignment at $\text{IoU} \ge 0.3$ (and stricter $\text{IoU} \ge 0.5$). Partial border craters (`center_in_tile=False`) are excluded from FP/FN penalties.

---

## 4. Results (Test Split, Mean ± Std Across 3 Seeds)

See [RESULTS.md](RESULTS.md) for full tables and exact reproduction commands.

| Model | Pixel IoU | Pixel Dice | Obj Precision | Obj Recall | Obj F1 ($\text{IoU}\ge 0.3$) | Obj F1 ($\text{IoU}\ge 0.5$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Classical (2-Scale Hough + Dipole) | 0.3059 | 0.4685 | 0.1219 | 0.3760 | 0.1842 | 0.0928 |
| **ResNet18-UNet (Standard, 3 seeds)** | **0.4993 ± 0.0141** | **0.6659 ± 0.0125** | **0.5122 ± 0.0145** | **0.5551 ± 0.0202** | **0.5326 ± 0.0111** | **0.4021 ± 0.0056** |
| ResNet18-UNet (Illum+Scale Aug, 3 seeds) | 0.4914 ± 0.0171 | 0.6589 ± 0.0155 | 0.4936 ± 0.0579 | 0.5302 ± 0.0559 | 0.5112 ± 0.0565 | 0.3792 ± 0.0573 |

### Diameter-Binned Object F1 ($\text{IoU} \ge 0.3$)

| Diameter Bin (Test Count) | Classical F1 | ResNet18-UNet (Standard) | ResNet18-UNet (Aug Mitigation) |
| :--- | :---: | :---: | :---: |
| `1–2 km` (3,473 craters) | 0.2160 | **0.5775 ± 0.0121** | 0.5585 ± 0.0662 |
| `2–5 km` (1,336 craters) | 0.1427 | **0.6275 ± 0.0176** | 0.6058 ± 0.0354 |
| `5–15 km` (272 craters) | 0.3019 | **0.5866 ± 0.0243** | 0.5387 ± 0.0616 |
| `15+ km` (36 craters) | 0.0000 | 0.0403 ± 0.0020 | 0.0376 ± 0.0003 |

*(On `15+ km`, U-Net recall is `0.6389 ± 0.0556`, but large merged multi-crater false-positive blobs inflate bin FP counts and lower `15+ km` precision to `0.0208`.)*

![Training Curves](outputs/figures/training_curves.png)

---

## 5. Robustness Study & Mitigation

Without retraining, all models were evaluated on 21 controlled shifts (`outputs/robustness_all.csv`). Because the LROC WAC global mosaic normalizes solar incidence (~55°–80°), all illumination shifts (**gain**, **gamma**, **directional shading**) are explicitly **synthetic**.

| Shift Condition | Classical Dice / F1 | Standard U-Net Dice / F1 | Aug-Mitigation U-Net Dice / F1 |
| :--- | :---: | :---: | :---: |
| Clean (100 m/px) | 0.469 / 0.184 | **0.666 ± 0.013** / **0.533 ± 0.011** | 0.659 ± 0.015 / 0.511 ± 0.057 |
| Synthetic Gain 0.5× | 0.405 / 0.260 | 0.548 ± 0.156 / **0.546 ± 0.026** | **0.645 ± 0.007** / 0.513 ± 0.044 |
| Synthetic Gamma 0.5 | 0.460 / 0.188 | 0.406 ± 0.025 / 0.296 ± 0.031 | **0.615 ± 0.037** / **0.465 ± 0.029** |
| Synthetic Gamma 2.0 | 0.433 / 0.209 | 0.257 ± 0.029 / 0.440 ± 0.044 | **0.647 ± 0.007** / **0.511 ± 0.048** |
| Synthetic Shading 0.9 | 0.457 / 0.191 | 0.639 ± 0.008 / **0.509 ± 0.002** | **0.650 ± 0.014** / 0.503 ± 0.051 |
| Resolution 4× (400 m/px) | 0.451 / 0.221 | 0.585 ± 0.061 / 0.412 ± 0.017 | **0.646 ± 0.015** / **0.456 ± 0.052** |
| Resolution 8× (800 m/px) | 0.356 / 0.148 | 0.431 ± 0.113 / 0.151 ± 0.079 | **0.535 ± 0.024** / **0.229 ± 0.042** |
| Gaussian Noise ($\sigma=15$) | 0.484 / 0.150 | 0.299 ± 0.070 / 0.262 ± 0.037 | **0.630 ± 0.002** / **0.440 ± 0.047** |
| JPEG Quality 30 | 0.463 / 0.178 | 0.647 ± 0.016 / 0.481 ± 0.028 | **0.654 ± 0.013** / **0.493 ± 0.050** |

**Key findings:**
1. **Classical invariance vs. fragility:** Local CLAHE + z-normalization makes the classical baseline nearly invariant to directional shading and gamma shifts, whereas additive sensor noise increases spurious Canny/Hough false positives (`obj_F1` `0.184 → 0.140`) and `8×` downsampling collapses recall (`0.376 → 0.092`).
2. **Standard U-Net failure modes:** Without augmentation, `ResNet18-UNet` degrades sharply under non-linear tone shifts (`gamma=2.0` drops Dice `0.666 → 0.257`; `gamma=0.5` drops `obj_F1` `0.533 → 0.296`), Gaussian noise (`σ=15` drops Dice `0.666 → 0.299`, `obj_F1` `0.533 → 0.262`), and `8×` downsampling (`obj_F1` `0.533 → 0.151`).
3. **Mitigation trade-off:** Training with random gain, gamma, directional shading, downsampling (`2×–4×`), and mild noise substantially recovers robustness across severe shifts (`gamma=2.0` Dice `0.257 → 0.647`; `noise_15` `obj_F1` `0.262 → 0.440`; `res_8x` `obj_F1` `0.151 → 0.229`), at a modest clean-data cost (`obj_F1` `0.533 → 0.511`) and higher seed-to-seed variance (`±0.057` vs `±0.011`).

![Robustness Object F1](outputs/figures/robustness_obj_f1.png)
![Robustness Pixel Dice](outputs/figures/robustness_pixel_dice.png)

---

## 6. Failure Analysis & Limitations

![Failure Gallery](outputs/figures/failure_gallery.png)

Observed failure patterns in `outputs/figures/failure_gallery.png`:
- **Unlabelled sub-1 km craters:** The LROC WAC 100 m/px mosaic resolves ~500–900 m craters that fall below Robbins' completeness floor (`1.0 km`); valid detections of these craters are counted as false positives (`test_mare_oc_0068`).
- **Non-crater topographic dipoles:** Bright/dark scarps, massifs, and tectonic rilles (`test_mare_oc_0068`) mimic crater shadow-highlight pairs, causing false positives for both classical Hough and U-Net.
- **Dense, degraded highland fields (`test_mixed_se_0002`):** Heavily eroded rims lack clear boundaries, leading to misses (`blue FN`), while tightly packed craters merge into multi-crater blobs (`red FP`), depressing `15+ km` bin precision.
- **Limitations:**
  1. Illumination shifts are **synthetic**; real low-sun extreme shadowing (e.g., polar permanently shadowed regions or Kaguya TC Morning/Evening pairs) includes terrain-dependent cast shadows that linear ramps and gamma curves only approximate.
  2. Regions are constrained to $|\text{lat}| \le 22^\circ$ (`SimpleCylindrical`); polar stereographic regions and high-resolution NAC (`~0.5 m/px`) sub-km craters are outside this study's scope.
  3. Resolution degradation uses area-averaged downsampling + bicubic upsampling of 100 m/px imagery rather than independent lower-resolution sensors.

---

## 7. Repository Structure & Reproduction

```text
configs/default.yaml         # Regions, splits, projection, training & eval config
src/crater_seg/              # Projection, masks, download, tiling, classical, U-Net, robustness, metrics, plots
scripts/                     # prepare_data.py, tune_classical.py, train_unet.py, run_robustness.py, make_figures.py
tests/                       # pytest suite (projection, masks, splits, metrics, shift operators)
notebooks/exploration.ipynb  # Exploration-only notebook
DATA.md                      # Verified sources, licences, access dates, dataset card
RESULTS.md                   # Exact quotable test metrics and commands
run_all.ps1                  # One-command full pipeline reproduction
```

Reproduce everything end-to-end:
```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\run_all.ps1
```

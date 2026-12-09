# Reproducible Results Summary (`RESULTS.md`)

All numbers below come directly from executed code on the geographically disjoint **test split** (`357` non-overlapping `256×256` LROC WAC 100 m/px tiles across `test_mare_oc`, `test_mixed_se`, `test_high_nw`; `5,117` centered Robbins craters $\ge 1.0\text{ km}$). Deep-learning numbers report **mean ± sample std** across 3 fixed seeds (`42`, `1337`, `2026`).

---

## 1. Clean Test Performance (In-Distribution, 100 m/px)

| Model | Pixel IoU | Pixel Dice | Pixel Prec | Pixel Rec | Obj Prec | Obj Rec | Obj F1 ($\text{IoU}\ge 0.3$) | Obj F1 ($\text{IoU}\ge 0.5$) | Reproduced By |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Classical (2-Scale Hough + Dipole)** | 0.3059 | 0.4685 | 0.3492 | 0.7117 | 0.1219 | 0.3760 | 0.1842 | 0.0928 | `.\.venv\Scripts\python.exe -u scripts/run_robustness.py --models classical` |
| **ResNet18-UNet (Standard, 3 seeds)** | **0.4993 ± 0.0141** | **0.6659 ± 0.0125** | **0.6147 ± 0.0412** | **0.7295 ± 0.0282** | **0.5122 ± 0.0145** | **0.5551 ± 0.0202** | **0.5326 ± 0.0111** | **0.4021 ± 0.0056** | `.\.venv\Scripts\python.exe -u scripts/train_unet.py --config configs/default.yaml` |
| **ResNet18-UNet (Illum+Scale Aug, 3 seeds)** | 0.4914 ± 0.0171 | 0.6589 ± 0.0155 | 0.6102 ± 0.0570 | 0.7228 ± 0.0490 | 0.4936 ± 0.0579 | 0.5302 ± 0.0559 | 0.5112 ± 0.0565 | 0.3792 ± 0.0573 | `.\.venv\Scripts\python.exe -u scripts/train_unet.py --config configs/default.yaml --augment-robust` |

---

## 2. Object-Level Test Breakdown by Crater Diameter ($\text{IoU} \ge 0.3$)

| Diameter Bin (Test GT Count) | Classical F1 (P / R) | ResNet18-UNet Standard F1 (P / R) | ResNet18-UNet Aug F1 (P / R) |
| :--- | :---: | :---: | :---: |
| **1–2 km** (`3,473` craters, 10–20 px) | 0.2160 (`0.1631 / 0.3196`) | **0.5775 ± 0.0121** (`0.6298 / 0.5335`) | 0.5585 ± 0.0662 (`0.6116 / 0.5141`) |
| **2–5 km** (`1,336` craters, 20–50 px) | 0.1427 (`0.0828 / 0.5135`) | **0.6275 ± 0.0176** (`0.6520 / 0.6050`) | 0.6058 ± 0.0354 (`0.6382 / 0.5773`) |
| **5–15 km** (`272` craters, 50–150 px) | 0.3019 (`0.2222 / 0.4706`) | **0.5866 ± 0.0243** (`0.5992 / 0.5748`) | 0.5387 ± 0.0616 (`0.5964 / 0.4926`) |
| **15+ km** (`36` craters, >150 px) | 0.0000 (`0.0000 / 0.0000`) | 0.0403 ± 0.0020 (`0.0208 / 0.6389`) | 0.0376 ± 0.0003 (`0.0194 / 0.6204`) |

*(Note: For `15+ km`, U-Net detects `63.9%` of true large craters (`R=0.6389`), but merged multi-crater false-positive regions whose area exceeds `15 km` equivalent diameter deflate bin precision (`0.0208`).)*

---

## 3. Robustness Under Controlled Shifts (Test Set, No Retraining)

Command: `.\.venv\Scripts\python.exe -u scripts/run_robustness.py --config configs/default.yaml` (full 147-row table in `outputs/robustness_all.csv`).

| Shift Condition | Classical Dice / Obj F1 | Standard U-Net Dice / Obj F1 | Aug-Mitigation U-Net Dice / Obj F1 |
| :--- | :---: | :---: | :---: |
| **Clean (100 m/px)** | 0.469 / 0.184 | **0.666 ± 0.013** / **0.533 ± 0.011** | 0.659 ± 0.015 / 0.511 ± 0.057 |
| **Synthetic Gain 0.5×** | 0.405 / 0.260 | 0.548 ± 0.156 / **0.546 ± 0.026** | **0.645 ± 0.007** / 0.513 ± 0.044 |
| **Synthetic Gain 1.6×** | 0.462 / 0.179 | 0.649 ± 0.004 / 0.483 ± 0.007 | **0.652 ± 0.014** / **0.487 ± 0.062** |
| **Synthetic Gamma 0.5** | 0.460 / 0.188 | 0.406 ± 0.025 / 0.296 ± 0.031 | **0.615 ± 0.037** / **0.465 ± 0.029** |
| **Synthetic Gamma 2.0** | 0.433 / 0.209 | 0.257 ± 0.029 / 0.440 ± 0.044 | **0.647 ± 0.007** / **0.511 ± 0.048** |
| **Synthetic Shading 0.9** | 0.457 / 0.191 | 0.639 ± 0.008 / **0.509 ± 0.002** | **0.650 ± 0.014** / 0.503 ± 0.051 |
| **Resolution 2× (200 m/px)** | 0.461 / 0.193 | **0.660 ± 0.007** / **0.528 ± 0.010** | **0.660 ± 0.015** / 0.512 ± 0.050 |
| **Resolution 4× (400 m/px)** | 0.451 / 0.221 | 0.585 ± 0.061 / 0.412 ± 0.017 | **0.646 ± 0.015** / **0.456 ± 0.052** |
| **Resolution 8× (800 m/px)** | 0.356 / 0.148 | 0.431 ± 0.113 / 0.151 ± 0.079 | **0.535 ± 0.024** / **0.229 ± 0.042** |
| **Gaussian Noise ($\sigma=15$)** | 0.484 / 0.150 | 0.299 ± 0.070 / 0.262 ± 0.037 | **0.630 ± 0.002** / **0.440 ± 0.047** |
| **JPEG Quality 30** | 0.463 / 0.178 | 0.647 ± 0.016 / 0.481 ± 0.028 | **0.654 ± 0.013** / **0.493 ± 0.050** |

---

## 4. Full End-to-End Reproduction

```powershell
.\run_all.ps1
```
*(Executes `pytest`, data streaming/tiling, classical validation tuning, 3-seed standard U-Net training, 3-seed augmented U-Net training, 21-condition test robustness evaluation, and figure generation from `configs/default.yaml`.)*

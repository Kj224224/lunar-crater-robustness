<#
Single-command reproducibility script for lunar crater segmentation & robustness study.
Usage: .\run_all.ps1
#>
$ErrorActionPreference = "Stop"
$PY = ".\.venv\Scripts\python.exe"

Write-Host "=== 1. Running Unit Tests ==="
& $PY -m pytest -v
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== 2. Preparing Data (Stream LROC WAC crops, rasterize Robbins masks, tile) ==="
& $PY -u scripts/prepare_data.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== 3. Tuning Classical Baseline on Validation ==="
& $PY -u scripts/tune_classical.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== 4. Training ResNet18-UNet Baseline (3 seeds) ==="
& $PY -u scripts/train_unet.py --config configs/default.yaml
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== 5. Training ResNet18-UNet Mitigation (Illumination + Scale Augmentation, 3 seeds) ==="
& $PY -u scripts/train_unet.py --config configs/default.yaml --augment-robust
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== 6. Running Test & Robustness Evaluation ==="
& $PY -u scripts/run_robustness.py --config configs/default.yaml
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== 7. Generating Plots & Failure Gallery ==="
& $PY -u scripts/make_figures.py --config configs/default.yaml
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== Pipeline Complete ==="

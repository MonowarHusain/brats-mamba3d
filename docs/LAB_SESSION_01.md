# Lab Session 01 — Windows Workstation Audit & Verification Protocol


## DA-09 field finding (19 December 2026)

Lab inspection at `bd0b16e3` found 1,251 canonical raw directories, including 262
with nested modality-named directories. The frozen manifest's 989 case IDs
exactly match all 989 non-nested raw directories. Of 1,183 NPZ files, 194
are outside the frozen manifest; 68 other raw cases have no NPZ. One excluded
NPZ failed CRC validation and lacked the label member. The prior discovery
logic incorrectly counted the 1,048 modality directories as patients.

The corrected default `--scope all` still flags unresolved nested identities
and invalid processed archives as failures. Do not rename, move, delete, or
infer a raw-to-patient identity mapping for those cases. Do not regenerate
splits or run the historical preprocessing script against the existing data.

For historical-cohort verification, use the isolated research worktree
`C:\USER2\research\brats-mamba3d-v1.1` and the original trusted Python interpreter:

```powershell
cd "C:\USER2\research\brats-mamba3d-v1.1"
$python = "C:\USER2\research\brats-mamba3d\gpu_env\Scripts\python.exe"
$ProcDir = "C:\USER2\datasets\BraTS2023_proc"
$RawDir = "D:\USER2\backups\BraTS2023_raw"
$FrozenHash = "17c16442d50be7c646100e8419484c0368d0ba9cd9dc7a7e78f615960b4fe8a6"
& $python -m unittest discover -s tests -p "test_dataset_audit.py" -v
& $python scripts\audit_dataset.py `
  --raw-dir "$RawDir" `
  --processed-dir "$ProcDir" `
  --splits "$ProcDir\splits.json" `
  --output-dir "reports\lab_session_01\audit_da09_historical_quick" `
  --scope manifest `
  --expected-splits-sha256 "$FrozenHash" `
  --patch-size 96 96 96 `
  --require-nibabel `
  --mode quick
```

Inspect the result before launching the analogous command with
`--mode full` and a new output directory
`reports\lab_session_01\audit_da09_historical_full`. Do not use
`--max-cases` for the final full audit. Scope requires the explicit manifest,
matching SHA-256 and declared counts; all selected cases must have complete
identity-verified raw files and processed files. Default expected counts are
989 / 692 / 98 / 199. The scope reports are **not** a full archive
certification: `raw_inventory_all.csv`, `processed_inventory_all_quick.csv`,
`cohort_reconciliation_all.csv` and `excluded_issues.csv` retain the broader
inventory and findings. The `processed_inventory_all_quick.csv` checks
headers/schema only; it does not certify every excluded voxel or CRC.

A scoped `READY_WITH_WARNINGS` is only structural/content audit readiness,
not authorization to train. Review every in-scope warning, duplicate
content checks, raw-to-processed numerical consistency, preprocessing
availability dependency, checkpoint provenance and numerical/model safety
gates separately. Keep patient-level inventories local unless approved for
sharing; commit source/tests/docs, not raw/processed data or environment files.

The original generic all-archive commands below are retained for provenance.
Use the DA-09 scoped commands above for the frozen historical cohort.

> [!IMPORTANT]
> **Gate Policy:** Do **NOT** launch full model training during Lab Session 01 until:
> 1. Dataset & `splits.json` integrity audit passes (zero split overlap, valid NPZ/NIfTI integrity, `989` vs `1,251` cohort accounted for),
> 2. Epoch-33 baseline checkpoint & `train_log.csv` provenance are hashed and recorded, and
> 3. Numerical stability & VRAM smoke gates are satisfied (after Day 03–07 fixes are pulled).

All commands below are **Windows PowerShell** commands targeting the lab workstation (`NVIDIA RTX 3070 Ti`, 8 GB VRAM).

---

## 1. Safe Git Synchronization & Environment Verification

```powershell
# Navigate to repository root (adjust if cloned elsewhere)
cd C:\USER2\projects\brats-mamba3d

# Inspect local state before changing branches
git status --short --branch
git branch -a
git tag -l

# Fetch without overwriting local changes, then switch to research/v1.1
git fetch origin
git checkout research/v1.1
git pull --ff-only origin research/v1.1
```

Activate your Python environment and verify key dependencies:

```powershell
# Activate virtual environment (adjust path if using conda or .venv)
.\.venv\Scripts\Activate.ps1

python --version
python -c "import numpy, nibabel, scipy, torch; print('numpy:', numpy.__version__, '| nibabel:', nibabel.__version__, '| scipy:', scipy.__version__, '| torch:', torch.__version__, '| cuda_avail:', torch.cuda.is_available())"
```

Run the synthetic unit tests locally on the lab Python environment first (verifies `nibabel` backend too):

```powershell
python -m unittest discover -s tests -p "test_dataset_audit.py" -v
```

---

## 2. Capture Python, PyTorch, CUDA & GPU Environment

Save environment metadata to a scratch report folder outside tracked raw data (`reports\lab_session_01\`):

```powershell
New-Item -ItemType Directory -Force -Path "reports\lab_session_01" | Out-Null

# Capture GPU hardware and driver details
nvidia-smi | Tee-Object -FilePath "reports\lab_session_01\nvidia_smi.txt"

# Capture Python, PyTorch, CUDA, and installed package versions
python -c "import sys, platform, torch; print('python:', sys.version); print('platform:', platform.platform()); print('torch:', torch.__version__); print('cuda_version:', torch.version.cuda); print('cudnn:', torch.backends.cudnn.version()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')" | Tee-Object -FilePath "reports\lab_session_01\env_summary.txt"

pip freeze | Out-File -Encoding utf8 "reports\lab_session_01\pip_freeze_win_lab.txt"
```

---

## 3. Verify Expected Dataset & Checkpoint Paths

```powershell
$ProcDir = "C:\USER2\datasets\BraTS2023_proc"
$RawDir  = "D:\USER2\backups\BraTS2023_raw"
$BackupCkptDir = "D:\USER2\backups\mcmamba3d_base\final_ep33"
$WorkCkptDir   = "checkpoints\mcmamba3d_base"

foreach ($p in @($ProcDir, $RawDir, $BackupCkptDir, $WorkCkptDir)) {
    if (Test-Path $p) {
        Write-Host "[OK] Found: $p" -ForegroundColor Green
    } else {
        Write-Host "[MISSING] Not found: $p" -ForegroundColor Red
    }
}

# Quick directory counts to inspect 989 vs 1,251 raw folder discrepancy
Write-Host "Processed .npz count:" (Get-ChildItem -Path $ProcDir -Filter "*.npz" -ErrorAction SilentlyContinue).Count
Write-Host "Raw top-level dirs:"   (Get-ChildItem -Path $RawDir -Directory -ErrorAction SilentlyContinue).Count
```

---

## 4. Split-Manifest Verification (`mode=manifest`)

```powershell
# Hash splits.json first
Get-FileHash -Algorithm SHA256 "$ProcDir\splits.json" | Tee-Object -FilePath "reports\lab_session_01\splits_sha256.txt"

# Run manifest-only audit
python scripts\audit_dataset.py `
  --processed-dir "$ProcDir" `
  --splits "$ProcDir\splits.json" `
  --output-dir "reports\lab_session_01\audit_manifest" `
  --mode manifest
```

---

## 5. Quick Dataset Audit (`mode=quick` — Inventory & NIfTI/NPZ Headers)

```powershell
python scripts\audit_dataset.py `
  --raw-dir "$RawDir" `
  --processed-dir "$ProcDir" `
  --splits "$ProcDir\splits.json" `
  --output-dir "reports\lab_session_01\audit_quick" `
  --patch-size 96 96 96 `
  --require-nibabel `
  --mode quick
```

Inspect `reports\lab_session_01\audit_quick\audit_report.md` and `cohort_reconciliation.csv` before proceeding to full content scanning. Note that `--require-nibabel` enforces production `nibabel` geometry verification (never the synthetic fallback reader).

---

## 6. Full Dataset Integrity Audit (`mode=full` — Voxel & Label Content)

```powershell
python scripts\audit_dataset.py `
  --raw-dir "$RawDir" `
  --processed-dir "$ProcDir" `
  --splits "$ProcDir\splits.json" `
  --output-dir "reports\lab_session_01\audit_full" `
  --patch-size 96 96 96 `
  --require-nibabel `
  --mode full
```

Verify both `overall_status` and `training_readiness` (`READY`, `READY_WITH_WARNINGS`, or `NOT_READY`) in `reports\lab_session_01\audit_full\audit_report.md`. If `training_readiness` reports `READY_WITH_WARNINGS` (`requires_manual_review: true`), **manual review of all `WARNING` findings is still required before launching training**. Note that **raw-to-processed numerical consistency verification** (comparing raw NIfTI intensities/labels directly against preprocessed `.npz` crops) remains a separate pending verification task outside this structural/content audit.

*(Optional duplicate check — slower I/O; run only if quick/full indicates suspicious cohort overlaps or time permits):*

```powershell
python scripts\audit_dataset.py `
  --processed-dir "$ProcDir" `
  --splits "$ProcDir\splits.json" `
  --output-dir "reports\lab_session_01\audit_duplicates" `
  --mode full `
  --hash-duplicates `
  --array-fingerprints
```

---

## 7. Baseline Checkpoint & Training-Log Inventory + SHA-256 Hashes

> [!NOTE]
> Inspect checkpoints in read-only mode (`weights_only=False` only on your own trusted local `.pt` files) to record exact `epoch`, `best_score`, and keys without modifying any `.pt` file.

```powershell
# File sizes and SHA-256 hashes for backup and working checkpoints + train_log.csv
$FilesToHash = @(
    "$BackupCkptDir\best_model.pt",
    "$BackupCkptDir\last_model.pt",
    "$BackupCkptDir\train_log.csv",
    "$WorkCkptDir\best_model.pt",
    "$WorkCkptDir\last_model.pt",
    "$WorkCkptDir\train_log.csv"
)

$FilesToHash | Where-Object { Test-Path $_ } | ForEach-Object {
    $item = Get-Item $_
    $hash = (Get-FileHash -Algorithm SHA256 $_).Hash
    [PSCustomObject]@{
        Path = $_.ToString()
        SizeBytes = $item.Length
        LastWriteTime = $item.LastWriteTime
        SHA256 = $hash
    }
} | Format-Table -AutoSize | Out-String -Width 240 | Tee-Object -FilePath "reports\lab_session_01\checkpoint_hashes.txt"

# Inspect checkpoint metadata keys and train_log.csv contents
python -c "
import os, torch
for p in [r'$BackupCkptDir\best_model.pt', r'$WorkCkptDir\best_model.pt', r'$WorkCkptDir\last_model.pt']:
    if os.path.exists(p):
        ckpt = torch.load(p, map_location='cpu', weights_only=False)
        print(p, '-> keys:', list(ckpt.keys()), 'epoch:', ckpt.get('epoch'), 'best_score:', ckpt.get('best_score'))
" | Tee-Object -FilePath "reports\lab_session_01\checkpoint_metadata.txt"

if (Test-Path "$WorkCkptDir\train_log.csv") {
    Copy-Item "$WorkCkptDir\train_log.csv" "reports\lab_session_01\train_log_copy.csv"
    Get-Content "$WorkCkptDir\train_log.csv" | Tee-Object -FilePath "reports\lab_session_01\train_log_preview.txt"
}
```

---

## 8. Collecting Generated Audit Reports Safely

1. Verify **zero** `.nii`, `.nii.gz`, `.npz`, `.pt`, or patient-identifiable raw images exist inside `reports\lab_session_01\`.
2. Inspect `audit_report.md`, `audit_summary.json`, `split_integrity.json`, and `*_issues.csv`.
3. Copy back **only** the lightweight text/JSON/CSV summaries (`reports\lab_session_01\`) to update `docs\DATASET_PROTOCOL.md`, `docs\BASELINE_REPORT.md`, and `docs\BASELINE_MANIFEST.json`.
4. **Do not** run `train.py` or `eval_15_subsets.py --split test` during Lab Session 01 until dataset integrity is confirmed and v1.1 Day 03–07 fixes are in place.

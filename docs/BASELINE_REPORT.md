# MCMamba3D v1.0 — Baseline Report

> [!IMPORTANT]
> **Classification:** All numerical results in this report are **preliminary validation-split results** (`split="val"`). Local access is limited to tracked evaluation outputs and source code; raw MRI volumes, preprocessed `.npz` files, `splits.json`, `train_log.csv`, and Epoch-33 `.pt` checkpoints reside on the Windows lab workstation and are **NOT AVAILABLE** locally.

## 1. Identification & Provenance Summary

| Field | Value | Verification Status & Evidence Source |
|---|---|---|
| Model version | MCMamba3D v1.0 | **VERIFIED** ([models/mc_mamba3d.py](../models/mc_mamba3d.py), [models/s6_modulated.py](../models/s6_modulated.py)) |
| Latest repository commit | `f3733f14520ba9feabf9ab34b0215db9ac9e32bf` (`main`) | **VERIFIED** (`git rev-parse HEAD`; tagged `archive/pre-v1.1-snapshot`) |
| Last pre-eval training/model commit | `647e8349933c684d9783d9c7f442f87965cce277` (2026-11-16) | **VERIFIED** in Git history; whether this exact commit ran Epochs 16–33 without local edits is **UNVERIFIED** without `train_log.csv` and `best_model.pt` |
| Exact Epoch-33 training commit | `UNVERIFIED` (training spanned `fp16` Epochs 1–15 and `bfloat16` Epochs 16–33) | **UNVERIFIED** (`scripts/plot_thesis_figures.py#L94`; checkpoint missing locally) |
| Total parameters | `3,591,276` | **VERIFIED** via `.venv/bin/python` instantiation of `MCMamba3D(in_channels=4, base_ch=24, d_state=8)` |
| Conditioning (`mod_net`) parameters | `64,128` (`1.79%` of total) | **VERIFIED** via `.venv/bin/python` parameter audit across all 7 S6 blocks |
| Latest recorded epoch | `33` | **ATTESTED** in [results_15_subsets.tex](../results/mcmamba3d_base/results_15_subsets.tex#L4), [hd95_qualitative_log_ep33.tex](../reports/hd95_qualitative/hd95_qualitative_log_ep33.tex#L23); checkpoint **NOT AVAILABLE** locally |

---

## 2. Architecture Summary

`MCMamba3D` is a 4-stage 3D U-Net (`base_ch=24`, channels `[24, 48, 96, 192]`) combining `ResConvBlock3D` residual CNN blocks with `ModalityConditionedS6Block3D` tri-axial bidirectional selective state-space blocks (`d_state=8`, `expand=1`) at encoder stages 1–3, bottleneck, and decoder stages 3–1, plus an auxiliary global enhancing-tumor presence head (`et_head`). See [ARCHITECTURE.md](ARCHITECTURE.md) for equations derived directly from code.

### Verified Parameter Distribution

| Component | Module(s) | Parameters | Share of Total | Verification |
|---|---|---:|---:|---|
| Shared CNN Encoder + Stem | `stem`, `down2`, `down3`, `down4` | `2,003,424` | `55.79%` | **VERIFIED** |
| Shared CNN Decoder + Out Head | `up3..up1`, `dec3..dec1`, `final_up`, `out_head` | `1,237,515` | `34.46%` | **VERIFIED** |
| S6 Core (non-conditioning) | 7 × `ModalityConditionedS6Block3D` excl. `mod_net` | `273,792` | `7.62%` | **VERIFIED** |
| Modality Conditioning (`mod_net`) | 7 × `mod_net` | `64,128` | `1.79%` | **VERIFIED** |
| Auxiliary ET Presence Head | `et_head` | `12,417` | `0.35%` | **VERIFIED** |
| **Total** | `MCMamba3D(4, 24, 8)` | **`3,591,276`** | **`100.00%`** | **VERIFIED** |

---

## 3. Preliminary Segmentation Results (Epoch 33, Validation Split)

> [!WARNING]
> All results below were computed by [scripts/eval_15_subsets.py](../scripts/eval_15_subsets.py#L210) and [scripts/eval_hd95_and_qualitative.py](../scripts/eval_hd95_and_qualitative.py#L230) with `split="val"` (`N = 98` attested in [hd95_qualitative_log_ep33.tex](../reports/hd95_qualitative/hd95_qualitative_log_ep33.tex#L26)). **No held-out test-set results exist.**

### 3.1 Summary Metrics vs. Preliminary Audit Table

| Metric | Preliminary Audit | Repo CSV / Derived Value | Verification & Source |
|---|---:|---:|---|
| All-subset mean Dice (15 subsets) | `72.88%` | `72.88%` (WT `82.20%`, TC `73.08%`, ET `63.37%`) | **VERIFIED** in [results_15_subsets.csv](../results/mcmamba3d_base/results_15_subsets.csv#L17) (provenance from checkpoint `UNVERIFIED`) |
| Full-modality Dice (`T1+T1ce+T2+FLAIR`) | `85.94%` | `85.94%` (WT `90.34%`, TC `85.88%`, ET `81.60%`) | **VERIFIED** in [results_15_subsets.csv](../results/mcmamba3d_base/results_15_subsets.csv#L16) (`train.py` overlap=0.25 gave `85.52%` in `plot_thesis_figures.py#L72`) |
| Single-modality mean Dice (4 subsets) | `59.92%` | `59.92%` (exact `59.9225%`) | **VERIFIED** arithmetic mean of rows 2–5 in [results_15_subsets.csv](../results/mcmamba3d_base/results_15_subsets.csv#L2-L5) |
| Dual-modality mean Dice (6 subsets) | `73.87%` | `73.87%` (exact `73.8700%`) | **VERIFIED** from [results_15_subsets.csv](../results/mcmamba3d_base/results_15_subsets.csv#L6-L11); **DISCREPANCY**: [plot_thesis_figures.py](../scripts/plot_thesis_figures.py#L30-L33) hardcodes `WT=80.21, TC=74.26, Mean=72.76` instead of `83.54, 74.27, 73.87` |
| Triple-modality mean Dice (4 subsets) | `81.10%` | `81.10%` (exact `81.0975%`) | **VERIFIED** arithmetic mean of rows 12–15 in [results_15_subsets.csv](../results/mcmamba3d_base/results_15_subsets.csv#L12-L15) |
| Worst-subset mean Dice (`T1` only) | `45.82%` | `45.82%` (WT `61.17%`, TC `46.03%`, ET `30.27%`) | **VERIFIED** in [results_15_subsets.csv](../results/mcmamba3d_base/results_15_subsets.csv#L4) |

### 3.2 Complete 15-Subset Validation Dice Table

Source: [results/mcmamba3d_base/results_15_subsets.csv](../results/mcmamba3d_base/results_15_subsets.csv) (bbox-cropped sliding window, `overlap=0.0`, `split="val"`).

| # Modalities | T1 | T1ce | T2 | FLAIR | Subset | WT Dice (%) | TC Dice (%) | ET Dice (%) | Mean Dice (%) |
|---:|:---:|:---:|:---:|:---:|---|---:|---:|---:|---:|
| 1 | 0 | 0 | 0 | 1 | `FLAIR` | 86.75 | 60.42 | 44.69 | 63.96 |
| 1 | 0 | 0 | 1 | 0 | `T2` | 78.57 | 57.49 | 42.06 | 59.37 |
| 1 | 1 | 0 | 0 | 0 | `T1` | 61.17 | 46.03 | 30.27 | 45.82 |
| 1 | 0 | 1 | 0 | 0 | `T1ce` | 62.39 | 76.41 | 72.83 | 70.54 |
| 2 | 0 | 0 | 1 | 1 | `T2+FLAIR` | 89.31 | 67.92 | 51.30 | 69.51 |
| 2 | 1 | 0 | 0 | 1 | `T1+FLAIR` | 89.09 | 66.80 | 48.31 | 68.07 |
| 2 | 0 | 1 | 0 | 1 | `T1ce+FLAIR` | 88.63 | 85.41 | 80.60 | 84.88 |
| 2 | 1 | 0 | 1 | 0 | `T1+T2` | 81.93 | 60.22 | 44.42 | 62.19 |
| 2 | 0 | 1 | 1 | 0 | `T1ce+T2` | 82.53 | 83.50 | 80.05 | 82.03 |
| 2 | 1 | 1 | 0 | 0 | `T1+T1ce` | 69.74 | 81.75 | 78.13 | 76.54 |
| 3 | 1 | 0 | 1 | 1 | `T1+T2+FLAIR` | 90.02 | 68.21 | 51.85 | 70.03 |
| 3 | 0 | 1 | 1 | 1 | `T1ce+T2+FLAIR` | 89.64 | 85.25 | 80.60 | 85.16 |
| 3 | 1 | 1 | 0 | 1 | `T1+T1ce+FLAIR` | 89.28 | 86.29 | 82.28 | 85.95 |
| 3 | 1 | 1 | 1 | 0 | `T1+T1ce+T2` | 83.61 | 84.59 | 81.55 | 83.25 |
| 4 | 1 | 1 | 1 | 1 | `T1+T1ce+T2+FLAIR` | 90.34 | 85.88 | 81.60 | 85.94 |
| **All** | — | — | — | — | **Average (15 Subsets)** | **82.20** | **73.08** | **63.37** | **72.88** |

### 3.3 Six-Subset Boundary Precision (HD95) Table

Source: [results/mcmamba3d_base/results_hd95.csv](../results/mcmamba3d_base/results_hd95.csv). Remaining 9 subsets were **not evaluated** for HD95.

| Subset | WT Dice (%) | TC Dice (%) | ET Dice (%) | Mean Dice (%) | WT HD95 (mm) | TC HD95 (mm) | ET HD95 (mm) | Mean HD95 (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `T1+T1ce+T2+FLAIR` | 90.34 | 85.88 | 81.59 | 85.94 | 9.23 | 6.95 | 9.77 | 8.65 |
| `T1+T1ce+FLAIR` | 89.28 | 86.29 | 82.27 | 85.95 | 12.50 | 7.72 | 10.11 | 10.11 |
| `T1ce+FLAIR` | 88.63 | 85.41 | 80.60 | 84.88 | 18.93 | 11.82 | 13.64 | 14.79 |
| `T1+T2+FLAIR` | 90.02 | 68.21 | 51.85 | 70.03 | 10.75 | 13.76 | 17.08 | 13.87 |
| `FLAIR` | 86.75 | 60.42 | 44.69 | 63.95 | 18.62 | 18.92 | 22.63 | 20.06 |
| `T1ce` | 62.39 | 76.41 | 72.83 | 70.54 | 39.62 | 36.80 | 33.43 | 36.61 |

### 3.4 Latent Feature Alignment Summary

Source: [results/mcmamba3d_base/latent_alignment.csv](../results/mcmamba3d_base/latent_alignment.csv) (up to `max_vols=25` central `96^3` crops on `val` per [eval_latent_alignment.py](../scripts/eval_latent_alignment.py#L25-L65)).

- Mean cosine similarity across hooked modules ranges from `0.6167` (`T1` only) and `0.7044` (`T2` only) to `0.9487` (`T1ce+FLAIR`) and `0.9815` (`T1ce+T2+FLAIR`).
- **Provenance Caveat:** Column 2 has an empty header (`""`) in `latent_alignment.csv` because `eval_latent_alignment.py` matched the root module `MCMamba3D` (`''`) via `"mamba" in class_name.lower()`, hooking `seg_logits` rather than `stem`, while `plot_thesis_figures.py#L196` labels it `"Stem / Enc 0"`.

---

## 4. Training History

- **Observed Source Evidence:** `train_log.csv` is **NOT AVAILABLE** locally. Hardcoded arrays in [scripts/plot_thesis_figures.py](../scripts/plot_thesis_figures.py#L70-L81) report:
  - Validation checkpoints (`overlap=0.25` full volume):
    - Epoch 5: Full `71.48%`, No-T1ce `51.76%`, Combo `61.62%`
    - Epoch 10: Full `79.51%`, No-T1ce `58.67%`, Combo `69.09%`
    - Epoch 15: Full `78.04%`, No-T1ce `61.21%`, Combo `69.62%` (`fp16 -> bfloat16 Resume` annotated at `15.5`)
    - Epoch 20: Full `81.90%`, No-T1ce `65.88%`, Combo `73.89%`
    - Epoch 25: Full `83.34%`, No-T1ce `66.66%`, Combo `75.00%`
    - Epoch 30: Full `85.32%`, No-T1ce `69.68%`, Combo `77.50%`
    - Epoch 33: Full `85.52%`, No-T1ce `70.01%`, Combo `77.77%`
  - Training loss (Epochs 16–33 only): decreases from `0.4369` (Epoch 16) to `0.3735` (Epoch 33), min `0.3704` (Epoch 32). Epochs 1–15 training losses are **NOT AVAILABLE** locally.
- **Verification Status:** `UNVERIFIED` against `train_log.csv` (file missing locally).

---

## 5. Dataset & Evaluation Configuration

| Parameter | Preliminary Value | Evidence / Status |
|---|---|---|
| Dataset | BraTS 2023 GLI | **VERIFIED** in [preprocess_brats23.py](../data/preprocess_brats23.py#L105) (`BraTS-GLI-` prefix) |
| Total / Train / Val / Test | `989` / `692` / `98` / `199` | Val `N=98` **ATTESTED** in [hd95_qualitative_log_ep33.tex](../reports/hd95_qualitative/hd95_qualitative_log_ep33.tex#L26); total `989`, train `692`, test `199` **UNVERIFIED** (`splits.json` missing locally) |
| Split proportions & seed | `70% / 10% / 20%`, seed `42` | **VERIFIED** in [preprocess_brats23.py](../data/preprocess_brats23.py#L159-L171) (`int(0.70*989)=692`, `int(0.10*989)=98`, remainder `199`) |
| Training patch size | `96 × 96 × 96` | **VERIFIED** in [train.py](../train.py#L145) |
| Modality order | `[T1, T1ce, T2, FLAIR]` | **VERIFIED** in [preprocess_brats23.py](../data/preprocess_brats23.py#L13,L68) and [dataset.py](../data/dataset.py#L16) |
| Label mapping | `{0: BG, 1: NCR, 2: SNFH, 3: ET}` (`4 -> 3`) | **VERIFIED** in [preprocess_brats23.py](../data/preprocess_brats23.py#L71) and [topology_loss.py](../losses/topology_loss.py#L8-L14) |
| Availability subsets | 15 non-empty subsets | **VERIFIED** in [dataset.py](../data/dataset.py#L10-L12) |
| Training config | `batch_size=1`, `accum_steps=4`, `lr=2e-4`, `AdamW(wd=1e-4)`, `epochs=45`, `bfloat16` | **VERIFIED** in [train.py](../train.py#L123-L170,L230) |

---

## 6. Checkpoint & Artifact Availability

| Artifact | Expected Path | Status on Local Machine |
|---|---|---|
| Epoch-33 best checkpoint | `D:\USER2\backups\mcmamba3d_base\final_ep33\best_model.pt` | **NOT AVAILABLE** (lab Windows path; referenced in `scripts/eval_*.py`) |
| Working checkpoints & log | `checkpoints/mcmamba3d_base/{best_model.pt,last_model.pt,train_log.csv}` | **NOT AVAILABLE** (`checkpoints/` gitignored, absent locally) |
| Processed dataset & splits | `C:\USER2\datasets\BraTS2023_proc/{splits.json,*.npz}` | **NOT AVAILABLE** (lab Windows path) |
| 15-subset evaluation outputs | `results/mcmamba3d_base/results_15_subsets.{csv,tex}` | **VERIFIED PRESENT** (tracked in Git) |
| HD95 & qualitative outputs | `results/mcmamba3d_base/{results_hd95.csv,results_hd95.tex,qualitative_slices.npz}` | **VERIFIED PRESENT** (tracked in Git) |
| Latent alignment matrix | `results/mcmamba3d_base/latent_alignment.csv` | **VERIFIED PRESENT** (tracked in Git) |
| Thesis figures | `results/mcmamba3d_base/figures/*.{png,pdf}` | **VERIFIED PRESENT** (note: `.gitignore` and these 4 `.pdf` files have pre-existing uncommitted local modifications relative to `archive/pre-v1.1-snapshot`; both committed and working-tree hashes are preserved in [BASELINE_MANIFEST.json](BASELINE_MANIFEST.json)) |

---

## 7. Known Limitations (v1.0)

1. Validation-only evaluation (`N=98`); no test-set evaluation (`N=199`) has been performed or is permitted prior to locked model selection.
2. No baseline comparator models (e.g., unconditioned SSM `E00` or FiLM `E02`) have been trained under matched protocols.
3. Single-modality `var_avail` collapses to `0.0` everywhere (`models/s6_modulated.py#L17-L18`).
4. Preprocessing bounding box & normalization mask use all-4-modality union (`data/preprocess_brats23.py#L30,L76`), and `eval_15_subsets.py#L132` computes bbox from all 4 modalities prior to masking.
5. Sliding-window evaluation differs between `train.py` (full volume, `overlap=0.25`) and `eval_15_subsets.py` / `eval_hd95_and_qualitative.py` (bbox-cropped, `overlap=0.0`).
6. Training switched from `fp16` to `bfloat16` mid-run (Epoch 15 -> 16) without saving scheduler or optimizer state in `best_model.pt`, and without global RNG seeding.
7. See [KNOWN_ISSUES.md](KNOWN_ISSUES.md) for the complete 17-item audit.

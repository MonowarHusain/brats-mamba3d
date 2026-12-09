# MCMamba3D: Modality-Conditioned 3D CNN–SSM for Missing-Modality Brain Tumor Segmentation

An academic research codebase investigating lightweight, missing-modality 3D brain tumor segmentation on BraTS 2023 GLI using a shared 3D ResConv U-Net combined with modality-conditioned bidirectional selective state-space (`ModalityConditionedS6Block3D`) blocks.

---

## Current Research Status

- **Baseline Snapshot (`v1.0`):** Preserved at tag `archive/pre-v1.1-snapshot` (`f3733f14520ba9feabf9ab34b0215db9ac9e32bf` on `main`).
- **Active Development Branch:** `research/v1.1` (Day 01 — Baseline Preservation, Reproducibility Audit, and Experimental Protocol Setup complete; no v1.1 model training initiated).
- **Target Hardware Budget:** Trained and evaluated on a single NVIDIA RTX 3070 Ti (8 GB VRAM, 24 hrs/week lab access); offline engineering and CPU unit testing on MacBook Air M5.

---

## Implemented (v1.0) vs. Proposed (v1.1)

| Aspect | Currently Implemented (`v1.0`) | Proposed / Planned (`v1.1`) |
|---|---|---|
| **Backbone** | 4-stage `ResConvBlock3D` U-Net (`[24, 48, 96, 192]`) + 7 `ModalityConditionedS6Block3D` blocks (`3,591,276` total params; `64,128` `mod_net` params) | Controlled conditioning ablations (`E00`–`E12`) and scanning ablations (`S01`–`S03`) on matched backbone |
| **Modality Masking** | Caller-side zero masking (`dataset.py`, `train.py`, `eval_*.py`) | Internal `x = x * v` enforcement inside `MCMamba3D.forward` + zero-leakage eval cropping |
| **Conditioning Context** | `compute_modality_context`: `[var_avail, v_spatial]` (5 channels; `var_avail = 0` for 1-mod subsets) | Isolated comparisons of `v`, `mean_avail`, and `var_avail` (`E05`–`E09`) vs. FiLM (`E01`–`E02`) and input-gating control (`E12`) |
| **Loss Supervision** | `AnatomyCoupledTopologyLoss`: Dice + BCE + inclusion (`0.25`) + gradient alignment (`0.15`) + ET aux (`0.10`) | Independent loss ablations (`L00`–`L04`) with decoupled `et_head` inference gating |
| **Evaluation & Splits** | Validation-only (`split="val"`) 15-subset Dice (`overlap=0.0`) and 6-subset HD95 | Unified 15-subset Dice + HD95 evaluator, deterministic seeding, and locked held-out test evaluation (`split="test"`) only after frozen selection |

---

## Preliminary Baseline Summary (`v1.0`, Epoch 33 — Validation Split Only)

> [!WARNING]
> All values below are **preliminary validation-split metrics** (`split="val"`, `N = 98`) computed on bbox-cropped volumes (`overlap=0.0`). Held-out test evaluation (`split="test"`) has **not** been performed, and the Epoch-33 checkpoint (`best_model.pt`) and `train_log.csv` reside on the lab workstation (`NOT AVAILABLE` locally for independent hash verification).

| Metric | Preliminary Value | Source |
|---|---:|---|
| Parameters (Total / `mod_net`) | `3,591,276` / `64,128` | Verified via `MCMamba3D(4, 24, 8)` instantiation |
| All-15 Subset Mean Dice | `72.88%` (WT `82.20%`, TC `73.08%`, ET `63.37%`) | [results_15_subsets.csv](results/mcmamba3d_base/results_15_subsets.csv) |
| Full-Modality (`T1+T1ce+T2+FLAIR`) | `85.94%` (HD95 `8.65 mm`) | [results_15_subsets.csv](results/mcmamba3d_base/results_15_subsets.csv), [results_hd95.csv](results/mcmamba3d_base/results_hd95.csv) |
| Single-Modality Mean (4 subsets) | `59.92%` | [results_15_subsets.csv](results/mcmamba3d_base/results_15_subsets.csv) |
| Dual-Modality Mean (6 subsets) | `73.87%` | [results_15_subsets.csv](results/mcmamba3d_base/results_15_subsets.csv) |
| Triple-Modality Mean (4 subsets) | `81.10%` | [results_15_subsets.csv](results/mcmamba3d_base/results_15_subsets.csv) |
| Worst-Subset (`T1` only) | `45.82%` | [results_15_subsets.csv](results/mcmamba3d_base/results_15_subsets.csv) |

---

## Documentation Navigation

- **Baseline & Architecture:** [BASELINE_REPORT.md](docs/BASELINE_REPORT.md) · [ARCHITECTURE.md](docs/ARCHITECTURE.md) · [BASELINE_MANIFEST.json](docs/BASELINE_MANIFEST.json)
- **Protocol & Experiments:** [RESEARCH_PROTOCOL.md](docs/RESEARCH_PROTOCOL.md) · [EXPERIMENT_REGISTRY.md](docs/EXPERIMENT_REGISTRY.md) · [DECISION_LOG.md](docs/DECISION_LOG.md)
- **Engineering & Data Audit:** [KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md) · [DATASET_PROTOCOL.md](docs/DATASET_PROTOCOL.md) · [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)
- **Planning & Context:** [ROADMAP.md](docs/ROADMAP.md) · [RESOURCE_BUDGET.md](docs/RESOURCE_BUDGET.md) · [LITERATURE_MATRIX.md](docs/LITERATURE_MATRIX.md)
- **Logs & Daily Reports:** [RESEARCH_LOG.md](docs/RESEARCH_LOG.md) · [DAY_01.md](docs/DAILY_REPORTS/DAY_01.md)

---

## Reproducibility Status & Key Research Limitations

1. **Missing Local Data/Checkpoints:** Preprocessed volumes (`BraTS2023_proc`), `splits.json`, `train_log.csv`, and `best_model.pt` reside on the Windows lab machine and remain `PENDING LAB ACCESS`.
2. **Cohort Size Discrepancy:** The preliminary `989`-case cohort (`692/98/199`) differs from `1,251`-case BraTS 2023 GLI literature counts and awaits physical folder audit on Day 02/Lab Session #1.
3. **Uncontrolled v1.0 Confounds:** `train.py` lacks global/worker RNG seeding, scheduler state checkpointing, and valid `--no_mod_cond` isolation; `--no_topo` leaves `et_head` untrained while evaluation still applies `et_head` thresholding; `plot_thesis_figures.py` contains a hardcoded 2-modality tier mismatch (`72.76%` vs `73.87%` in CSV). See [KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md).
4. **Precision of Complexity & Context Claims:** The Hillis–Steele prefix scan has $O(\log L)$ parallel depth and $O(L \log L)$ total work per directional scan (not $O(L)$ work); `var_avail` represents empirical inter-channel variance (collapsing to `0` for 1-modality inputs), not calibrated uncertainty.

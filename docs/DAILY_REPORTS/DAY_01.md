# MCMamba3D — Day 01 Execution Report

**Date:** 2026-12-10 (`Asia/Dhaka`)  
**Phase:** Day 01 — Baseline Preservation, Read-Only Audit, Research Documentation, and Protocol Preparation  
**Repository:** `/Users/monowarhusain/research/brats-mamba3d` (`MonowarHusain/brats-mamba3d`)

---

## 1. Executive Summary

Day 01 established the reproducible research foundation for **MCMamba3D v1.1** without altering any model mathematics, network architecture, training/evaluation scripts, dataset splits, or numerical results. The pre-v1.1 state was preserved via local snapshot tag `archive/pre-v1.1-snapshot` (`f3733f14520ba9feabf9ab34b0215db9ac9e32bf`), development moved to `research/v1.1`, a complete 13-document research foundation + `README.md` + `BASELINE_MANIFEST.json` was authored and committed in 10 focused local commits, and 17 technical/methodological issues were audited directly from source code.

---

## 2. Initial Repository State

- **Starting branch:** `main` tracking `origin/main` at `f3733f14520ba9feabf9ab34b0215db9ac9e32bf` (`22` commits in Git history; `0` existing tags).
- **Pre-existing uncommitted working-tree items (preserved untouched):**
  - Modified: `.gitignore` (trailing newline), `results/mcmamba3d_base/figures/fig_{latent_alignment,modality_tiers,qualitative_overlays,training_curves}.pdf`.
  - Untracked: `reports/hd95_qualitative_log_ep33.tex`, `results/mcmamba3d_base/hd95_qualitative_log_ep33.tex 17-41-46-964.tex`, `results/mcmamba3d_base/hd95_qualitative_log_ep33.tex 17-42-43-123.tex` (all 0-byte pre-existing files).
- **Provenance constraint:** Because `best_model.pt` and `train_log.csv` are absent locally and `f3733f1` modified `train.py` after Epoch-33 evaluations (`672a89c`, `30ce7c0`, `bd5acc3`), while Epoch 1–15 (`fp16`) and Epoch 16–33 (`bfloat16`) spanned multiple commits (`647e834` et al.), `archive/pre-v1.1-snapshot` was created instead of `v1.0-epoch33`.

---

## 3. Completed Work

1. **Phase A (Read-Only Audit):** Inspected all 11 Python files, 3 CSVs, 3 TeX files, `.gitignore`, Git history, `.venv` packages (`Python 3.9.6`, `PyTorch 2.8.0`), and exact parameter counts.
2. **Phase B (Baseline Preservation):** Created annotated tag `archive/pre-v1.1-snapshot` at `f3733f1` and created/checked out branch `research/v1.1` with zero changes to pre-existing dirty files.
3. **Phase C (Research Documentation):** Created `BASELINE_REPORT.md`, `RESEARCH_PROTOCOL.md`, `EXPERIMENT_REGISTRY.md` (`E00`–`E12`, `L00`–`L04`, `S01`–`S03`), `RESEARCH_LOG.md`, `ARCHITECTURE.md`, `KNOWN_ISSUES.md` (`KI-01`–`KI-17`), `DATASET_PROTOCOL.md`, `RESOURCE_BUDGET.md`, `LITERATURE_MATRIX.md` (17 methods), `REPRODUCIBILITY.md`, `ROADMAP.md`, `DECISION_LOG.md`, and `DAILY_REPORTS/DAY_01.md`.
4. **Phase D (Artifact Manifest):** Generated and validated `docs/BASELINE_MANIFEST.json` (`28` locally verified artifacts with byte sizes and SHA-256 checksums; `7` external lab artifacts marked `PENDING_VERIFICATION`).
5. **Phase E (README):** Authored `README.md` (file did not previously exist) with current status, preliminary validation summary, documentation links, and implemented-vs-proposed separation.
6. **Phase F (Safe Git Commits):** Created small, scoped local commits on `research/v1.1` without touching pre-existing user changes or pushing to `origin`.

---

## 4. Created and Modified Files

- **Created (`15` files, all committed on `research/v1.1`):**
  - [README.md](../../README.md)
  - [docs/BASELINE_REPORT.md](../BASELINE_REPORT.md)
  - [docs/RESEARCH_PROTOCOL.md](../RESEARCH_PROTOCOL.md)
  - [docs/EXPERIMENT_REGISTRY.md](../EXPERIMENT_REGISTRY.md)
  - [docs/RESEARCH_LOG.md](../RESEARCH_LOG.md)
  - [docs/ARCHITECTURE.md](../ARCHITECTURE.md)
  - [docs/KNOWN_ISSUES.md](../KNOWN_ISSUES.md)
  - [docs/DATASET_PROTOCOL.md](../DATASET_PROTOCOL.md)
  - [docs/RESOURCE_BUDGET.md](../RESOURCE_BUDGET.md)
  - [docs/LITERATURE_MATRIX.md](../LITERATURE_MATRIX.md)
  - [docs/REPRODUCIBILITY.md](../REPRODUCIBILITY.md)
  - [docs/ROADMAP.md](../ROADMAP.md)
  - [docs/DECISION_LOG.md](../DECISION_LOG.md)
  - [docs/BASELINE_MANIFEST.json](../BASELINE_MANIFEST.json)
  - [docs/DAILY_REPORTS/DAY_01.md](DAY_01.md)
- **Original source, scripts, results, and pre-existing dirty files:** **0 modified by Day 01 work.**

---

## 5. Verified vs. Unverified Baseline Metrics

### Verified Locally (Code / Tracked CSV / TeX Inspection)
- **Model parameters (`MCMamba3D(4, 24, 8)`):** `3,591,276` total; `64,128` `mod_net` (`1.79%`); `337,920` total S6; `3,240,939` CNN enc/dec; `12,417` `et_head` (**verified by `.venv/bin/python` instantiation**).
- **Tracked `val` Epoch-33 CSV numbers (`results/mcmamba3d_base/results_15_subsets.csv`):**
  - All-subset mean Dice: `72.88%` (WT `82.20%`, TC `73.08%`, ET `63.37%`)
  - Full-modality (`T1+T1ce+T2+FLAIR`): `85.94%` (HD95 `8.65 mm` in `results_hd95.csv`)
  - 1-modality mean: `59.92%` (`59.9225%`)
  - 2-modality mean: `73.87%` (`73.8700%`) *(Note: `plot_thesis_figures.py#L30-L33` hardcodes `72.76%` / WT `80.21%` — confirmed script discrepancy)*
  - 3-modality mean: `81.10%` (`81.0975%`)
  - Worst subset (`T1` only): `45.82%`
- **Validation cohort size `N = 98`:** Attested in `reports/hd95_qualitative/hd95_qualitative_log_ep33.tex#L26`.

### Unverified Locally (`PENDING LAB ACCESS`)
- Checkpoint provenance (`D:\USER2\backups\mcmamba3d_base\final_ep33\best_model.pt` weights, epoch `33`, combo score `77.77%`).
- Training curves & Epochs 1–33 loss history (`train_log.csv` missing locally; values in `plot_thesis_figures.py` unverified against CSV).
- Dataset cohort totals (`989` total, `692` train, `199` test, split seed `42` output `splits.json` missing locally).
- Held-out test-set performance (`split="test"` has never been evaluated).

---

## 6. Architecture & Dataset Findings

- **Architecture (`ARCHITECTURE.md`):**
  - Additive `d_mod` enters `dt = clamp(softplus(dt_proj(u) + d_mod), 1e-4, 1.0)` and thus affects **both** ZOH transition retention `a = exp(dt * A)` and input writing `b = dt * B * (u * g)`.
  - `b_gate = 1 + tanh(b_mod)` multiplies `u` channel-wise (`(M, L, C)`) before `B_base` (`(M, L, d_state)`), acting as a rank-1 channel-wise state-writing/input gate rather than `d_state`-varying direct $B$ modulation.
  - Hillis–Steele scan has $O(\log L)$ parallel depth and $\Theta(L \log L \cdot C \cdot d_{\text{state}})$ total arithmetic work per directional scan.
  - `var_avail` collapses identically to `0.0` for all 4 single-modality subsets.
- **Dataset (`DATASET_PROTOCOL.md`):**
  - `preprocess_brats23.py` uses 4-modality union `np.any(imgs > 0, axis=0)` for cropping and normalization support, omits affine/spacing checks, and lacks `splits.json` locally.
  - Unexplained `989` vs. `1,251` BraTS 2023 GLI case-count discrepancy awaits lab-machine inspection.

---

## 7. Critical Issues Identified (`KNOWN_ISSUES.md`)

`17` confirmed code/protocol issues (`4` Critical, `10` High, `3` Medium). **Critical (`4`)**:
1. **`KI-01`:** `--no_mod_cond` passes `ones_like(v)` into `compute_modality_context` + `mod_net`, invalidating unconditioned ablation.
2. **`KI-02`:** `MCMamba3D.forward` does not internally multiply `x * v`, delegating masking solely to callers.
3. **`KI-12`:** All evaluation scripts hardcode `split="val"` (`N=98`) with no `split="test"` provenance separation.
4. **`KI-15`:** Unconditional `et_head` gating (`max_et_prob < 0.35 and sum < 50`) runs even when `--no_topo` leaves `et_head` untrained.

---

## 8. Git Commit History, Branches, and Tags

- **Original HEAD:** `f3733f14520ba9feabf9ab34b0215db9ac9e32bf` (`main`, `origin/main`)
- **Snapshot Tag:** `archive/pre-v1.1-snapshot` -> `f3733f14520ba9feabf9ab34b0215db9ac9e32bf`
- **Current Branch:** `research/v1.1`
- **Day 01 Commits (10 local commits, no remote push):**
  1. `d443346` — `docs: establish baseline research report`
  2. `3e46174` — `docs: document architecture and recurrence implementation`
  3. `dc56cbd` — `docs: register controlled research experiments`
  4. `85bfb51` — `docs: record dataset and reproducibility protocols`
  5. `c026134` — `docs: catalog known research and engineering issues`
  6. `eeafa69` — `docs: establish weekly research resource budget`
  7. `33c4f56` — `docs: initialize research roadmap and decision log`
  8. `8ba8165` — `chore: record baseline artifact manifest`
  9. `d621c84` — `docs: update repository research navigation`
  10. *(Current commit)* — `docs: complete day 01 research audit`

---

## 9. Acceptance-Test Results

Verified via automated Python and Git checks (full re-verification executed after final commit):
- All 15 documentation & manifest files created and present.
- All Markdown relative links resolve to existing files (`0` broken links).
- `docs/BASELINE_MANIFEST.json` parses cleanly; all `28` locally available artifacts match recorded byte sizes and SHA-256 checksums (`0` mismatches).
- `git diff archive/pre-v1.1-snapshot -- models/ data/ losses/ scripts/ train.py` is empty (source architecture, training, and evaluation scripts untouched).
- No datasets, checkpoints, or secrets committed; no remote push performed.

---

## 10. Missing Artifacts & Next Lab-Session Actions

- **Missing Locally:** `D:\USER2\backups\mcmamba3d_base\final_ep33\best_model.pt`, `checkpoints/mcmamba3d_base/{best_model.pt,last_model.pt,train_log.csv}`, `C:\USER2\datasets\BraTS2023_proc/{splits.json,*.npz}`, `D:\USER2\backups\BraTS2023_raw`, and external literature PDFs/extractions (`1–16` in `LITERATURE_MATRIX.md`).
- **Required at Next Lab Session (Saturday / Monday 1 PM–1 AM):**
  1. Verify & SHA-256 hash `best_model.pt` and `train_log.csv`.
  2. Execute Day 02 dataset & `splits.json` audit script on `BraTS2023_proc` and `BraTS2023_raw` (resolve `989` vs. `1,251` cases, check affines/spacings, verify zero split overlap).
  3. Record exact RTX 3070 Ti PyTorch/CUDA environment (`pip freeze`) and baseline `bfloat16` VRAM/epoch timing.

---

## 11. Day 02 Implementation Priorities

1. Implement standalone `scripts/audit_dataset.py` (CPU-testable with mock NIfTI/NPZ/`splits.json` fixtures) covering duplicate IDs, cross-split/prefix overlap, deterministic seed-42 split reconstruction, NIfTI shape/affine/zoom checks, `.npz` NaN/label validation, and raw-vs-processed case accounting.
2. Add unit tests for `audit_dataset.py` on MacBook Air M5.
3. Prepare ready-to-run lab command block for Lab Session #1.

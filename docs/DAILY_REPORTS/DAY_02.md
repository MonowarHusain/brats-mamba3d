# MCMamba3D — Day 02 Execution Report

**Date:** 2026-12-10 (`Asia/Dhaka`)  
**Phase:** Day 02 — Read-Only Dataset Integrity Audit Tooling, Synthetic Validation & Lab Preparation  
**Branch:** `research/v1.1`

---

## 1. Executive Summary

Day 02 delivered the cross-platform, read-only BraTS 2023 dataset integrity auditor ([scripts/audit_dataset.py](../../scripts/audit_dataset.py)), an automated 23-case synthetic unit test suite ([tests/test_dataset_audit.py](../../tests/test_dataset_audit.py)), and the copy-paste Windows PowerShell execution protocol for Lab Session 01 ([docs/LAB_SESSION_01.md](../LAB_SESSION_01.md)). **No real BraTS 2023 files, patient splits, model weights, training scripts, or baseline results were modified**, and **actual physical dataset verification remains `PENDING LAB ACCESS`** on the Windows workstation.

---

## 2. Implemented Tooling & Coverage

### 2.1 Read-Only Dataset Auditor (`scripts/audit_dataset.py`)
- **Audit Modes:** `manifest`, `quick`, `full`. Unavailable `--raw-dir`, `--processed-dir`, or `--splits` paths are explicitly marked `SKIPPED` (never `PASS`).
- **Status Taxonomy:** `PASS`, `WARNING`, `FAIL`, `SKIPPED`, `NOT VERIFIED`.
- **Exit Codes:** `0` (completed without `FAIL`), `1` (fatal execution/CLI error), `2` (one or more `FAIL` integrity findings).
- **Implemented Modules:**
  - **B1 Split Manifest Verification (`audit_splits`):** JSON validation, required partitions `(train, val, test)`, counts & percentages, within-split duplicates, cross-split case & subject-prefix overlap, strict `BraTS-GLI-XXXXX-XXX` naming, missing/extra processed files, SHA-256 checksum, and deterministic seed-42 `70/10/20` split reconstruction matching `data/preprocess_brats23.py`.
  - **B2 Raw Dataset Inventory (`audit_raw_inventory`):** Exact `MOD_RULES`/`SEG_ALIASES` matching, per-modality availability (`t1, t1c, t2, flair, seg`), duplicate matches, unrecognized files, zero-byte files, multi-directory consistency, empty `BraTS-GLI-*` directories, and non-GLI directory/file counts.
  - **B3 & B4 Raw NIfTI Geometry & Content (`audit_raw_nifti_content_and_geometry`):** Volume dimensions, affine finiteness, intra-case shape/affine/orientation agreement, voxel spacing checks (`1.0 mm` configurable), NaN/Inf/constant/all-zero checks, raw `{0,1,2,3,4}` label checks, and non-failing empty-ET reporting. Supports `nibabel` (primary) and pure-Python NIfTI-1 fallback (`struct` + `gzip` + `numpy`) when `nibabel` is absent.
  - **B5 Processed NPZ Integrity (`audit_processed_npz`):** `allow_pickle=False` loading (plus zip `.npy` header inspection in `quick` mode), schema keys `("image", "label")`, `(4, D, H, W)` + `(D, H, W)` shape agreement, `NaN`/`Inf` checks, zero-channel detection, `{0,1,2,3}` label enforcement, and case-by-case streaming to keep RAM low.
  - **B6 Cohort Reconciliation (`reconcile_cohort`):** Cross-references raw, complete raw, processed, and manifest IDs and explicitly documents the unresolved `989` vs. `1,251` cohort discrepancy.
  - **B7 Missing-Modality Preprocessing Audit (`build_missing_modality_code_audit`):** Static reporting of confirmed preprocessing (`np.any(imgs > 0)` cropping/Z-score) and evaluation (`eval_15_subsets.py` unmasked bbox crop, `train.py` vs `eval_15_subsets.py` overlap mismatch, lack of internal `x * v` in `MCMamba3D.forward`).
  - **B8 Optional Duplicate Content Audit (`--hash-duplicates`, `--array-fingerprints`):** Streaming SHA-256 and decoded-array fingerprints (disabled by default) flagging suspicious cross-split matches for manual review.
- **Generated Outputs (`--output-dir`):** `audit_summary.json`, `audit_report.md`, `split_integrity.json`, `raw_inventory.csv`, `processed_inventory.csv`, `geometry_issues.csv`, `label_issues.csv`, `data_integrity_issues.csv`, `cohort_reconciliation.csv`, and `audit_log.txt`.

---

## 3. Synthetic Unit Test Results (`tests/test_dataset_audit.py`)

- **Test Runner:** `.venv/bin/python -W default -m unittest tests/test_dataset_audit.py -v`
- **Results:** **`23` passed, `0` failed, `0` skipped** (0 warnings).
- **Environment Disclosure (Blockers Documented Honestly):**
  - `pytest`, `nibabel`, and `scipy` are **not installed** in the MacBook Air M5 `.venv`.
  - Consequently, synthetic tests ran via Python's built-in `unittest` runner (`unittest` cases are also `pytest`-compatible on the lab workstation), and synthetic `.nii.gz` geometry/content tests exercised the `nifti1_stdlib_fallback` path. The `nibabel` code path inside `read_nifti()` will be exercised during Lab Session 01 on Windows (`python -m unittest tests\test_dataset_audit.py -v`).
- **Verification Boundary:** Synthetic test passes verify the **auditor implementation only**. They do **not** verify the actual BraTS 2023 dataset.

---

## 4. Files Created and Modified

- **Created:**
  - [scripts/audit_dataset.py](../../scripts/audit_dataset.py)
  - [tests/test_dataset_audit.py](../../tests/test_dataset_audit.py)
  - [docs/LAB_SESSION_01.md](../LAB_SESSION_01.md)
  - [docs/DAILY_REPORTS/DAY_02.md](DAY_02.md)
- **Modified:**
  - [docs/DATASET_PROTOCOL.md](../DATASET_PROTOCOL.md)
  - [docs/KNOWN_ISSUES.md](../KNOWN_ISSUES.md)
  - [docs/RESEARCH_LOG.md](../RESEARCH_LOG.md)
  - [docs/ROADMAP.md](../ROADMAP.md)
- **Unchanged (verified):** All `models/`, `losses/`, `data/`, `train.py`, existing `scripts/eval_*.py`, `results/`, `reports/`, and pre-existing user uncommitted files.

---

## 5. Git Commits Created on `research/v1.1`

1. `0f5b72b` — `feat: implement read-only dataset integrity auditor`
2. `815352d` — `test: validate dataset auditor using synthetic fixtures`
3. `44a402c` — `docs: prepare first research lab execution protocol`
4. *(Current commit)* — `docs: complete day 02 dataset audit tooling`

No remote push was performed.

---

## 6. Remaining Blockers & Next Steps

- **Blockers:**
  1. Real dataset (`D:\USER2\backups\BraTS2023_raw`, `C:\USER2\datasets\BraTS2023_proc\splits.json`, `*.npz`) and baseline Epoch-33 checkpoint/logs reside on the Windows lab PC (`PENDING LAB ACCESS`).
  2. `989` vs. `1,251` BraTS 2023 GLI cohort discrepancy remains `UNRESOLVED` pending Lab Session 01 folder accounting.
  3. `nibabel` reader path requires validation on the Windows lab environment (`Day 02` test suite run under lab Python).
- **Lab Session 01 Readiness:** Ready via [docs/LAB_SESSION_01.md](../LAB_SESSION_01.md).
- **Day 03 Readiness:** Ready to implement internal `x = x * v` modality masking, clean `cond_mode` registry (`none`, `film_v`, `film_v_var`, `joint_v_var`, `input_gate_ctrl`, etc.), and latent alignment hook fix on MacBook CPU.

# MCMamba3D — Research Log

---

## Day 01 — 2026-12-10 (Asia/Dhaka)

- **Objective:** Establish baseline preservation, complete read-only repository audit, build research documentation and experimental protocols, and generate a verifiable baseline artifact manifest prior to MCMamba3D v1.1 development.
- **Work performed:**
  1. Completed read-only audit of all repository directories (`models/`, `data/`, `losses/`, `scripts/`, `results/`, `reports/`, `train.py`, `.gitignore`), Git commit history (`22` commits on `main`), tags, remotes, and working-tree status.
  2. Verified exact model parameter counts (`3,591,276` total; `64,128` `mod_net`) and Python/PyTorch versions (`.venv` Python `3.9.6`, PyTorch `2.8.0`) on CPU without modifying source code or installing packages.
  3. Audited all Epoch-33 CSV/TeX outputs and discovered arithmetic/logging discrepancies (`plot_thesis_figures.py` dual-modality WT/Mean hardcode vs. `results_15_subsets.csv`; `eval_latent_alignment.py` root-module hook producing empty column header `""` mislabeled `"Stem / Enc 0"`).
  4. Preserved baseline snapshot tag `archive/pre-v1.1-snapshot` on `f3733f14520ba9feabf9ab34b0215db9ac9e32bf` and created development branch `research/v1.1` without touching pre-existing uncommitted user files.
  5. Authored comprehensive research documentation suite (`docs/*.md`, `docs/BASELINE_MANIFEST.json`, `README.md`, `docs/DAILY_REPORTS/DAY_01.md`).
- **Evidence examined:**
  - Source files: `models/mc_mamba3d.py`, `models/s6_modulated.py`, `losses/topology_loss.py`, `data/dataset.py`, `data/preprocess_brats23.py`, `train.py`, `scripts/check_vram.py`, `scripts/eval_15_subsets.py`, `scripts/eval_hd95_and_qualitative.py`, `scripts/eval_latent_alignment.py`, `scripts/plot_thesis_figures.py`.
  - Result & report artifacts: `results/mcmamba3d_base/*.csv`, `results/mcmamba3d_base/*.tex`, `results/mcmamba3d_base/qualitative_slices.npz`, `reports/hd95_qualitative/hd95_qualitative_log_ep33.tex`.
  - Git history (`git log --all`), working tree (`git status`), and `.venv/bin/python` inspection.
- **Files created:** `docs/BASELINE_REPORT.md`, `docs/RESEARCH_PROTOCOL.md`, `docs/EXPERIMENT_REGISTRY.md`, `docs/RESEARCH_LOG.md`, `docs/ARCHITECTURE.md`, `docs/KNOWN_ISSUES.md`, `docs/DATASET_PROTOCOL.md`, `docs/RESOURCE_BUDGET.md`, `docs/LITERATURE_MATRIX.md`, `docs/REPRODUCIBILITY.md`, `docs/ROADMAP.md`, `docs/DECISION_LOG.md`, `docs/BASELINE_MANIFEST.json`, `docs/DAILY_REPORTS/DAY_01.md`, `README.md`.
- **Decisions made:**
  - Used snapshot tag `archive/pre-v1.1-snapshot` instead of `v1.0-epoch33` because exact single-commit training provenance for Epoch 33 cannot be locally verified without `best_model.pt` and `train_log.csv` (and training spanned `fp16` -> `bfloat16` before `f3733f1` modified `train.py`).
  - Left pre-existing user working-tree changes (`.gitignore` trailing newline, 4 `.pdf` figures, 3 untracked `.tex` logs) completely untouched and excluded from Day 01 commits.
  - Logged all 12 core research decisions in `docs/DECISION_LOG.md`.
- **Problems discovered:**
  - Confirmed 17 technical/methodological issues in `docs/KNOWN_ISSUES.md`, including invalid `--no_mod_cond`, lack of internal `x * v` masking in `MCMamba3D.forward`, single-modality `var_avail = 0` collapse, complete-modality leakage in preprocessing/eval bbox cropping, inconsistent sliding-window overlap (`0.25` vs `0.0`), untrained `et_head` gating under `--no_topo`, missing scheduler/RNG/seed state, hardcoded `plot_thesis_figures.py` mismatch (`72.76%` vs `73.87%` for 2-modality mean), and `eval_latent_alignment.py` root-module hook bug.
- **Tests executed:**
  - Read-only Python verification of parameter counts (`3,591,276` total; `64,128` `mod_net`), CSV tier averages, `qualitative_slices.npz` keys, hooked module names, Markdown link check, JSON schema validation, and SHA-256 verification. No training or GPU runs executed.
- **Remaining uncertainties:**
  - Physical dataset integrity (`989` cases, `splits.json` disjointness, NIfTI affines/spacings), `train_log.csv` contents (Epochs 1–33), and `best_model.pt` verification remain `PENDING LAB ACCESS`.
  - Literature matrix entries require primary-source PDF verification (`12` extractions + `2` code inspections pending local import; `MCU-Net` and `HST-Mamba` pending full-text access).
- **Next actions (Day 02):**
  - Implement CPU-side dataset & split audit tooling (`splits.json` verification, affine/geometry checks, zero-leakage normalization audit) ready to execute on the lab workstation at the next Saturday/Monday GPU session.

---

## Day 02 — 2026-12-10 (Asia/Dhaka)

- **Objective:** Build a cross-platform, read-only automated dataset auditing framework (`scripts/audit_dataset.py`), validate it with synthetic unit tests (`tests/test_dataset_audit.py`), and prepare the Windows PowerShell runbook (`docs/LAB_SESSION_01.md`) for the next lab GPU session without altering any model, training, split, or dataset files.
- **Work performed:**
  1. Reviewed Day 01 documentation (`DAY_01.md`, `DATASET_PROTOCOL.md`, `KNOWN_ISSUES.md`, `BASELINE_REPORT.md`, `BASELINE_MANIFEST.json`) and verified clean Git working tree on `research/v1.1`.
  2. Implemented `scripts/audit_dataset.py` supporting `manifest`, `quick`, and `full` modes, `splits.json` verification (`B1`), raw NIfTI discovery (`B2`), medical imaging geometry (`B3`), raw MRI & label content (`B4`), `allow_pickle=False` processed NPZ validation (`B5`), cohort reconciliation & 989-vs-1,251 accounting (`B6`), static missing-modality preprocessing audit (`B7`), optional SHA-256 & decoded-array duplicate detection (`B8`), and all 10 required outputs under `--output-dir` with documented exit codes (`0`, `1`, `2`).
  3. Added pure-stdlib NIfTI-1 fallback reader (`struct` + `gzip` + `numpy`) alongside primary `nibabel` backend so raw NIfTI geometry and content checks run on MacBook `.venv` without installing `nibabel`.
  4. Created `tests/test_dataset_audit.py` using stdlib `unittest` covering 23 synthetic test scenarios (all 25 Phase D checks).
  5. Created `docs/LAB_SESSION_01.md` with copy-paste PowerShell commands for safe Git sync, environment capture, dataset path checks, `manifest`/`quick`/`full` audits, checkpoint/log hashing, and report collection.
  6. Updated `docs/DATASET_PROTOCOL.md`, `docs/KNOWN_ISSUES.md`, `docs/ROADMAP.md`, `docs/RESEARCH_LOG.md`, and created `docs/DAILY_REPORTS/DAY_02.md`.
- **Evidence examined:** `docs/DAILY_REPORTS/DAY_01.md`, `docs/DATASET_PROTOCOL.md`, `docs/KNOWN_ISSUES.md`, `docs/BASELINE_REPORT.md`, `docs/BASELINE_MANIFEST.json`, `data/preprocess_brats23.py`, `data/dataset.py`, `scripts/eval_*.py`, `.venv` installed modules.
- **Files created:** `scripts/audit_dataset.py`, `tests/test_dataset_audit.py`, `docs/LAB_SESSION_01.md`, `docs/DAILY_REPORTS/DAY_02.md`.
- **Files modified:** `docs/DATASET_PROTOCOL.md`, `docs/KNOWN_ISSUES.md`, `docs/RESEARCH_LOG.md`, `docs/ROADMAP.md`.
- **Decisions made:**
  - Used stdlib `unittest` for `tests/test_dataset_audit.py` (compatible with both `unittest` and `pytest`) because `pytest` is not installed in `.venv`.
  - Implemented `nibabel` primary reader + `nifti1_stdlib_fallback` so synthetic NIfTI tests run offline without installing `nibabel`, while noting `nibabel` backend execution remains pending Lab Session 01.
- **Problems discovered / remaining blockers:**
  - MacBook `.venv` lacks `nibabel`, `scipy`, and `pytest` (documented explicitly; no packages downloaded).
  - Real BraTS 2023 raw/processed files, `splits.json`, `train_log.csv`, and `best_model.pt` remain unavailable locally (`PENDING LAB ACCESS`).
- **Tests executed:** `.venv/bin/python -W default -m unittest tests/test_dataset_audit.py -v` (`23` passed, `0` failed, `0` skipped); CLI smoke check on missing directories (`10` output files generated, exit code `0`).
- **Next actions (Day 03 & Lab Session 01):**
  - Day 03: Implement internal `x * v` modality masking enforcement, `cond_mode` registry (`none`, `film_v`, `film_v_var`, `joint_v_var`, `input_gate_ctrl`, etc.), and latent hook bug fix.
  - Lab Session 01 (next Sat/Mon 1 PM–1 AM): Execute `docs/LAB_SESSION_01.md` on actual Windows dataset & checkpoints.

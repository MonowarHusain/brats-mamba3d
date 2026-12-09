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

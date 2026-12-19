# MCMamba3D — Reproducibility & Environment Guide

## 1. Local Environment Snapshot (MacBook Air M5)

Observed from `.venv/bin/python` (no packages were installed or upgraded on Day 01):
- **Python:** `3.9.6`
- **Core Installed Packages (`.venv`):**
  - `torch == 2.8.0`
  - `numpy == 2.0.2`
  - `matplotlib == 3.9.4`
  - `pillow == 11.3.0`
  - `sympy == 1.14.0`, `networkx == 3.2.1`
- **Missing from MacBook `.venv` (required on Lab Workstation / full pipeline):**
  - `nibabel` (used in `data/preprocess_brats23.py`)
  - `scipy` (used in `scripts/eval_hd95_and_qualitative.py`)
  - `tqdm` (used in `train.py`, `data/preprocess_brats23.py`, `scripts/eval_*.py`)
  - `pytest` (recommended for Day 02–07 offline unit tests; not installed today)
- **Dependency Lock Files:** **NOT AVAILABLE** (`requirements.txt` / `pyproject.toml` do not yet exist in the repository).

---

## 2. Dataset & Checkpoint Directory Expectations

Default hardcoded Windows paths in current scripts:

| Purpose | Hardcoded Default Path | Files Expected | Local Status |
|---|---|---|---|
| Raw BraTS 2023 NIfTI | `D:\USER2\backups\BraTS2023_raw` (`preprocess_brats23.py#L10`) | `BraTS-GLI-*/*-{t1n,t1c,t2w,t2f,seg}.nii*` | `NOT AVAILABLE` |
| Processed dataset | `C:\USER2\datasets\BraTS2023_proc` (`dataset.py#L23`, `train.py#L120`, `eval_*.py`) | `splits.json`, `<case_id>.npz` | `NOT AVAILABLE` |
| Training checkpoints | `checkpoints/<exp_name>/` (`train.py#L134`) | `last_model.pt`, `best_model.pt`, `train_log.csv` | `NOT AVAILABLE` |
| Backup Epoch-33 ckpt | `D:\USER2\backups\mcmamba3d_base\final_ep33\best_model.pt` (`eval_*.py`) | `best_model.pt` | `NOT AVAILABLE` |
| Tracked results | `results/mcmamba3d_base/` | `*.csv`, `*.tex`, `qualitative_slices.npz`, `figures/*` | **PRESENT** |

---

## 3. Currently Available Commands (Read-Only Reference — Do Not Execute Training Today)

- **VRAM & Speed Check (CUDA):**
  `python scripts/check_vram.py`
- **Training (`train.py`):**
  `python train.py --exp_name <name> --proc_dir <path> --epochs 45 --accum_steps 4 --lr 2e-4 --val_every 5`
  Flags: `--resume`, `--resume_best`, `--no_topo`, `--no_mod_cond` *(see [M01 and historical confounds](KNOWN_ISSUES.md) for corrected conditioning semantics and the remaining `--no_topo` issue)*.
- **15-Subset Validation Evaluation (`scripts/eval_15_subsets.py`):**
  `python scripts/eval_15_subsets.py --proc_dir <path> --ckpt <path> --out_dir <path> --overlap 0.0`
- **6-Subset HD95 + Qualitative Extraction (`scripts/eval_hd95_and_qualitative.py`):**
  `python scripts/eval_hd95_and_qualitative.py --proc_dir <path> --ckpt <path> --out_dir <path>`
- **Latent Feature Alignment (`scripts/eval_latent_alignment.py`):**
  Hardcoded paths inside `__main__` (`ckpt_path`, `proc_dir`, `out_dir`) — no CLI `argparse`.
- **Figure Generation (`scripts/plot_thesis_figures.py`):**
  `python scripts/plot_thesis_figures.py` *(uses hardcoded metric arrays for tier/convergence plots; see KI-17)*.

### M01.1 checkpoint provenance

Both `best_model.pt` and `last_model.pt` store `conditioning_protocol="m01-v1"`
and a boolean `no_mod_cond`. For `--resume_best` or `--resume`, use the same
`--no_mod_cond` setting as the original run. Missing metadata, a different
version, or a mode mismatch stops resume before weights or optimizer state
are restored. Start a fresh experiment for unversioned weights, including
early M01 checkpoints with only the mode flag.

All three standalone evaluators warn when the protocol field is absent.
They honor a saved boolean mode or use conditioned inference if it is absent.
Keep these results labeled as historical. This fallback cannot verify training
semantics or reproduce the historical all-ones ablation. Evaluators reject
unknown explicit versions and malformed versioned metadata.

---

## 4. Random Seed & Determinism Behavior

- **Dataset Split (`preprocess_brats23.py#L159-L161`):** Uses `random.Random(42).shuffle(sorted(success_ids))` — deterministic *given identical `success_ids`*.
- **Training Loop (`train.py` & `dataset.py`):**
  - **NO** global seed (`random.seed`, `np.random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all`).
  - **NO** `DataLoader` `generator` or `worker_init_fn` (`num_workers=4`, `persistent_workers=True`).
  - Therefore, patch coordinates, random axis flips, random modality dropout masks (`random.choice(ALL_SUBSETS)`), weight initialization, and `DataLoader` shuffling are **non-deterministic** across runs.

---

## 5. Configuration Limitations Summary

1. Missing `requirements.txt` / environment export from the Windows lab GPU workstation.
2. Hardcoded Windows absolute paths (`C:\USER2\...`, `D:\USER2\...`) in defaults and `eval_latent_alignment.py`.
3. No per-run saved `config.json` (seed, Git hash, CLI arguments, loss weights, AMP dtype).
4. Incomplete checkpoint state (`scheduler.state_dict()` and RNG states omitted; `best_model.pt` omits `optimizer`).
5. No `--split` selector on evaluation scripts (`split="val"` hardcoded).

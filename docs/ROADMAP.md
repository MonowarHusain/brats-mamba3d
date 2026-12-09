# MCMamba3D — 14-Day Development & Experimental Roadmap

> [!NOTE]
> Schedule respects the **21 hrs/week** offline MacBook CPU budget (3 hrs/day) and **24 hrs/week** Windows RTX 3070 Ti lab GPU budget (**Saturday 1 PM–Sunday 1 AM** and **Monday 1 PM–Tuesday 1 AM**, Asia/Dhaka). Progress is gated by **acceptance criteria**, not arbitrary percentages.

---

## Phase 1: Foundation & Engineering Hardening (Days 01–07)

| Day | Focus Area | Primary Deliverables | Acceptance Criteria | Compute Target |
|---|---|---|---|---|
| **Day 01** | **Baseline Preservation & Audit** | Snapshot tag `archive/pre-v1.1-snapshot`, branch `research/v1.1`, `docs/*` suite, `BASELINE_MANIFEST.json`, `README.md`, `DAY_01.md` | All baseline artifacts hashed; source code untouched; 0 secrets/datasets committed; Day 01 report verified | MacBook (CPU) — **COMPLETED** |
| **Day 02** | **Dataset Audit Tooling** | Standalone `scripts/audit_dataset.py` (`manifest`/`quick`/`full`), `tests/test_dataset_audit.py` synthetic suite, `docs/LAB_SESSION_01.md`, `DAY_02.md` | Audit script passes synthetic unit tests on CPU (`23` `unittest` cases); PowerShell lab runbook ready *(physical dataset audit remains `PENDING LAB ACCESS`)* | MacBook (CPU) — **COMPLETED (Tooling)** |
| **Day 03** | **Modality Masking & Conditioning Fixes** | Internal `x = x * v` enforcement in `MCMamba3D.forward`; clean `cond_mode` registry (`none`, `film_v`, `film_v_var`, `delta_only`, `gate_only`, `joint_v_var`, `joint_v_mean`, `joint_v_mean_var`, `input_gate_ctrl`, etc.); fix latent hook selection bug | All `cond_mode` variants instantiate cleanly; `cond_mode="none"` decouples `mod_net` completely; zero leakage verified | MacBook (CPU) |
| **Day 04** | **Mathematical & Gradient Tests** | CPU unit-test suite: adversarial missing-channel noise invariance, `mod_ctx` single-mod behavior, finite gradient flow across all conditioning modes, `O(L log L)` scan equivalence vs. sequential recurrence | 100% pass on CPU test suite; sequential vs. parallel scan max absolute error $< 10^{-5}$ in `float32` | MacBook (CPU) |
| **Day 05** | **Loss-Function Corrections** | Independent `--w_inc`, `--w_grad`, `--w_et_aux` CLI controls; decouple inference `et_head` gating when `w_et_aux == 0`; clarify/test `l_grad` edge cases | Unit tests confirm independent loss term toggling and invariance of `L00` evaluation to random `et_head` weights | MacBook (CPU) |
| **Day 06** | **Training Stability & Reproducibility** | Unified `config.json` logging (seed, commit hash, args), global + worker RNG seeding, full checkpointing (`model`, `optimizer`, `scheduler`, `rng`), deduplicated epoch CSV logging, `requirements.txt`, `bfloat16` `check_vram.py` | Pause-and-resume test matches uninterrupted LR + loss trajectory; deterministic 2-step dry run produces identical batch/loss | MacBook (CPU) |
| **Day 07** | **Unified Evaluation Pipeline** | Single unified evaluator supporting `--split {val,test}` (with test-lock warning), `--overlap`, zero-leakage bbox cropping (`img * v`), 15-subset Dice + **15-subset HD95** + empty-mismatch logging, CSV-driven plotting | Evaluator produces identical Dice/HD95 on synthetic volume regardless of dropped-channel corruption; 15-row CSV + HD95 verified | MacBook (CPU) |

---

## Phase 2: Lab GPU Verification & Pilot Experiments (Days 08–14, Aligned to Sat/Mon Lab Windows)

| Lab Block / Days | Scheduled Work | Acceptance Criteria |
|---|---|---|
| **Lab Session #1 (First Sat or Mon 1 PM–1 AM, 12h)** | 1. Run Day 02 dataset & `splits.json` audit on `C:\USER2\datasets\BraTS2023_proc` and `D:\USER2\backups\BraTS2023_raw`.<br>2. Verify/hash `best_model.pt` and `train_log.csv`.<br>3. Run `bfloat16` VRAM + epoch-time benchmark (`96^3`, `< 6.8 GB` budget).<br>4. Launch **Pilot #1 (`E00` Unconditioned SSM, `L00`)**. | Dataset audit report logged; Epoch-33 provenance documented; actual epoch duration measured; `E00` training completed/checkpointed cleanly |
| **Offline Days 08–10 (MacBook)** | Inspect `E00` `train_log.csv` & 15-subset validation CSV/HD95; prepare queued commands & sanity checks for `E02` and `E07`. | `E00` registered in `EXPERIMENT_REGISTRY.md`; pilot comparison scripts ready |
| **Lab Session #2 (Next Mon or Sat 1 PM–1 AM, 12h)** | 1. Run **Pilot #2 (`E02` Availability + Variance FiLM, `L00`)**.<br>2. Run **Pilot #3 (`E07` Joint SSM Modulation, `L00`)** (or split across Session #2/#3 based on measured epoch duration).<br>3. Evaluate all pilots on `split="val"` across all 15 subsets (Dice + HD95). | Matched-budget `E00`, `E02`, `E07` validation CSVs exported; peak VRAM & runtime recorded |
| **Offline Days 11–14 (MacBook)** | Paired Wilcoxon signed-rank analysis (`E07` vs `E00`, `E07` vs `E02`); prepare **Essential Control `E12`** and `E08`/`E09` or `L00`–`L04` queue based strictly on validation outcomes. | Statistical comparison logged in `EXPERIMENT_REGISTRY.md` & `RESEARCH_LOG.md`; go/no-go decision recorded in `DECISION_LOG.md` |

> [!IMPORTANT]
> **Locked Test-Set Rule:** `split="test"` (`N=199`) remains untouched throughout Days 01–14 until all architecture (`E*`), loss (`L*`), and scanning (`S*`) selections are completely finalized and frozen.

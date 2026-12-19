# MCMamba3D — Known Research and Engineering Issues

> [!NOTE]
> All issues below were independently inspected against the current codebase during the Day 01 read-only audit. No code repairs were applied today.

## M01 update — KI-01 and KI-02

The Day 01 findings below describe the historical implementation through
`2df2b61`. M01 enforces a binary, nonempty availability mask per sample.
Both modes clear unavailable channels with `masked_fill` before the stem
and full-resolution input skip. The conditioned model computes statistics
using only available channels.

With `--no_mod_cond`, training and sliding-window inference retain the actual
availability mask and bypass context computation and every S6 modulation
network. The delta offset is zero and the state-writing multiplier is
`1 + tanh(0) = 1`. Input-dependent delta, B and C projections, the SSM
recurrence, skip and output gate remain active. Modulation parameters
remain in the state dict but receive no gradients in this mode.

Use a fresh experiment name and train from scratch for a corrected ablation.
Both resume paths require matching versioned conditioning metadata.
Unversioned checkpoints trigger a warning during historical evaluation.
See the [M01.1 checkpoint rules](REPRODUCIBILITY.md#m011-checkpoint-provenance).
Historical all-ones runs still applied learned modulation and counted
missing channels in the statistics. Label those results separately and
exclude them from corrected unconditioned comparisons. Loading historical
weights cannot retroactively correct their training.

CPU regression command: `.venv/bin/python -B -m unittest discover -s tests -p test_model_masking.py -v`.

---

### KI-01 — Invalid / Incomplete `--no_mod_cond` Ablation
- **Severity:** `Critical`
- **Source File & Lines:** [train.py#L45,L52,L130,L167-L168,L228-L232,L266](../train.py#L228-L232); [models/s6_modulated.py#L8-L21,L43-L49,L158](../models/s6_modulated.py#L8-L21)
- **Evidence:** `--no_mod_cond` passes `cond_v = torch.ones_like(v)` (`[1,1,1,1]`) into `model(img, cond_v)` while `img` remains zero-masked by `v`. Inside `compute_modality_context`, `mean_avail` divides by `4.0` instead of `|V|`, `var_avail` computes variance including `(0 - mean_avail)^2` over missing channels, and `mod_net` still executes and injects `d_mod, b_mod`. Additionally, `eval_15_subsets.py` and `eval_hd95_and_qualitative.py` have no `--no_mod_cond` option.
- **Potential Scientific Impact:** Invalidates any unconditioned SSM ablation (`E00`) run with `--no_mod_cond`, leaking missing-channel zero counts via corrupted `var_avail` and retaining `64,128` active modulation parameters.
- **Proposed Correction:** Introduce an explicit `cond_mode` configuration (`"none"`, `"film_v"`, `"film_v_var"`, `"joint_v_var"`, etc.) where `"none"` bypasses `compute_modality_context` and `mod_net` and sets `d_mod = 0, b_mod = 0` identically across training and all evaluation scripts.
- **Required Acceptance Test:** Unit test asserting `cond_mode="none"` produces identical outputs regardless of `v` passed to context (for identical masked `x`), zero gradients in `mod_net`, and exact parameter exclusion.
- **Scheduled Phase:** Day 03
- **Verification Status:** `CONFIRMED`

---

### KI-02 — Missing Internal Enforcement of Unavailable Modality Masking
- **Severity:** `Critical`
- **Source File & Lines:** [models/mc_mamba3d.py#L81-L91,L119](../models/mc_mamba3d.py#L81-L91); [models/s6_modulated.py#L14](../models/s6_modulated.py#L14)
- **Evidence:** `MCMamba3D.forward(x, v)` never zeroes unavailable channels in `x` before `self.stem(x)` or `self.out_head(torch.cat([up0, x], dim=1))`. Masking is delegated solely to callers (`data/dataset.py#L79`, `train.py#L90`, `eval_15_subsets.py#L169`).
- **Potential Scientific Impact:** Any caller passing unmasked `x` with binary `v` (e.g., future inference scripts or unit tests) silently leaks unavailable MRI modalities through `stem` and `out_head` skip connections.
- **Proposed Correction:** Enforce `x = x * v[:, :, None, None, None]` at the entry of `MCMamba3D.forward` (and ensure `compute_modality_context` uses the masked `x`).
- **Required Acceptance Test:** Adversarial leak test: replace dropped channel `c` (`v[:, c] == 0`) with large random noise (`randn * 1e4`) and assert `max(|out_clean - out_corrupted|) == 0.0`.
- **Scheduled Phase:** Day 03 & Day 04
- **Verification Status:** `CONFIRMED`

---

### KI-03 — Single-Modality Variance Collapse
- **Severity:** `High`
- **Source File & Lines:** [models/s6_modulated.py#L15-L21](../models/s6_modulated.py#L15-L21)
- **Evidence:** When $\sum_m v_{b,m} = 1$, `avail_count = 1.0`, `mean_avail = x_k`, and `var_avail = ((x_k - x_k)^2) / 1.0 = 0.0` at every voxel across all 4 single-modality subsets (`T1`, `T1ce`, `T2`, `FLAIR`).
- **Potential Scientific Impact:** Collapses the continuous statistical conditioning channel to zero for 4 of the 15 subsets (the hardest regimes), reducing conditioning to a constant spatial mask `v_spatial`.
- **Proposed Correction:** Keep `E07` context benchmarked honestly for comparison, and evaluate `E08` (`[mean_avail, v_spatial]`), `E09` (`[mean_avail, var_avail, v_spatial]`), or spatial local dispersion in controlled v1.1 ablations.
- **Required Acceptance Test:** Unit test verifying `mod_ctx` statistical channels are finite and non-degenerate (for `E08`/`E09`) when `sum(v) == 1`, and documenting `var_avail == 0` explicitly for v1.0.
- **Scheduled Phase:** Day 03 & Day 04
- **Verification Status:** `CONFIRMED`

---

### KI-04 — Complete-Modality Information Leakage in Preprocessing and Evaluation Cropping
- **Severity:** `High`
- **Source File & Lines:** [data/preprocess_brats23.py#L30,L76-L85](../data/preprocess_brats23.py#L30); [scripts/eval_15_subsets.py#L132-L142,L169](../scripts/eval_15_subsets.py#L132-L142); [scripts/eval_hd95_and_qualitative.py#L102-L112,L136](../scripts/eval_hd95_and_qualitative.py#L102-L112)
- **Evidence:**
  1. `preprocess_brats23.py#L30` and `#L76` compute `brain_mask` and `nonzero_mask = np.any(imgs > 0, axis=0)` across all 4 modalities jointly for bounding-box cropping and per-modality Z-score normalization.
  2. `eval_15_subsets.py#L132` and `eval_hd95_and_qualitative.py#L102` compute the evaluation bounding box `(z0_b:z1_b, y0_b:y1_b, x0_b:x1_b)` from `img` **before** applying modality mask `v_chunk`, leaking the spatial extent of missing modalities into the sliding-window grid.
- **Potential Scientific Impact:** Violates strict single/subset modality inference isolation; evaluation bounding box and normalization statistics depend subtly on absent sequences.
- **Proposed Correction:** At evaluation time, compute bounding box strictly from `img * v` (or evaluate on a deterministic full-volume grid). Audit magnitude of normalization mask difference (`mod_data > 0` vs `any(imgs > 0)`) in Day 02 dataset tooling before deciding on re-preprocessing.
- **Required Acceptance Test:** Assert evaluation outputs for subset `v` are invariant when missing channels in raw `img` are altered before evaluation, including bounding-box calculation.
- **Scheduled Phase:** Day 02 (audit) & Day 07 (eval fix)
- **Verification Status:** `CONFIRMED` (code audit completed; `scripts/audit_dataset.py` static `MM-01`..`MM-04` reporting added on Day 02; normalization & eval crop fixes remain scheduled for Day 07)

---

### KI-05 — Missing MRI Affine and Geometry Validation
- **Severity:** `High`
- **Source File & Lines:** [data/preprocess_brats23.py#L67-L71](../data/preprocess_brats23.py#L67-L71); [scripts/eval_hd95_and_qualitative.py#L42](../scripts/eval_hd95_and_qualitative.py#L42)
- **Evidence:** `nib.load(p).get_fdata(...)` discards header affine matrices, voxel zooms/spacing, and orientation codes; HD95 assumes `1.0 mm` isotropic spacing without checking metadata.
- **Potential Scientific Impact:** Unaligned orientations, non-isotropic voxel spacings, or mismatched affines between modalities/segmentation would silently corrupt 3D convolutions and HD95 physical units (`mm`).
- **Proposed Correction:** Build a Day 02 lab audit script inspecting `shape`, `affine`, `zooms`, and `axcodes` across all raw NIfTI cases (`T1, T1ce, T2, FLAIR, seg`).
- **Required Acceptance Test:** Automated audit report verifying 100% shape, orientation, and `1.0 mm` isotropic spacing consistency across all 989 cohort cases on the lab machine.
- **Scheduled Phase:** Day 02
- **Verification Status:** `CONFIRMED` (auditor implemented in `scripts/audit_dataset.py` on Day 02 and validated on synthetic fixtures; physical dataset geometry check `PENDING LAB ACCESS`)

---

### KI-06 — Incomplete Dataset Integrity Checks
- **Severity:** `High`
- **Source File & Lines:** [data/preprocess_brats23.py#L63-L64,L110-L131,L158-L175](../data/preprocess_brats23.py#L63-L64); [data/dataset.py#L33-L34](../data/dataset.py#L33-L34)
- **Evidence:** Existing `.npz` files are skipped without integrity validation (`#L63-L64`); duplicate filename matches silently overwrite `case_map[case_id][mod_key]` (`#L115-L118`); `splits.json` is never audited for duplicate case IDs, cross-split overlap, subject-prefix leakage, or NaN/Inf values; `splits.json` is absent from the repository.
- **Potential Scientific Impact:** Unchecked data corruption or patient-level split leakage would invalidate all downstream benchmarks; the 989 vs. 1,251 BraTS 2023 case-count discrepancy remains unexplained.
- **Proposed Correction:** Implement a standalone dataset & split integrity auditor (`scripts/audit_dataset.py` on Day 02) verifying `splits.json` uniqueness, disjointness, subject-ID prefix separation, `.npz` tensor shapes/dtypes/NaNs/label sets, and raw folder inventory.
- **Required Acceptance Test:** Zero duplicate IDs, zero cross-split overlaps, zero NaNs/Infs, valid label set `{0,1,2,3}`, and SHA-256 recorded for `splits.json`.
- **Scheduled Phase:** Day 02
- **Verification Status:** `CONFIRMED` (code gaps verified; `scripts/audit_dataset.py` & `tests/test_dataset_audit.py` implemented on Day 02; physical dataset audit `PENDING LAB ACCESS`)

---

### KI-07 — Non-Finite Training Loss & Unlogged Step Skipping
- **Severity:** `High`
- **Source File & Lines:** [train.py#L230-L250](../train.py#L230-L250); [models/s6_modulated.py#L77-L82,L164-L165](../models/s6_modulated.py#L77-L82); [scripts/check_vram.py#L26-L28](../scripts/check_vram.py#L26-L28); [scripts/plot_thesis_figures.py#L94](../scripts/plot_thesis_figures.py#L94)
- **Evidence:** `fp16` AMP caused instability requiring a mid-run switch to `bfloat16` at Epoch 15–16 (`647e834`, `plot_thesis_figures.py#L94`). In `train.py#L234-L237`, non-finite loss zeros out accumulated gradients (`micro_accum = 0`) silently without logging skip count, discarding prior valid micro-batches in the accumulation window. `check_vram.py` still runs default `fp16` autocast.
- **Potential Scientific Impact:** Silent gradient drops alter effective batch size and bias epoch loss averages; `fp16` vs `bfloat16` transition complicates baseline reproducibility.
- **Proposed Correction:** Enforce `bfloat16` consistently (including `check_vram.py`), log `non_finite_steps` and `skipped_grad_steps` per epoch, and handle non-finite micro-batches safely before accumulation.
- **Required Acceptance Test:** Synthetic numerical stress test (`96^3`, extreme/zero inputs, `bfloat16`) confirming finite loss/gradients and explicit counter logging if triggered.
- **Scheduled Phase:** Day 04 & Day 06
- **Verification Status:** `CONFIRMED` in code; runtime frequency `UNVERIFIED` locally without `train_log.csv`

---

### KI-08 — Repeated / Un-deduplicated Epoch Records in Training Logs
- **Severity:** `Medium`
- **Source File & Lines:** [train.py#L208-L212,L274-L281](../train.py#L274-L281)
- **Evidence:** `train_log.csv` is opened in append mode `"a"` without checking existing epoch numbers on `--resume` or `--resume_best`. Resuming from `best_model.pt` or an earlier epoch appends duplicate epoch rows. Also, non-validation epochs are never written to `train_log.csv` (`#L265,L274`).
- **Potential Scientific Impact:** Produces non-monotonic or duplicate epoch entries in CSV logs, requiring manual transcription into `plot_thesis_figures.py`.
- **Proposed Correction:** Log every epoch cleanly (with `train_loss`, `lr`, `val` metrics when evaluated) and deduplicate/preserve history cleanly on resume.
- **Required Acceptance Test:** Simulated 3-epoch + resume-from-epoch-2 run producing strictly unique, monotonically increasing epoch rows `1, 2, 3`.
- **Scheduled Phase:** Day 06
- **Verification Status:** `CONFIRMED` in code (`train_log.csv` itself `NOT AVAILABLE` locally)

---

### KI-09 — Inconsistent Checkpoint Recovery (`--resume` vs `--resume_best`)
- **Severity:** `High`
- **Source File & Lines:** [train.py#L177-L190,L260-L263,L285-L288](../train.py#L177-L190)
- **Evidence:** `best_model.pt` (`#L286`) omits `"optimizer"`, so `--resume_best` restarts AdamW with zeroed first/second moment estimates. `last_model.pt` omits `"scheduler"`, RNG states, and config `args`. Passing both `--resume` and `--resume_best` silently ignores `--resume`.
- **Potential Scientific Impact:** Resumed runs (including Epoch 16–33 of v1.0) suffer optimizer moment shock and broken reproducibility.
- **Proposed Correction:** Save complete state (`model`, `optimizer`, `scheduler`, `rng_states`, `epoch`, `best_score`, `config`) in checkpoints and validate mutually exclusive resume flags.
- **Required Acceptance Test:** Pause-and-resume equivalence test verifying resumed training matches uninterrupted run trajectory within floating-point tolerance.
- **Scheduled Phase:** Day 06
- **Verification Status:** `CONFIRMED`

---

### KI-10 — Missing Scheduler-State Preservation
- **Severity:** `High`
- **Source File & Lines:** [train.py#L192-L201,L255,L260-L263,L285-L288](../train.py#L192-L201)
- **Evidence:** `scheduler.state_dict()` is never saved or loaded. On resume (`start_epoch > 1`), `lr_lambda` builds a fresh schedule over `total_rem = args.epochs - start_epoch + 1` with a new 2-epoch warmup (`#L195`), altering the learning rate curve.
- **Potential Scientific Impact:** Breaks learning-rate continuity across resumed sessions and invalidates budget matching between uninterrupted and resumed runs.
- **Proposed Correction:** Construct cosine schedule over total `args.epochs`, save `scheduler.state_dict()`, and restore it on resume.
- **Required Acceptance Test:** Verify `optimizer.param_groups[0]["lr"]` at epoch $k$ is identical between uninterrupted and resumed runs.
- **Scheduled Phase:** Day 06
- **Verification Status:** `CONFIRMED`

---

### KI-11 — Inconsistent Sliding-Window Evaluation Across Scripts
- **Severity:** `High`
- **Source File & Lines:** [train.py#L16-L59](../train.py#L16-L59); [scripts/eval_15_subsets.py#L118-L179,L206](../scripts/eval_15_subsets.py#L118-L179); [scripts/eval_hd95_and_qualitative.py#L84-L147](../scripts/eval_hd95_and_qualitative.py#L84-L147)
- **Evidence:** `train.py` uses full-volume sliding window with `overlap=0.25`; `eval_15_subsets.py` uses bbox-cropped sliding window with `overlap=0.0`; `eval_hd95_and_qualitative.py` hardcodes bbox-cropped `stride=96` (`overlap=0.0`). At Epoch 33, `train.py` (`plot_thesis_figures.py#L72`) gave `85.52%` full-mod Dice vs. `85.94%` in `results_15_subsets.csv#L16`.
- **Potential Scientific Impact:** Non-identical inference grids make validation checkpoints and post-hoc benchmarks subtly non-comparable.
- **Proposed Correction:** Create a single unified evaluation module/script used across validation and benchmarking with explicit configurable `--overlap` and zero-leakage windowing.
- **Required Acceptance Test:** Assert identical per-patient Dice scores between `train.py` validation and standalone evaluation script when run with matched settings.
- **Scheduled Phase:** Day 07
- **Verification Status:** `CONFIRMED`

---

### KI-12 — Validation vs. Test Evaluation Provenance
- **Severity:** `Critical`
- **Source File & Lines:** [scripts/eval_15_subsets.py#L210](../scripts/eval_15_subsets.py#L210); [scripts/eval_hd95_and_qualitative.py#L230](../scripts/eval_hd95_and_qualitative.py#L230); [scripts/eval_latent_alignment.py#L27](../scripts/eval_latent_alignment.py#L27); [reports/hd95_qualitative/hd95_qualitative_log_ep33.tex#L26](../reports/hd95_qualitative/hd95_qualitative_log_ep33.tex#L26)
- **Evidence:** All evaluation scripts hardcode `split="val"` (`N=98`), which is also the checkpoint selection split in `train.py#L283-L288`. There is no `--split` flag and no test-set evaluation.
- **Potential Scientific Impact:** Reporting validation-selected scores as final generalization performance would introduce optimistic selection bias; v1.0 results must remain labeled validation-split preliminary results.
- **Proposed Correction:** Add explicit `--split {val,test}` CLI argument with a strict lock warning/guard against running `test` prior to frozen model selection.
- **Required Acceptance Test:** Verify `val` and `test` outputs write to separate split-tagged directories and never overwrite each other.
- **Scheduled Phase:** Day 07
- **Verification Status:** `CONFIRMED`

---

### KI-13 — Incomplete HD95 Evaluation & Penalty Geometry Assumption
- **Severity:** `Medium`
- **Source File & Lines:** [scripts/eval_hd95_and_qualitative.py#L20-L27,L41-L71](../scripts/eval_hd95_and_qualitative.py#L20-L27); [results/mcmamba3d_base/results_hd95.csv](../results/mcmamba3d_base/results_hd95.csv)
- **Evidence:** HD95 is computed for only 6 of 15 modality subsets (`CLINICAL_MASKS`), omitting 9 subsets (including worst-case `T1`). Additionally, `compute_brats_hd95#L54` hardcodes empty-mismatch penalty `373.13` (`240x240x155` diagonal) even though preprocessed `.npz` volumes are cropped to patient-specific bounding boxes.
- **Potential Scientific Impact:** Partial subset HD95 hides worst-case boundary failures; empty-mismatch counts are not logged separately from finite surface HD95 values.
- **Proposed Correction:** Compute HD95 across all 15 subsets in the unified evaluator and report both BraTS-penalized HD95 and mismatch/empty-case counts explicitly.
- **Required Acceptance Test:** Verify 15-row HD95 CSV output plus explicit empty-ET mismatch counter on synthetic volumes.
- **Scheduled Phase:** Day 07
- **Verification Status:** `CONFIRMED`

---

### KI-14 — Inadequate Independent Loss Ablation
- **Severity:** `High`
- **Source File & Lines:** [train.py#L129,L161-L165](../train.py#L129); [losses/topology_loss.py#L26,L64-L88](../losses/topology_loss.py#L26)
- **Evidence:** `--no_topo` sets all three weights (`w_inc, w_grad, w_et_aux`) to `0.0` simultaneously; there are no CLI flags to vary each loss term independently (`L01`, `L02`, `L03`). Also, `l_grad` priority fallback (`T1 -> T2 -> FLAIR -> T1ce`) has not been evaluated for edge mismatch when `T1ce` is absent.
- **Potential Scientific Impact:** Impossible to attribute performance or boundary gains to inclusion vs. gradient alignment vs. ET presence supervision.
- **Proposed Correction:** Expose `--w_inc`, `--w_grad`, and `--w_et_aux` CLI parameters cleanly in `train.py` and run `L00`–`L04` independently.
- **Required Acceptance Test:** Unit test verifying each weight independently activates/zeroes only its corresponding loss term.
- **Scheduled Phase:** Day 05
- **Verification Status:** `CONFIRMED`

---

### KI-15 — ET Auxiliary Post-Processing Confounding
- **Severity:** `Critical`
- **Source File & Lines:** [train.py#L97-L98,L161-L162](../train.py#L97-L98); [scripts/eval_15_subsets.py#L185-L186](../scripts/eval_15_subsets.py#L185-L186); [scripts/eval_hd95_and_qualitative.py#L152-L153](../scripts/eval_hd95_and_qualitative.py#L152-L153)
- **Evidence:** Inference applies `if max_et_prob < 0.35 and pred_bin[0, 2].sum() < 50: pred_bin[0, 2] = 0.0` unconditionally, even when `--no_topo` sets `w_et_aux = 0.0` and leaves `et_head` completely untrained!
- **Potential Scientific Impact:** Random/untrained `et_head` logits corrupt ET Dice on `--no_topo` (`L00`) and any architecture ablation trained without `w_et_aux > 0`.
- **Proposed Correction:** Decouple ET post-processing into an explicit evaluation flag (`--use_et_head_gate`, disabled by default when `w_et_aux == 0`), and evaluate raw + post-processed metrics separately.
- **Required Acceptance Test:** Verify `L00` evaluation runs identically regardless of random re-initialization of `et_head` weights when gating is off.
- **Scheduled Phase:** Day 05 & Day 07
- **Verification Status:** `CONFIRMED`

---

### KI-16 — Potential Complexity Overstatement
- **Severity:** `Medium`
- **Source File & Lines:** [models/s6_modulated.py#L68-L95,L160-L162](../models/s6_modulated.py#L68-L95); commit `7547bfe` message
- **Evidence:** Commit `7547bfe` describes `_scan_1d_parallel` as an `O(log L)` scan; however, the Hillis–Steele prefix scan executes $\lceil \log_2 L \rceil$ parallel steps of width $L - \text{step}$, requiring $\Theta(L \log L \cdot C \cdot d_{\text{state}})$ total arithmetic work (and $O(L \log L)$ intermediate tensor allocations unless checkpointed) across 6 directional scans per block.
- **Potential Scientific Impact:** Overstating computational complexity as $O(N)$ linear work rather than $O(\log L)$ parallel depth / $O(N \log L)$ work would fail peer review scrutiny.
- **Proposed Correction:** Report complexity rigorously as $O(\log L)$ parallel scan depth and $O(L \log L)$ scan work per axis, benchmarked with actual VRAM and wall-clock latency.
- **Required Acceptance Test:** Documentation and profiling audit in `ARCHITECTURE.md` and `check_vram.py` (no mathematical change to v1.0 scan required unless optimizing v1.1).
- **Scheduled Phase:** Day 01 (documented) & Day 06 (benchmarked)
- **Verification Status:** `CONFIRMED`

---

### KI-17 — Missing Reproducible Experiment Configuration & Plot/Hook Discrepancies
- **Severity:** `High`
- **Source File & Lines:** [train.py#L120,L148-L155](../train.py#L120); [data/dataset.py#L43-L73](../data/dataset.py#L43-L73); [scripts/plot_thesis_figures.py#L19-L33,L70-L81,L196](../scripts/plot_thesis_figures.py#L19-L33); [scripts/eval_latent_alignment.py#L35-L40,L95-L99](../scripts/eval_latent_alignment.py#L35-L40); [results/mcmamba3d_base/latent_alignment.csv#L1](../results/mcmamba3d_base/latent_alignment.csv#L1)
- **Evidence:**
  1. No `requirements.txt`, no per-run `config.json`, no global RNG seeding or `DataLoader` `worker_init_fn`, and hardcoded Windows paths (`C:\USER2\...`).
  2. `scripts/plot_thesis_figures.py#L30-L33` hardcodes 2-modality tier averages (`WT=80.21, TC=74.26, Mean=72.76`) that disagree with `results_15_subsets.csv` (`WT=83.54, TC=74.27, Mean=73.87`), and hardcodes training curves instead of parsing `train_log.csv`.
  3. `scripts/eval_latent_alignment.py#L36-L38` matches `"mamba" in class_name.lower()`, inadvertently hooking the root `MCMamba3D` (`''`) output `seg_logits` instead of `stem`, producing an empty CSV column header `,,enc1` in `latent_alignment.csv#L1`, which `plot_thesis_figures.py#L196` mislabels `"Stem / Enc 0"`.
- **Potential Scientific Impact:** Compromises exact experimental replay and introduces figure-vs-table discrepancies.
- **Proposed Correction:** Add `requirements.txt`, save full JSON config + git commit + seeds per run, enforce deterministic seeding/worker init, and regenerate figures directly from CSVs after fixing hook selection.
- **Required Acceptance Test:** Two seeded 1-epoch dry runs with identical seed produce identical batch order, masks, losses, and `config.json`.
- **Scheduled Phase:** Day 06 & Day 07
- **Verification Status:** `CONFIRMED`

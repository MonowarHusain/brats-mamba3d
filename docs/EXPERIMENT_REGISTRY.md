# MCMamba3D — Experiment Registry

> [!NOTE]
> All experiments below are currently **`PLANNED`** and have **not** been executed. Pilot priority is assigned to **`E00`**, **`E02`**, and **`E07`**. **`E12`** is mandatory before making any distinctiveness claims regarding state-writing modulation.

## Summary Index

| ID | Category | Short Title | Pilot Priority | Status |
|---|---|---|---|---|
| `E00` | Architecture | Standard unconditioned SSM | **Pilot #1** | `PLANNED` |
| `E01` | Architecture | Availability-conditioned FiLM | Standard | `PLANNED` |
| `E02` | Architecture | Availability and variance-conditioned FiLM | **Pilot #2** | `PLANNED` |
| `E03` | Architecture | Delta modulation only | Standard | `PLANNED` |
| `E04` | Architecture | State-writing gate only | Standard | `PLANNED` |
| `E05` | Architecture | Joint modulation using availability only | Standard | `PLANNED` |
| `E06` | Architecture | Joint modulation using variance only | Standard | `PLANNED` |
| `E07` | Architecture | Joint modulation using availability and variance | **Pilot #3** | `PLANNED` |
| `E08` | Architecture | Joint modulation using availability and mean | Standard | `PLANNED` |
| `E09` | Architecture | Joint modulation using availability, mean, and variance | Standard | `PLANNED` |
| `E10` | Architecture | Direct $B$ modulation | Standard | `PLANNED` |
| `E11` | Architecture | Multiplicative versus additive delta modulation | Standard | `PLANNED` |
| `E12` | Control | Context-matched input-gating control | **Essential Control** | `PLANNED` |
| `L00` | Loss | Dice + BCE | Baseline Loss | `PLANNED` |
| `L01` | Loss | Dice + BCE + anatomical inclusion | Standard | `PLANNED` |
| `L02` | Loss | Dice + BCE + gradient alignment | Standard | `PLANNED` |
| `L03` | Loss | Dice + BCE + ET auxiliary supervision | Standard | `PLANNED` |
| `L04` | Loss | Complete composite loss | Standard | `PLANNED` |
| `S01` | Scanning | Single-axis unidirectional | Standard | `PLANNED` |
| `S02` | Scanning | Single-axis bidirectional | Standard | `PLANNED` |
| `S03` | Scanning | Three-axis bidirectional | Standard | `PLANNED` |

---

## Part A: Architecture & Conditioning Experiments (`E00`–`E12`)

### E00 — Standard unconditioned SSM `[PILOT]`
- **Research question:** What missing-modality segmentation performance does the shared CNN + 3-axis bidirectional S6 backbone achieve without any `mod_net` conditioning (`d_mod=0, b_mod=0`)?
- **Hypothesis:** Zero-conditioned SSM relies solely on masked input channels and shared CNN/S6 weights, establishing the true unconditioned baseline (replacing the invalid `--no_mod_cond` flag).
- **Independent variable:** Removal/bypass of `mod_net` and `compute_modality_context` (`d_mod = 0`, `b_mod = 0` identically).
- **Controlled variables:** Backbone (`base_ch=24, d_state=8`), `L00` (Dice + BCE), `96^3` patches, `bfloat16`, AdamW `lr=2e-4`, `accum_steps=4`, internal `x * v` enforcement, identical unified sliding-window eval.
- **Configuration:** `MCMamba3D` with `cond_mode="none"`, loss `L00`, epochs `TBD` (matched across pilots, e.g., 45).
- **Computational budget:** ~6–8 hrs RTX 3070 Ti (8 GB VRAM) — exact duration `TBD` after Day 02/06 timing benchmark.
- **Evaluation metrics:** 15-subset Dice & HD95 on `val`, tier averages, worst-subset Dice, params, peak VRAM.
- **Random seed:** `42` (pilot); multi-seed `{42, 100, 2026}` if selected.
- **Git commit:** `PENDING` (post-v1.1 infra fixes).
- **Status:** `PLANNED`
- **Result location:** `results/v1.1/E00_uncond_ssm/`
- **Interpretation:** `PENDING`
- **Limitations:** Cannot distinguish feature-level vs. SSM conditioning alone until paired with `E02`, `E07`, `E12`.

### E01 — Availability-conditioned FiLM
- **Research question:** Does feature-level FiLM conditioning (`gamma, beta`) driven solely by binary availability $v \in \{0,1\}^4$ outperform `E00`?
- **Hypothesis:** Global channel-wise affine modulation conditioned on $v$ improves calibration across missing-modality subsets without modifying SSM recurrence parameters.
- **Independent variable:** Feature-level FiLM (`(1 + gamma(v)) * h + beta(v)`) using `4`-channel $v$ context.
- **Controlled variables:** Same backbone, `L00` loss, matched `mod_net`-scale parameter count, `96^3`, `bfloat16`, AdamW, unified eval.
- **Configuration:** `cond_mode="film_v"`, `mod_in_ch=4`, loss `L00`.
- **Computational budget:** Matched to `E00` (~6–8 hrs RTX 3070 Ti, `TBD`).
- **Evaluation metrics:** 15-subset Dice & HD95 on `val`, params, peak VRAM.
- **Random seed:** `42`
- **Git commit:** `PENDING`
- **Status:** `PLANNED`
- **Result location:** `results/v1.1/E01_film_v/`
- **Interpretation:** `PENDING`
- **Limitations:** Lacks spatial intensity statistics; static across spatial locations.

### E02 — Availability and variance-conditioned FiLM `[PILOT]`
- **Research question:** Does feature-level FiLM conditioning driven by availability $v$ and observed-modality intensity statistics outperform `E00` under matched context and capacity?
- **Hypothesis:** Spatial FiLM (`gamma(mod_ctx), beta(mod_ctx)`) provides a strong feature-level comparator to test whether SSM-parameter conditioning (`E07`) adds benefit beyond feature scaling/shifting.
- **Independent variable:** Feature-level FiLM at S6 block inputs/outputs using the same context tensor as `E07` (`d_mod=0, b_mod=0`).
- **Controlled variables:** Backbone, `L00` loss, context generator, parameter budget (~64K conditioning params), `96^3`, `bfloat16`, unified eval.
- **Configuration:** `cond_mode="film_v_var"`, loss `L00`.
- **Computational budget:** Matched to `E00` (~6–8 hrs RTX 3070 Ti, `TBD`).
- **Evaluation metrics:** 15-subset Dice & HD95 on `val`, paired Wilcoxon vs. `E00` and `E07`.
- **Random seed:** `42` (multi-seed if promoted).
- **Git commit:** `PENDING`
- **Status:** `PLANNED`
- **Result location:** `results/v1.1/E02_film_v_var/`
- **Interpretation:** `PENDING`
- **Limitations:** Inherits any single-modality variance limitation unless context definition is synchronized across `E02` and `E07`.

### E03 — Delta modulation only
- **Research question:** What is the contribution of conditioning only the discretization step $\Delta_t$ (`d_mod != 0`, `b_mod = 0`)?
- **Hypothesis:** Modulating $\Delta_t$ alters both state decay $\exp(\Delta_t A)$ and writing weight $\Delta_t B_t u_t$, capturing part of the missing-modality gain.
- **Independent variable:** `d_mod` active, `b_mod` disabled (`0`).
- **Controlled variables:** Backbone, `mod_ctx`, `L00` loss, training/eval protocol.
- **Configuration:** `cond_mode="delta_only"`, loss `L00`.
- **Computational budget:** Matched to `E00`.
- **Evaluation metrics:** 15-subset Dice & HD95 on `val`.
- **Random seed:** `42`
- **Git commit:** `PENDING`
- **Status:** `PLANNED`
- **Result location:** `results/v1.1/E03_delta_only/`
- **Interpretation:** `PENDING`
- **Limitations:** Couples retention and writing through $\Delta_t$.

### E04 — State-writing gate only
- **Research question:** What is the contribution of conditioning only the input/state-writing gate $g_t = 1 + \tanh(b^{\text{mod}}_t)$ (`d_mod = 0`, `b_mod != 0`)?
- **Hypothesis:** State-writing gating selectively suppresses unreliable voxel inputs without altering memory decay $a_t = \exp(\Delta_t A)$.
- **Independent variable:** `b_mod` active, `d_mod` disabled (`0`).
- **Controlled variables:** Backbone, `mod_ctx`, `L00` loss, training/eval protocol.
- **Configuration:** `cond_mode="gate_only"`, loss `L00`.
- **Computational budget:** Matched to `E00`.
- **Evaluation metrics:** 15-subset Dice & HD95 on `val`.
- **Random seed:** `42`
- **Git commit:** `PENDING`
- **Status:** `PLANNED`
- **Result location:** `results/v1.1/E04_gate_only/`
- **Interpretation:** `PENDING`
- **Limitations:** Must be compared with `E12` to rule out generic pre-SSM input gating effects.

### E05 — Joint modulation using availability only
- **Research question:** How much of the joint `d_mod + b_mod` gain comes solely from modality availability $v$ without intensity variance?
- **Hypothesis:** Conditioning `mod_net` on 4-channel $v$ captures global modality-protocol adaptation, while missing spatial boundary modulation.
- **Independent variable:** `mod_ctx = v_spatial` (`4` channels).
- **Controlled variables:** Backbone, joint `d_mod + b_mod`, `L00` loss, training/eval protocol.
- **Configuration:** `cond_mode="joint_v"`, `mod_in_ch=4`, loss `L00`.
- **Computational budget:** Matched to `E00`.
- **Evaluation metrics:** 15-subset Dice & HD95 on `val`.
- **Random seed:** `42`
- **Git commit:** `PENDING`
- **Status:** `PLANNED`
- **Result location:** `results/v1.1/E05_joint_v/`
- **Interpretation:** `PENDING`
- **Limitations:** Constant context across all voxels per scan.

### E06 — Joint modulation using variance only
- **Research question:** Can observed-modality variance alone (without explicit binary mask $v$) drive effective joint SSM modulation?
- **Hypothesis:** Without $v$, `var_avail` cannot distinguish between missing modalities (`0` variance in 1-mod cases) and identical intensity across modalities.
- **Independent variable:** `mod_ctx = var_avail` (`1` channel).
- **Controlled variables:** Backbone, joint `d_mod + b_mod`, `L00` loss, training/eval protocol.
- **Configuration:** `cond_mode="joint_var"`, `mod_in_ch=1`, loss `L00`.
- **Computational budget:** Matched to `E00`.
- **Evaluation metrics:** 15-subset Dice & HD95 on `val`.
- **Random seed:** `42`
- **Git commit:** `PENDING`
- **Status:** `PLANNED`
- **Result location:** `results/v1.1/E06_joint_var/`
- **Interpretation:** `PENDING`
- **Limitations:** Ambiguous across all 4 single-modality subsets where `var_avail == 0`.

### E07 — Joint modulation using availability and variance `[PILOT]`
- **Research question:** Does v1.1 joint SSM modulation (`d_mod + b_mod`) driven by availability $v$ and variance outperform both `E00` (unconditioned) and `E02` (context-matched FiLM) under `L00`?
- **Hypothesis:** Joint conditioning of $\Delta_t$ and $g_t$ outperforms `E00` and `E02` on missing-modality subsets under matched computational budget.
- **Independent variable:** Joint `d_mod + b_mod` SSM conditioning using `[var_avail, v_spatial]` (after Day 03 masking/context fixes).
- **Controlled variables:** Backbone, `L00` loss, parameter budget, `96^3`, `bfloat16`, unified eval.
- **Configuration:** `cond_mode="joint_v_var"`, `mod_in_ch=5`, loss `L00`.
- **Computational budget:** Matched to `E00` (~6–8 hrs RTX 3070 Ti, `TBD`).
- **Evaluation metrics:** 15-subset Dice & HD95 on `val`, paired Wilcoxon vs. `E00`, `E02`, `E12`.
- **Random seed:** `42` (multi-seed if promoted).
- **Git commit:** `PENDING`
- **Status:** `PLANNED`
- **Result location:** `results/v1.1/E07_joint_v_var/`
- **Interpretation:** `PENDING`
- **Limitations:** Single-modality variance collapse must be documented/handled consistently vs. `E08`/`E09`.

### E08 — Joint modulation using availability and mean
- **Research question:** Does replacing `var_avail` with `mean_avail` avoid single-modality context collapse (`var_avail = 0`) and improve single-modality segmentation?
- **Hypothesis:** `mean_avail` preserves voxel-wise anatomical intensity contrast even when `|V| = 1`, improving 1-modality Dice over `E07`.
- **Independent variable:** `mod_ctx = [mean_avail, v_spatial]` (`5` channels).
- **Controlled variables:** Backbone, joint `d_mod + b_mod`, `L00` loss, training/eval protocol.
- **Configuration:** `cond_mode="joint_v_mean"`, `mod_in_ch=5`, loss `L00`.
- **Computational budget:** Matched to `E00`.
- **Evaluation metrics:** 15-subset Dice & HD95 on `val`, focus on 1-modality tier.
- **Random seed:** `42`
- **Git commit:** `PENDING`
- **Status:** `PLANNED`
- **Result location:** `results/v1.1/E08_joint_v_mean/`
- **Interpretation:** `PENDING`
- **Limitations:** Omits inter-modality disagreement signal (`var_avail`).

### E09 — Joint modulation using availability, mean, and variance
- **Research question:** Does providing `[mean_avail, var_avail, v_spatial]` (`6` channels) combine single-modality anatomical preservation with multi-modality disagreement?
- **Hypothesis:** Combining `mean_avail` and `var_avail` with $v$ outperforms both `E07` (on 1-mod) and `E08` (on multi-mod).
- **Independent variable:** `mod_ctx = [mean_avail, var_avail, v_spatial]` (`6` channels).
- **Controlled variables:** Backbone, joint `d_mod + b_mod`, `L00` loss, training/eval protocol.
- **Configuration:** `cond_mode="joint_v_mean_var"`, `mod_in_ch=6`, loss `L00`.
- **Computational budget:** Matched to `E00`.
- **Evaluation metrics:** 15-subset Dice & HD95 on `val`.
- **Random seed:** `42`
- **Git commit:** `PENDING`
- **Status:** `PLANNED`
- **Result location:** `results/v1.1/E09_joint_v_mean_var/`
- **Interpretation:** `PENDING`
- **Limitations:** Slightly larger first `mod_net` conv (`6` vs `5` input channels: `+7` to `+48` params per block).

### E10 — Direct $B$ modulation
- **Research question:** Does modulating the input-to-state matrix $B_t \in \mathbb{R}^{d_{\text{state}}}$ directly (e.g., state-dimension-aware $B_t + \Delta B^{\text{mod}}_t$ or multiplicative $B_{t,n}$) outperform scalar channel-wise state-writing gating $g_t$?
- **Hypothesis:** Direct $(L, d_{\text{state}})$ or $(L, C, d_{\text{state}})$ modulation of $B_t$ provides richer latent-state control than rank-1 channel-wise $g_t$ scaling.
- **Independent variable:** Explicit $B_t$ projection modulation inside `_scan_1d_parallel`.
- **Controlled variables:** Backbone, `d_mod` + context, `L00` loss, matched param budget.
- **Configuration:** `cond_mode="direct_B"`, loss `L00`.
- **Computational budget:** Matched to `E00` (monitor VRAM due to `d_state` expansion).
- **Evaluation metrics:** 15-subset Dice & HD95 on `val`, peak VRAM.
- **Random seed:** `42`
- **Git commit:** `PENDING`
- **Status:** `PLANNED`
- **Result location:** `results/v1.1/E10_direct_B/`
- **Interpretation:** `PENDING`
- **Limitations:** Higher memory pressure if $B$ becomes channel-dependent `(M, L, C, d_state)`.

### E11 — Multiplicative versus additive delta modulation
- **Research question:** Does multiplicative modulation $\Delta_t = \mathrm{softplus}(W_\Delta u_t + b_\Delta) \cdot (1 + \tanh(d^{\text{mod}}_t))$ behave more stably or accurately than additive pre-softplus modulation $\mathrm{softplus}(W_\Delta u_t + b_\Delta + d^{\text{mod}}_t)$?
- **Hypothesis:** Multiplicative scaling preserves $\Delta_t$ positivity symmetrically around initialization while bounding relative step-size shifts to $(0, 2\times)$.
- **Independent variable:** Functional form of `d_mod` injection into $\Delta_t$.
- **Controlled variables:** Backbone, `b_mod`, `mod_ctx`, `L00` loss, clamping bounds.
- **Configuration:** `cond_mode="mult_delta"` vs `"add_delta"` (`E07`), loss `L00`.
- **Computational budget:** Matched to `E00`.
- **Evaluation metrics:** 15-subset Dice & HD95 on `val`, gradient norm stability.
- **Random seed:** `42`
- **Git commit:** `PENDING`
- **Status:** `PLANNED`
- **Result location:** `results/v1.1/E11_mult_vs_add_delta/`
- **Interpretation:** `PENDING`
- **Limitations:** Sensitive to clamp range `[1e-4, 1.0]`.

### E12 — Context-matched input-gating control `[ESSENTIAL CONTROL]`
- **Research question:** Is the gain of `E07` (or `E04`) genuinely due to conditioning inside the SSM recurrence, or can an identical context-matched gate applied purely to the feed-forward input $u$ (or CNN skip/residual feature) outside the recurrence match it?
- **Hypothesis:** If `E07` outperforms `E12` under matched `mod_net` architecture and parameter count, this provides controlled evidence that modulating SSM recurrence dynamics ($\Delta_t$ + state-writing inside the scan) contributes beyond feed-forward input gating.
- **Independent variable:** Placement of `mod_net`-driven gating/modulation on feed-forward feature $u$ (with `d_mod=0`, standard unconditioned S6 scan, and matched output/skip scaling) vs. inside `_scan_1d_parallel`.
- **Controlled variables:** Exact same `mod_net` topology and parameter count (`64,128`), same `mod_ctx`, same `L00` loss, same backbone and training recipe.
- **Configuration:** `cond_mode="input_gate_ctrl"`, loss `L00`.
- **Computational budget:** Matched to `E00` (~6–8 hrs RTX 3070 Ti, `TBD`).
- **Evaluation metrics:** 15-subset Dice & HD95 on `val`, paired Wilcoxon vs. `E07` and `E02`.
- **Random seed:** `42` (multi-seed paired with `E07`).
- **Git commit:** `PENDING`
- **Status:** `PLANNED`
- **Result location:** `results/v1.1/E12_input_gate_ctrl/`
- **Interpretation:** `PENDING`
- **Limitations:** Note that because `b_gate` in v1.0 already scales `seq * b_gate` *before* `B_base * u_f` (while `B_base` and `dt` are computed from un-gated `seq`), `E12` must also isolate gating `u` *before* `B_proj/C_proj/dt_proj` vs. gating *only* the `B*u` term vs. gating `y_mean` after the scan.

---

## Part B: Loss Function Ablations (`L00`–`L04`)

> [!IMPORTANT]
> All loss ablations (`L00`–`L04`) will run on a **fixed** architecture (initially `E07` or `E00`, fixed before starting `L*`) with ET post-processing decoupled so `et_head` never confounds runs where `w_et_aux = 0`.

### L00 — Dice + BCE
- **Research question:** What baseline performance does pure multi-region soft Dice + BCE achieve without auxiliary topology terms?
- **Hypothesis:** Establishes an unconfounded baseline free from heuristic gradient-reference priority biases and untrained `et_head` gating.
- **Independent variable:** `(w_inc, w_grad, w_et_aux) = (0.0, 0.0, 0.0)`.
- **Controlled variables:** Fixed backbone, seed `42`, unified eval without `et_head` gating.
- **Configuration:** `AnatomyCoupledTopologyLoss(0.0, 0.0, 0.0)`.
- **Computational budget:** Matched (~6–8 hrs, `TBD`).
- **Evaluation metrics:** 15-subset Dice & HD95 on `val`, hierarchy violation rate (`ET > TC` or `TC > WT` raw probs).
- **Random seed:** `42`
- **Git commit:** `PENDING`
- **Status:** `PLANNED`
- **Result location:** `results/v1.1/L00_dice_bce/`
- **Interpretation:** `PENDING`
- **Limitations:** None beyond shared backbone choice.

### L01 — Dice + BCE + anatomical inclusion
- **Research question:** Does soft hierarchical inclusion penalty (`w_inc=0.25`) improve anatomical consistency and TC/ET Dice/HD95 over `L00`?
- **Hypothesis:** Penalizing `relu(p_ET - p_TC) + relu(p_TC - p_WT)` reduces out-of-core ET false positives.
- **Independent variable:** `w_inc = 0.25` (`w_grad=0.0, w_et_aux=0.0`).
- **Controlled variables:** Identical to `L00`.
- **Configuration:** `AnatomyCoupledTopologyLoss(0.25, 0.0, 0.0)`.
- **Computational budget:** Matched to `L00`.
- **Evaluation metrics:** 15-subset Dice & HD95 on `val`, raw hierarchy violation rate.
- **Random seed:** `42`
- **Git commit:** `PENDING`
- **Status:** `PLANNED`
- **Result location:** `results/v1.1/L01_inclusion/`
- **Interpretation:** `PENDING`
- **Limitations:** Post-processing also enforces `ET <= TC <= WT` at inference; both raw and post-processed metrics must be logged.

### L02 — Dice + BCE + gradient alignment
- **Research question:** Does internal-TC spatial gradient alignment (`w_grad=0.15`) sharpen ET/TC HD95 without degrading missing-T1ce performance?
- **Hypothesis:** Aligning ET probability gradients with structural MRI gradients sharpens boundaries when structural edges exist, though fallback priority (`T1->T2->FLAIR->T1ce`) may misalign when T1ce is absent.
- **Independent variable:** `w_grad = 0.15` (`w_inc=0.0, w_et_aux=0.0`).
- **Controlled variables:** Identical to `L00`.
- **Configuration:** `AnatomyCoupledTopologyLoss(0.0, 0.15, 0.0)`.
- **Computational budget:** Matched to `L00`.
- **Evaluation metrics:** 15-subset Dice & HD95 on `val`, specifically ET/TC HD95.
- **Random seed:** `42`
- **Git commit:** `PENDING`
- **Status:** `PLANNED`
- **Result location:** `results/v1.1/L02_grad_align/`
- **Interpretation:** `PENDING`
- **Limitations:** `T1`-only reference edges may not align with enhancing tumor margins.

### L03 — Dice + BCE + ET auxiliary supervision
- **Research question:** Does training `et_head` (`w_et_aux=0.10`) improve empty-ET specificity (and how much comes from training vs. inference thresholding)?
- **Hypothesis:** Auxiliary ET presence supervision reduces false-positive ET predictions on empty-ET scans when paired with thresholded post-processing.
- **Independent variable:** `w_et_aux = 0.10` (`w_inc=0.0, w_grad=0.0`), evaluated both **with** and **without** inference `et_head` gating.
- **Controlled variables:** Identical to `L00`.
- **Configuration:** `AnatomyCoupledTopologyLoss(0.0, 0.0, 0.10)`.
- **Computational budget:** Matched to `L00`.
- **Evaluation metrics:** 15-subset Dice & HD95 on `val`, false-positive ET rate on empty-ET cases.
- **Random seed:** `42`
- **Git commit:** `PENDING`
- **Status:** `PLANNED`
- **Result location:** `results/v1.1/L03_et_aux/`
- **Interpretation:** `PENDING`
- **Limitations:** Threshold `(0.35, 50 voxels)` is heuristic unless tuned strictly on `val`.

### L04 — Complete composite loss
- **Research question:** Does combining all three auxiliary terms `(w_inc=0.25, w_grad=0.15, w_et_aux=0.10)` outperform `L00` and each individual component `L01`–`L03`?
- **Hypothesis:** Additive combination improves boundary precision (HD95) and ET specificity without harming WT/TC Dice.
- **Independent variable:** `(w_inc, w_grad, w_et_aux) = (0.25, 0.15, 0.10)`.
- **Controlled variables:** Identical to `L00`.
- **Configuration:** `AnatomyCoupledTopologyLoss(0.25, 0.15, 0.10)`.
- **Computational budget:** Matched to `L00`.
- **Evaluation metrics:** 15-subset Dice & HD95 on `val` (both raw and post-processed).
- **Random seed:** `42`
- **Git commit:** `PENDING`
- **Status:** `PLANNED`
- **Result location:** `results/v1.1/L04_composite/`
- **Interpretation:** `PENDING`
- **Limitations:** Interactions between `w_grad` and `w_inc` are not tuned via grid search.

---

## Part C: Spatial Scanning Ablations (`S01`–`S03`)

### S01 — Single-axis unidirectional
- **Research question:** How does single-axis unidirectional scanning (`axis=2` / D-axis forward only) compare in accuracy, VRAM, and runtime?
- **Hypothesis:** Unidirectional scanning lacks symmetric spatial context along H/W and backward D, degrading segmentation accuracy despite ~6x fewer scan passes.
- **Independent variable:** Scan configuration = 1 axis (`D`), 1 direction (`forward`).
- **Controlled variables:** Fixed conditioning (`E07` or `E00`), `L00` loss, `base_ch=24, d_state=8`, `96^3`, `bfloat16`.
- **Configuration:** `scan_mode="1d_uni"`.
- **Computational budget:** Faster than `S03` (estimated < 4 hrs, `TBD`).
- **Evaluation metrics:** 15-subset Dice & HD95 on `val`, peak VRAM, epoch time, inference s/vol.
- **Random seed:** `42`
- **Git commit:** `PENDING`
- **Status:** `PLANNED`
- **Result location:** `results/v1.1/S01_1axis_uni/`
- **Interpretation:** `PENDING`
- **Limitations:** Asymmetric orientation bias along D axis.

### S02 — Single-axis bidirectional
- **Research question:** Does adding backward scan along a single axis recover most of the gap over `S01`, or are all 3 spatial axes needed?
- **Hypothesis:** Bidirectional D-axis scanning removes directional asymmetry along Z, while lacking long-range H/W context beyond `dw_conv` and CNN pooling.
- **Independent variable:** Scan configuration = 1 axis (`D`), 2 directions (`fwd + bwd`).
- **Controlled variables:** Identical to `S01`.
- **Configuration:** `scan_mode="1d_bi"`.
- **Computational budget:** Faster than `S03` (`TBD`).
- **Evaluation metrics:** 15-subset Dice & HD95 on `val`, peak VRAM, epoch time, inference s/vol.
- **Random seed:** `42`
- **Git commit:** `PENDING`
- **Status:** `PLANNED`
- **Result location:** `results/v1.1/S02_1axis_bi/`
- **Interpretation:** `PENDING`
- **Limitations:** Relies on CNN `3x3x3` kernels for H/W propagation.

### S03 — Three-axis bidirectional
- **Research question:** What is the marginal accuracy gain vs. VRAM/runtime cost of full 3-axis bidirectional scanning (`D, H, W` × `fwd, bwd` = 6 passes per block)?
- **Hypothesis:** Three-axis bidirectional scanning achieves isotropic long-range volumetric context and highest Dice/HD95 at 3x the compute of `S02`.
- **Independent variable:** Scan configuration = 3 axes (`D, H, W`), 2 directions each (`fwd + bwd`, averaged `/ 3.0`).
- **Controlled variables:** Identical to `S01`.
- **Configuration:** `scan_mode="3d_bi"` (v1.0 default).
- **Computational budget:** Matched to `E00`/`E07` (~6–8 hrs, `TBD`).
- **Evaluation metrics:** 15-subset Dice & HD95 on `val`, peak VRAM, epoch time, inference s/vol.
- **Random seed:** `42`
- **Git commit:** `PENDING`
- **Status:** `PLANNED`
- **Result location:** `results/v1.1/S03_3axis_bi/`
- **Interpretation:** `PENDING`
- **Limitations:** Higher runtime and `O(L log L)` scan memory cost.

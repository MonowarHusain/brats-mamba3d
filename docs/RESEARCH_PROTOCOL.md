# MCMamba3D — Research Protocol

## 1. Central Research Hypothesis

> Explicit conditioning of selective state-space dynamics using MRI modality availability and observed-modality statistics improves missing-modality 3D brain tumor segmentation compared with context-matched feature-level conditioning under an equivalent computational and experimental budget.

### Operational Decomposition

To test this hypothesis rigorously without confounding variables, we separate:
1. **Conditioning Information Content:** Availability vector $v \in \{0,1\}^4$ alone vs. $v$ + observed-modality statistics (e.g., mean, corrected non-degenerate variance / spatial dispersion).
2. **Conditioning Mechanism:** Context-matched feature-level conditioning (FiLM, `E01`/`E02`), context-matched feed-forward input gating (`E12`), vs. SSM dynamics conditioning ($\Delta$ modulation `E03`, state-writing gate `E04`, joint `E05`–`E09`, direct $B$ modulation `E10`).
3. **Loss & Supervision:** Base segmentation loss (`L00`: Dice + BCE) isolated from auxiliary topology/boundary/ET-presence terms (`L01`–`L04`).

---

## 2. Core Research Principles

1. **Patient-Disjoint Splitting:** Training, validation, and test cohorts must be strictly patient-disjoint (zero overlapping case IDs or subject prefixes across splits).
2. **No Test-Set-Driven Model Selection:** Architecture, conditioning mechanisms, loss weights, post-processing thresholds, and hyperparameters are selected exclusively on the validation split (`split="val"`). The held-out test split (`split="test"`) is reserved for locked final evaluation only.
3. **Matched Experimental Budgets:** Comparative models must share identical data splits, patch sizes (`96^3`), training epochs, optimizer/scheduler recipes, effective batch size, mixed precision (`bfloat16`), and evaluation protocols.
4. **Controlled Initialization:** Where architectural modules differ only in conditioning hooks, shared backbone weights or zero-initialized residual modulation layers should be controlled so baseline behavior at step 0 matches.
5. **Independent Architecture and Loss Ablations:** Architecture ablations (`E00`–`E12`) must be evaluated under a fixed baseline loss (`L00`: Dice + BCE) first; auxiliary losses (`L01`–`L04`) must be ablated independently on a fixed architecture.
6. **Transparent Negative Reporting:** Unsuccessful experiments, degraded subsets, numerical instabilities, and non-significant controls (especially if `E12` matches `E07`) must be recorded in `EXPERIMENT_REGISTRY.md` and `RESEARCH_LOG.md` without selective omission.
7. **Multi-Seed Verification:** Final primary comparisons (e.g., `E00`, `E02`, `E12`, and the selected v1.1 architecture) should be repeated across multiple random seeds as GPU budget permits.
8. **Patient-Level Statistical Analysis:** Statistical comparisons must treat each **patient** (case ID) as the independent observational unit, rather than pooling voxel or slice metrics.
9. **Claim Discipline:** No unsupported state-of-the-art (SOTA), clinical deployment readiness, linear-complexity, calibrated-uncertainty, or novelty claims are permitted without direct empirical or mathematical proof.

---

## 3. Primary and Secondary Evaluation Outcomes

### Primary Outcomes
1. **All-Subset Mean Dice (%)**: Unweighted macro average of `(WT + TC + ET) / 3` across all 15 non-empty modality subsets on the evaluation cohort.
2. **All-Subset Mean HD95 (mm)**: Unweighted macro average of 95% Hausdorff Distance across all 15 subsets and 3 tumor regions (`[WT, TC, ET]`).
3. **Worst-Case Subset Mean Dice (%)**: Minimum mean Dice across the 15 subsets (e.g., `T1`-only or worst single-modality regime).

### Secondary Outcomes
1. **Tier-Wise Mean Dice & HD95**: Separate averages for 1-modality (4 subsets), 2-modality (6 subsets), 3-modality (4 subsets), and 4-modality (1 subset) regimes.
2. **Region-Specific Metrics**: Per-region `WT`, `TC`, and `ET` Dice and HD95, with explicit reporting of empty-ET handling.
3. **Complexity & Resource Footprint**: Total parameters, conditioning parameters, FLOPs / theoretical scan complexity, peak VRAM (GB) at `96^3`, training time per epoch, and inference latency per volume.
4. **Cross-Subset Representation Consistency**: Stage-wise latent cosine similarity to the 4-modality reference across matched architectures.

---

## 4. Statistical Testing & Reporting Standard

- **Paired Non-Parametric Tests:** Compare paired patient-level per-subset scores between models using the two-sided **Wilcoxon signed-rank test** (`N = 98` on val; `N = 199` on locked test).
- **Multiplicity Control:** Apply Holm-Bonferroni correction when testing across multiple modality subsets or multiple pairwise model comparisons.
- **Effect Size & Dispersion:** Report mean ± standard deviation and median [IQR] across patients alongside $p$-values.
- **No Unpaired Literature Comparisons as Direct Proof:** Literature numbers from external splits (e.g., 1,251-case cohorts) are context only; direct superiority claims require re-running or controlled matched experiments on our exact split.

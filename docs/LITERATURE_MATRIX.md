# MCMamba3D — Preliminary Literature Comparison Matrix

> [!IMPORTANT]
> **Evidence & Verification Policy:** No external literature PDFs, extraction sheets, or reference codebases reside inside this local repository. Therefore, entries `1–14` are initialized as `PENDING IMPORT`, and entries `15–16` (`MCU-Net`, `HST-Mamba`) remain `PENDING FULL-TEXT ACCESS`. Previous external literature work (comprising **12 paper extractions** and **2 source-code investigations**) is **not** classified as independently verified primary-source review until imported and cross-checked directly. **No citations, DOIs, parameter counts, or performance numbers have been fabricated.**

---

## Comparison Overview Table

| # | Method | Statistical Cond. | Feature-Level Adapt. | Sequence-Level Adapt. | Hidden-State Adapt. | Explicit SSM Param Adapt. | State-Writing Mod. | Verification Status |
|---:|---|---|---|---|---|---|---|---|
| 1 | CM-S6 | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` |
| 2 | Ow-Mamba | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` |
| 3 | LS3M | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` |
| 4 | UniME | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` |
| 5 | IM-Fuse | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` |
| 6 | M²SegMamba | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` |
| 7 | HeMIS | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` |
| 8 | Coupled Mamba | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` |
| 9 | PMTM | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` |
| 10 | CDMS | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` |
| 11 | MoCaf-Mamba | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` |
| 12 | Liu et al. (2026) | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` |
| 13 | MMAHH-Mamba | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` |
| 14 | MI²-Net | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` | `PENDING IMPORT` |
| 15 | MCU-Net | `PENDING FULL-TEXT` | `PENDING FULL-TEXT` | `PENDING FULL-TEXT` | `PENDING FULL-TEXT` | `PENDING FULL-TEXT` | `PENDING FULL-TEXT` | `PENDING FULL-TEXT ACCESS` |
| 16 | HST-Mamba | `PENDING FULL-TEXT` | `PENDING FULL-TEXT` | `PENDING FULL-TEXT` | `PENDING FULL-TEXT` | `PENDING FULL-TEXT` | `PENDING FULL-TEXT` | `PENDING FULL-TEXT ACCESS` |
| 17 | **MCMamba3D (v1.0)** | Yes (`var_avail`, collapses to 0 for 1-mod) | No (only `mod_net` inside S6) | Yes (`3-axis bi-dir S6`) | Indirect via $\Delta_t, g_t$ | Yes ($\Delta_t = \mathrm{softplus}(W_\Delta u_t + b_\Delta + d^{\text{mod}}_t)$) | Yes ($g_t = 1 + \tanh(b^{\text{mod}}_t)$ on $u_t$ before $B_t u_t$) | **SOURCE VERIFIED** (metrics preliminary `val`) |

---

## Detailed Registry Entries

### 1. CM-S6
- **Publication details:** `PENDING IMPORT`
- **Encoder design:** `PENDING IMPORT`
- **Missing-modality strategy:** `PENDING IMPORT`
- **Statistical conditioning:** `PENDING IMPORT`
- **Feature-level adaptation:** `PENDING IMPORT`
- **Sequence-level adaptation:** `PENDING IMPORT`
- **Hidden-state adaptation:** `PENDING IMPORT`
- **Explicit SSM parameter adaptation:** `PENDING IMPORT`
- **State-writing modulation:** `PENDING IMPORT`
- **Parameter count:** `PENDING IMPORT`
- **Dataset:** `PENDING IMPORT`
- **Experimental protocol:** `PENDING IMPORT`
- **Performance:** `PENDING IMPORT`
- **Relevance to MCMamba3D:** `PENDING IMPORT` (planned primary comparison candidate upon verified import)
- **Evidence source:** External extraction/source review (`NOT AVAILABLE` locally)
- **Verification status:** `PENDING IMPORT`

### 2. Ow-Mamba
- **Publication details:** `PENDING IMPORT`
- **Encoder design:** `PENDING IMPORT`
- **Missing-modality strategy:** `PENDING IMPORT`
- **Statistical conditioning:** `PENDING IMPORT`
- **Feature-level adaptation:** `PENDING IMPORT`
- **Sequence-level adaptation:** `PENDING IMPORT`
- **Hidden-state adaptation:** `PENDING IMPORT`
- **Explicit SSM parameter adaptation:** `PENDING IMPORT`
- **State-writing modulation:** `PENDING IMPORT`
- **Parameter count:** `PENDING IMPORT`
- **Dataset:** `PENDING IMPORT`
- **Experimental protocol:** `PENDING IMPORT`
- **Performance:** `PENDING IMPORT`
- **Relevance to MCMamba3D:** `PENDING IMPORT`
- **Evidence source:** External extraction (`NOT AVAILABLE` locally)
- **Verification status:** `PENDING IMPORT`

### 3. LS3M
- **Publication details:** `PENDING IMPORT`
- **Encoder design:** `PENDING IMPORT`
- **Missing-modality strategy:** `PENDING IMPORT`
- **Statistical conditioning:** `PENDING IMPORT`
- **Feature-level adaptation:** `PENDING IMPORT`
- **Sequence-level adaptation:** `PENDING IMPORT`
- **Hidden-state adaptation:** `PENDING IMPORT`
- **Explicit SSM parameter adaptation:** `PENDING IMPORT`
- **State-writing modulation:** `PENDING IMPORT`
- **Parameter count:** `PENDING IMPORT`
- **Dataset:** `PENDING IMPORT`
- **Experimental protocol:** `PENDING IMPORT`
- **Performance:** `PENDING IMPORT`
- **Relevance to MCMamba3D:** `PENDING IMPORT`
- **Evidence source:** External extraction (`NOT AVAILABLE` locally)
- **Verification status:** `PENDING IMPORT`

### 4. UniME
- **Publication details:** `PENDING IMPORT`
- **Encoder design:** `PENDING IMPORT`
- **Missing-modality strategy:** `PENDING IMPORT`
- **Statistical conditioning:** `PENDING IMPORT`
- **Feature-level adaptation:** `PENDING IMPORT`
- **Sequence-level adaptation:** `PENDING IMPORT`
- **Hidden-state adaptation:** `PENDING IMPORT`
- **Explicit SSM parameter adaptation:** `PENDING IMPORT`
- **State-writing modulation:** `PENDING IMPORT`
- **Parameter count:** `PENDING IMPORT`
- **Dataset:** `PENDING IMPORT`
- **Experimental protocol:** `PENDING IMPORT`
- **Performance:** `PENDING IMPORT`
- **Relevance to MCMamba3D:** `PENDING IMPORT`
- **Evidence source:** External extraction (`NOT AVAILABLE` locally)
- **Verification status:** `PENDING IMPORT`

### 5. IM-Fuse
- **Publication details:** `PENDING IMPORT`
- **Encoder design:** `PENDING IMPORT`
- **Missing-modality strategy:** `PENDING IMPORT`
- **Statistical conditioning:** `PENDING IMPORT`
- **Feature-level adaptation:** `PENDING IMPORT`
- **Sequence-level adaptation:** `PENDING IMPORT`
- **Hidden-state adaptation:** `PENDING IMPORT`
- **Explicit SSM parameter adaptation:** `PENDING IMPORT`
- **State-writing modulation:** `PENDING IMPORT`
- **Parameter count:** `PENDING IMPORT`
- **Dataset:** `PENDING IMPORT`
- **Experimental protocol:** `PENDING IMPORT`
- **Performance:** `PENDING IMPORT`
- **Relevance to MCMamba3D:** `PENDING IMPORT`
- **Evidence source:** External extraction (`NOT AVAILABLE` locally)
- **Verification status:** `PENDING IMPORT`

### 6. M²SegMamba
- **Publication details:** `PENDING IMPORT`
- **Encoder design:** `PENDING IMPORT`
- **Missing-modality strategy:** `PENDING IMPORT`
- **Statistical conditioning:** `PENDING IMPORT`
- **Feature-level adaptation:** `PENDING IMPORT`
- **Sequence-level adaptation:** `PENDING IMPORT`
- **Hidden-state adaptation:** `PENDING IMPORT`
- **Explicit SSM parameter adaptation:** `PENDING IMPORT`
- **State-writing modulation:** `PENDING IMPORT`
- **Parameter count:** `PENDING IMPORT`
- **Dataset:** `PENDING IMPORT`
- **Experimental protocol:** `PENDING IMPORT`
- **Performance:** `PENDING IMPORT`
- **Relevance to MCMamba3D:** `PENDING IMPORT`
- **Evidence source:** External extraction (`NOT AVAILABLE` locally)
- **Verification status:** `PENDING IMPORT`

### 7. HeMIS
- **Publication details:** `PENDING IMPORT` (canonical statistical-moment fusion baseline; full citation/numbers pending import)
- **Encoder design:** `PENDING IMPORT`
- **Missing-modality strategy:** `PENDING IMPORT`
- **Statistical conditioning:** `PENDING IMPORT`
- **Feature-level adaptation:** `PENDING IMPORT`
- **Sequence-level adaptation:** `PENDING IMPORT`
- **Hidden-state adaptation:** `PENDING IMPORT`
- **Explicit SSM parameter adaptation:** `PENDING IMPORT`
- **State-writing modulation:** `PENDING IMPORT`
- **Parameter count:** `PENDING IMPORT`
- **Dataset:** `PENDING IMPORT`
- **Experimental protocol:** `PENDING IMPORT`
- **Performance:** `PENDING IMPORT`
- **Relevance to MCMamba3D:** Foundational mean/variance aggregation motivation across arbitrary subsets (`PENDING IMPORT` for exact comparison)
- **Evidence source:** External extraction (`NOT AVAILABLE` locally)
- **Verification status:** `PENDING IMPORT`

### 8. Coupled Mamba
- **Publication details:** `PENDING IMPORT`
- **Encoder design:** `PENDING IMPORT`
- **Missing-modality strategy:** `PENDING IMPORT`
- **Statistical conditioning:** `PENDING IMPORT`
- **Feature-level adaptation:** `PENDING IMPORT`
- **Sequence-level adaptation:** `PENDING IMPORT`
- **Hidden-state adaptation:** `PENDING IMPORT`
- **Explicit SSM parameter adaptation:** `PENDING IMPORT`
- **State-writing modulation:** `PENDING IMPORT`
- **Parameter count:** `PENDING IMPORT`
- **Dataset:** `PENDING IMPORT`
- **Experimental protocol:** `PENDING IMPORT`
- **Performance:** `PENDING IMPORT`
- **Relevance to MCMamba3D:** `PENDING IMPORT`
- **Evidence source:** External extraction (`NOT AVAILABLE` locally)
- **Verification status:** `PENDING IMPORT`

### 9. PMTM
- **Publication details:** `PENDING IMPORT`
- **Encoder design:** `PENDING IMPORT`
- **Missing-modality strategy:** `PENDING IMPORT`
- **Statistical conditioning:** `PENDING IMPORT`
- **Feature-level adaptation:** `PENDING IMPORT`
- **Sequence-level adaptation:** `PENDING IMPORT`
- **Hidden-state adaptation:** `PENDING IMPORT`
- **Explicit SSM parameter adaptation:** `PENDING IMPORT`
- **State-writing modulation:** `PENDING IMPORT`
- **Parameter count:** `PENDING IMPORT`
- **Dataset:** `PENDING IMPORT`
- **Experimental protocol:** `PENDING IMPORT`
- **Performance:** `PENDING IMPORT`
- **Relevance to MCMamba3D:** `PENDING IMPORT`
- **Evidence source:** External extraction (`NOT AVAILABLE` locally)
- **Verification status:** `PENDING IMPORT`

### 10. CDMS
- **Publication details:** `PENDING IMPORT`
- **Encoder design:** `PENDING IMPORT`
- **Missing-modality strategy:** `PENDING IMPORT`
- **Statistical conditioning:** `PENDING IMPORT`
- **Feature-level adaptation:** `PENDING IMPORT`
- **Sequence-level adaptation:** `PENDING IMPORT`
- **Hidden-state adaptation:** `PENDING IMPORT`
- **Explicit SSM parameter adaptation:** `PENDING IMPORT`
- **State-writing modulation:** `PENDING IMPORT`
- **Parameter count:** `PENDING IMPORT`
- **Dataset:** `PENDING IMPORT`
- **Experimental protocol:** `PENDING IMPORT`
- **Performance:** `PENDING IMPORT`
- **Relevance to MCMamba3D:** `PENDING IMPORT`
- **Evidence source:** External extraction (`NOT AVAILABLE` locally)
- **Verification status:** `PENDING IMPORT`

### 11. MoCaf-Mamba
- **Publication details:** `PENDING IMPORT`
- **Encoder design:** `PENDING IMPORT`
- **Missing-modality strategy:** `PENDING IMPORT`
- **Statistical conditioning:** `PENDING IMPORT`
- **Feature-level adaptation:** `PENDING IMPORT`
- **Sequence-level adaptation:** `PENDING IMPORT`
- **Hidden-state adaptation:** `PENDING IMPORT`
- **Explicit SSM parameter adaptation:** `PENDING IMPORT`
- **State-writing modulation:** `PENDING IMPORT`
- **Parameter count:** `PENDING IMPORT`
- **Dataset:** `PENDING IMPORT`
- **Experimental protocol:** `PENDING IMPORT`
- **Performance:** `PENDING IMPORT`
- **Relevance to MCMamba3D:** `PENDING IMPORT`
- **Evidence source:** External extraction (`NOT AVAILABLE` locally)
- **Verification status:** `PENDING IMPORT`

### 12. Liu et al. (2026), Mamba-based brain tumor segmentation of incomplete multimodal MR images
- **Publication details:** `Liu et al. (2026)` (full bibliographic metadata `PENDING IMPORT`)
- **Encoder design:** `PENDING IMPORT`
- **Missing-modality strategy:** `PENDING IMPORT`
- **Statistical conditioning:** `PENDING IMPORT`
- **Feature-level adaptation:** `PENDING IMPORT`
- **Sequence-level adaptation:** `PENDING IMPORT`
- **Hidden-state adaptation:** `PENDING IMPORT`
- **Explicit SSM parameter adaptation:** `PENDING IMPORT`
- **State-writing modulation:** `PENDING IMPORT`
- **Parameter count:** `PENDING IMPORT`
- **Dataset:** `PENDING IMPORT`
- **Experimental protocol:** `PENDING IMPORT`
- **Performance:** `PENDING IMPORT`
- **Relevance to MCMamba3D:** `PENDING IMPORT`
- **Evidence source:** External extraction (`NOT AVAILABLE` locally)
- **Verification status:** `PENDING IMPORT`

### 13. MMAHH-Mamba
- **Publication details:** `PENDING IMPORT`
- **Encoder design:** `PENDING IMPORT`
- **Missing-modality strategy:** `PENDING IMPORT`
- **Statistical conditioning:** `PENDING IMPORT`
- **Feature-level adaptation:** `PENDING IMPORT`
- **Sequence-level adaptation:** `PENDING IMPORT`
- **Hidden-state adaptation:** `PENDING IMPORT`
- **Explicit SSM parameter adaptation:** `PENDING IMPORT`
- **State-writing modulation:** `PENDING IMPORT`
- **Parameter count:** `PENDING IMPORT`
- **Dataset:** `PENDING IMPORT`
- **Experimental protocol:** `PENDING IMPORT`
- **Performance:** `PENDING IMPORT`
- **Relevance to MCMamba3D:** `PENDING IMPORT`
- **Evidence source:** External extraction (`NOT AVAILABLE` locally)
- **Verification status:** `PENDING IMPORT`

### 14. MI²-Net
- **Publication details:** `PENDING IMPORT`
- **Encoder design:** `PENDING IMPORT`
- **Missing-modality strategy:** `PENDING IMPORT`
- **Statistical conditioning:** `PENDING IMPORT`
- **Feature-level adaptation:** `PENDING IMPORT`
- **Sequence-level adaptation:** `PENDING IMPORT`
- **Hidden-state adaptation:** `PENDING IMPORT`
- **Explicit SSM parameter adaptation:** `PENDING IMPORT`
- **State-writing modulation:** `PENDING IMPORT`
- **Parameter count:** `PENDING IMPORT`
- **Dataset:** `PENDING IMPORT`
- **Experimental protocol:** `PENDING IMPORT`
- **Performance:** `PENDING IMPORT`
- **Relevance to MCMamba3D:** `PENDING IMPORT`
- **Evidence source:** External extraction (`NOT AVAILABLE` locally)
- **Verification status:** `PENDING IMPORT`

### 15. MCU-Net
- **Publication details:** `PENDING FULL-TEXT ACCESS`
- **Encoder design:** `PENDING FULL-TEXT ACCESS`
- **Missing-modality strategy:** `PENDING FULL-TEXT ACCESS`
- **Statistical conditioning:** `PENDING FULL-TEXT ACCESS`
- **Feature-level adaptation:** `PENDING FULL-TEXT ACCESS`
- **Sequence-level adaptation:** `PENDING FULL-TEXT ACCESS`
- **Hidden-state adaptation:** `PENDING FULL-TEXT ACCESS`
- **Explicit SSM parameter adaptation:** `PENDING FULL-TEXT ACCESS`
- **State-writing modulation:** `PENDING FULL-TEXT ACCESS`
- **Parameter count:** `PENDING FULL-TEXT ACCESS`
- **Dataset:** `PENDING FULL-TEXT ACCESS`
- **Experimental protocol:** `PENDING FULL-TEXT ACCESS`
- **Performance:** `PENDING FULL-TEXT ACCESS`
- **Relevance to MCMamba3D:** `PENDING FULL-TEXT ACCESS`
- **Evidence source:** `NOT AVAILABLE`
- **Verification status:** `PENDING FULL-TEXT ACCESS`

### 16. HST-Mamba
- **Publication details:** `PENDING FULL-TEXT ACCESS`
- **Encoder design:** `PENDING FULL-TEXT ACCESS`
- **Missing-modality strategy:** `PENDING FULL-TEXT ACCESS`
- **Statistical conditioning:** `PENDING FULL-TEXT ACCESS`
- **Feature-level adaptation:** `PENDING FULL-TEXT ACCESS`
- **Sequence-level adaptation:** `PENDING FULL-TEXT ACCESS`
- **Hidden-state adaptation:** `PENDING FULL-TEXT ACCESS`
- **Explicit SSM parameter adaptation:** `PENDING FULL-TEXT ACCESS`
- **State-writing modulation:** `PENDING FULL-TEXT ACCESS`
- **Parameter count:** `PENDING FULL-TEXT ACCESS`
- **Dataset:** `PENDING FULL-TEXT ACCESS`
- **Experimental protocol:** `PENDING FULL-TEXT ACCESS`
- **Performance:** `PENDING FULL-TEXT ACCESS`
- **Relevance to MCMamba3D:** `PENDING FULL-TEXT ACCESS`
- **Evidence source:** `NOT AVAILABLE`
- **Verification status:** `PENDING FULL-TEXT ACCESS`

### 17. MCMamba3D (v1.0 — This Project)
- **Publication details:** Unpublished internal research baseline (`MCMamba3D v1.0`, branch `main` snapshot `archive/pre-v1.1-snapshot`)
- **Encoder design:** 4-stage shared 3D ResConv U-Net (`[24, 48, 96, 192]`) interleaved with 7 `ModalityConditionedS6Block3D` blocks (`d_state=8`)
- **Missing-modality strategy:** Zero-masked 4-channel input + random uniform sampling from 15 non-empty subsets during training + explicit `mod_net` conditioning inside S6 blocks
- **Statistical conditioning:** `compute_modality_context` computes empirical voxel-wise inter-modality variance `var_avail` (clamped at 100.0; collapses to 0 when `|V|=1`) concatenated with spatial availability `v` (`5` channels)
- **Feature-level adaptation:** None outside `mod_net` inside S6 blocks (CNN `stem`/`down`/`dec` weights are unconditioned)
- **Sequence-level adaptation:** 3-axis bidirectional S6 scanning (`D, H, W`, 6 passes per block) averaged `/ 3.0`
- **Hidden-state adaptation:** Indirectly governed by modulated $\Delta_t$ and $g_t$ in $h_t = a_t h_{t-1} + b_t$
- **Explicit SSM parameter adaptation:** Additive pre-softplus $\Delta_t = \mathrm{clamp}(\mathrm{softplus}(W_\Delta u_t + b_\Delta + d^{\text{mod}}_t), 10^{-4}, 1.0)$
- **State-writing modulation:** Channel-wise input/state-writing gate $g_t = 1 + \tanh(b^{\text{mod}}_t)$ applied to $u_t$ inside $b_t = \Delta_t B_t (u_t \odot g_t)$
- **Parameter count:** `3,591,276` total (`64,128` in `mod_net`, **VERIFIED** locally)
- **Dataset:** BraTS 2023 GLI (preliminary `989` total: `692` train / `98` val / `199` test; `UNVERIFIED` locally)
- **Experimental protocol:** `96^3` patches, `bfloat16` (Epoch 16–33 after `fp16` Epoch 1–15), AdamW `lr=2e-4`, `AnatomyCoupledTopologyLoss`, evaluated on `split="val"` (`N=98`, bbox-cropped `overlap=0.0` for 15-subset & HD95)
- **Performance (Preliminary `val` Epoch 33):** All-15 Mean Dice `72.88%`, Full `85.94%`, 1-Mod `59.92%`, 2-Mod `73.87%`, 3-Mod `81.10%`, Worst (`T1`) `45.82%`
- **Relevance to MCMamba3D:** Baseline architecture preserved before v1.1 controlled ablations (`E00`–`E12`, `L00`–`L04`, `S01`–`S03`)
- **Evidence source:** Local repository source (`models/*.py`, `train.py`, `scripts/*.py`, `results/mcmamba3d_base/*.csv`)
- **Verification status:** Source & parameter counts **VERIFIED**; baseline metrics **PRELIMINARY (`val` only, checkpoint provenance `UNVERIFIED` locally)**

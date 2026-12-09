# MCMamba3D — Dataset Protocol

> [!IMPORTANT]
> **Physical Dataset Availability:** Neither the raw BraTS 2023 NIfTI dataset (`D:\USER2\backups\BraTS2023_raw`) nor the preprocessed `.npz` cohort and `splits.json` (`C:\USER2\datasets\BraTS2023_proc`) exist on this MacBook. Physical dataset verification is **`PENDING LAB ACCESS`** on the Windows workstation.

---

## 1. Dataset Source & Naming Convention

- **Source Cohort:** BraTS 2023 Adult Glioma (`BraTS-GLI-*`), as matched in [data/preprocess_brats23.py#L105](../data/preprocess_brats23.py#L105).
- **Case Identification:** Directory path component starting with `"BraTS-GLI-"` (`gli_parts[-1]`).
- **Supported Filename Suffixes** ([preprocess_brats23.py#L15-L21](../data/preprocess_brats23.py#L15-L21)):
  - `t1c`: `-t1c`, `-t1ce`, `_t1c`, `_t1ce` (`.nii` / `.nii.gz`)
  - `flair`: `-t2f`, `-flair`, `_t2f`, `_flair` (`.nii` / `.nii.gz`)
  - `t1`: `-t1n`, `-t1`, `_t1n`, `_t1` (`.nii` / `.nii.gz`)
  - `t2`: `-t2w`, `-t2`, `_t2w`, `_t2` (`.nii` / `.nii.gz`)
  - `seg`: `-seg`, `_seg` (`.nii` / `.nii.gz`)

---

## 2. Modality Ordering & Label Mapping

- **Channel Ordering (`MOD_ORDER`):** `[T1, T1ce, T2, FLAIR]` (indices `0, 1, 2, 3`) ([preprocess_brats23.py#L13,L68](../data/preprocess_brats23.py#L13); [dataset.py#L16](../data/dataset.py#L16)).
- **Raw-to-Target Label Mapping:**
  - `seg[seg == 4] = 3` ([preprocess_brats23.py#L71](../data/preprocess_brats23.py#L71))
  - Stored voxel labels: `{0: Background, 1: Necrotic/Non-Enhancing Core (NCR), 2: Peritumoral Edematous/Infiltrated Tissue (SNFH/ED), 3: Enhancing Tumor (ET)}`.
- **Nested Evaluation/Supervision Regions** ([topology_loss.py#L6-L14](../losses/topology_loss.py#L6-L14)):
  - `WT` (Whole Tumor): `label > 0` (`1 | 2 | 3`)
  - `TC` (Tumor Core): `(label == 1) | (label == 3)`
  - `ET` (Enhancing Tumor): `label == 3`

---

## 3. Preprocessing & Normalization (`preprocess_brats23.py`)

1. **Volume Loading:** `nib.load(p).get_fdata(dtype=np.float32)` per modality; `nib.load(seg_path).dataobj` as `uint8`.
2. **Cropping & Padding (`crop_and_pad`, `margin=4`, `MIN_SHAPE=(96,96,96)`):**
   - Computes `brain_mask = np.any(imgs > 0, axis=0)` across all 4 modalities, crops to `[min - 4, max + 5]` clamped to volume bounds, and symmetrically zero-pads any dimension $< 96$ ([preprocess_brats23.py#L28-L57](../data/preprocess_brats23.py#L28-L57)).
3. **Z-Score Normalization:**
   - Uses shared `nonzero_mask = np.any(imgs > 0, axis=0)`.
   - Per channel `c in 0..3`: computes `mean` and `std + 1e-8` over `imgs[c][nonzero_mask]`, standardizes `nonzero_mask` voxels, and sets `~nonzero_mask` to `0.0` ([preprocess_brats23.py#L76-L85](../data/preprocess_brats23.py#L76-L85)).
   - *Audited Caveat (KI-04):* Both `brain_mask` and `nonzero_mask` use the 4-modality union `np.any(imgs > 0, axis=0)` rather than per-modality support.
4. **Serialization:** Uncompressed `.npz` (`image` as `float16`, `label` as `uint8`) ([preprocess_brats23.py#L87-L92](../data/preprocess_brats23.py#L87-L92)).

---

## 4. Training Patch Sampling & Modality Dropout (`dataset.py`)

- **Patch Size:** `96 × 96 × 96` ([train.py#L145](../train.py#L145)).
- **Crop Strategy (`_random_crop`, [dataset.py#L39-L57](../data/dataset.py#L39-L57)):**
  - With probability `0.75` (if `np.any(seg > 0)`), samples a random foreground voxel `(cz, cy, cx)` and jitters the crop center by `randint(-12, 12)` per axis, clamped to `[0, dim - 96]`.
  - Otherwise (`0.25` or empty label), samples a uniform random `96^3` crop.
- **Spatial Augmentation:** Independent 50% random flip along each of axes D, H, W during `split="train"` ([dataset.py#L67-L70](../data/dataset.py#L67-L70)).
- **Modality Dropout:** Uniform random draw from `ALL_SUBSETS` (`15` non-empty subsets of `[T1, T1ce, T2, FLAIR]`) during training unless `fixed_mask` is specified ([dataset.py#L10-L12,L73](../data/dataset.py#L10-L12)), applied as `torch.from_numpy(img) * v[:, None, None, None]`.

---

## 5. Cohort Splits & Verification Status

| Property | Preliminary Value | Verification Status |
|---|---|---|
| Total complete cases | `989` | `UNVERIFIED` locally (`splits.json` missing); `PENDING LAB ACCESS` |
| Split rule | `sorted(success_ids)` → `random.Random(42).shuffle` → `70% / 10% / 20%` | **VERIFIED in code** ([preprocess_brats23.py#L159-L171](../data/preprocess_brats23.py#L159-L171)) |
| Train / Val / Test counts | `692` / `98` / `199` | `98` val **ATTESTED** in [hd95_qualitative_log_ep33.tex#L26](../reports/hd95_qualitative/hd95_qualitative_log_ep33.tex#L26); `692` & `199` consistent with `int(0.7*989)=692, int(0.1*989)=98, 989-790=199`, physical `splits.json` `PENDING LAB ACCESS` |
| Duplicate IDs check | `PENDING LAB ACCESS` | Requires `splits.json` |
| Cross-split overlap check | `PENDING LAB ACCESS` | Requires `splits.json` |
| Subject-prefix overlap check | `PENDING LAB ACCESS` | Requires `splits.json` (important for longitudinal/multi-timepoint BraTS IDs if present) |
| Deterministic split reconstruction | `PENDING LAB ACCESS` | Requires raw case list + `splits.json` |
| `splits.json` SHA-256 checksum | `NOT AVAILABLE` | `PENDING LAB ACCESS` |

---

## 6. Unresolved Cohort Size Discrepancy (989 vs. 1,251 Cases)

Some BraTS 2023 GLI literature reports **1,251** training cases (historically matching the BraTS 2021/2023 adult glioma training release), whereas our preliminary cohort manifest reports **989** cases (`692 + 98 + 199`).

- **Current Status:** **UNRESOLVED.** We do **not** assume whether the 262-case difference stems from:
  1. Subset/partial archive present in `D:\USER2\backups\BraTS2023_raw`,
  2. Cases filtered out by `index_dataset` (e.g., missing `seg` or modality suffix mismatch in `MOD_RULES`, or non-`BraTS-GLI-` folder naming),
  3. Failed cases during `process_case`, or
  4. Another BraTS release variant.
- **Required Action (Day 02 / Next Lab Session):** Inspect `D:\USER2\backups\BraTS2023_raw` and `C:\USER2\datasets\BraTS2023_proc\splits.json` directly using the Day 02 dataset audit script (`scripts/audit_dataset.py`) to count raw folders, incomplete cases, non-matching paths, and `.npz` files.

---

## 7. Automated Read-Only Dataset Auditor (Day 02 Tooling)

- **Auditor Script:** [scripts/audit_dataset.py](../scripts/audit_dataset.py) (modes: `manifest`, `quick`, `full`; strictly read-only on dataset paths; supports `nibabel` primary backend and pure-Python NIfTI-1 `struct`/`gzip` fallback when `nibabel` is absent locally).
- **Synthetic Test Suite:** [tests/test_dataset_audit.py](../tests/test_dataset_audit.py) (`23` `unittest` cases covering split integrity, subject-prefix overlap, NIfTI affine/spacing mismatches, NPZ schema/NaN/label checks, empty-ET handling, reconciliation, report generation, and read-only invariance).
- **Lab Execution Protocol:** [LAB_SESSION_01.md](LAB_SESSION_01.md).
- **Important Verification Boundary:** Passing synthetic unit tests verifies the **auditor code logic** only; physical BraTS 2023 dataset integrity (`splits.json`, `989` vs `1,251` cases, NIfTI geometry, and `.npz` arrays) remains **`PENDING LAB ACCESS`** until executed on the Windows lab workstation.

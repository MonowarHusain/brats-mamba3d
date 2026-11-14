import os
import json
import glob
import random
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import nibabel as nib
from tqdm import tqdm

RAW_DIR = r"D:\USER2\backups\BraTS2023_raw"
OUT_DIR = r"C:\USER2\datasets\BraTS2023_proc"
MOD_SUFFIXES = ["_brain_t1.nii", "_brain_t1ce.nii", "_brain_t2.nii", "_brain_flair.nii"]
MIN_SHAPE = (96, 96, 96)


def crop_and_pad(imgs: np.ndarray, seg: np.ndarray, margin: int = 4):
    """Crops to non-zero brain bounding box and pads if any dim < MIN_SHAPE."""
    brain_mask = np.any(imgs > 0, axis=0)
    coords = np.argwhere(brain_mask)
    if coords.size == 0:
        return imgs, seg

    z_min, y_min, x_min = np.maximum(coords.min(axis=0) - margin, 0)
    z_max, y_max, x_max = np.minimum(coords.max(axis=0) + margin + 1, seg.shape)

    imgs = imgs[:, z_min:z_max, y_min:y_max, x_min:x_max]
    seg = seg[z_min:z_max, y_min:y_max, x_min:x_max]

    pad_width = []
    for dim_idx in range(3):
        curr = seg.shape[dim_idx]
        target = MIN_SHAPE[dim_idx]
        if curr < target:
            diff = target - curr
            pad_before = diff // 2
            pad_after = diff - pad_before
            pad_width.append((pad_before, pad_after))
        else:
            pad_width.append((0, 0))

    if any(p != (0, 0) for p in pad_width):
        imgs = np.pad(imgs, [(0, 0)] + pad_width, mode="constant", constant_values=0)
        seg = np.pad(seg, pad_width, mode="constant", constant_values=0)

    return imgs, seg


def get_patient_root(seg_path: str, case_id: str) -> str:
    """Climbs from seg_path up to the BraTS-GLI-XXXXX-XXX patient folder."""
    curr = os.path.dirname(seg_path)
    while os.path.basename(curr) != case_id and os.path.dirname(curr) != curr:
        curr = os.path.dirname(curr)
    return curr


def process_case(task: tuple[str, str]):
    case_id, seg_path = task
    patient_dir = get_patient_root(seg_path, case_id)
    out_path = os.path.join(OUT_DIR, f"{case_id}.npz")
    if os.path.exists(out_path):
        return case_id, True

    try:
        vols = []
        for suffix in MOD_SUFFIXES:
            matches = [
                p for p in glob.glob(os.path.join(patient_dir, "**", f"*{suffix}"), recursive=True)
                if os.path.isfile(p)
            ]
            if len(matches) != 1:
                raise FileNotFoundError(f"Expected 1 file for *{suffix} in {patient_dir}, found {len(matches)}")
            arr = nib.load(matches[0]).get_fdata(dtype=np.float32)
            vols.append(arr)
        imgs = np.stack(vols, axis=0)  # (4, D, H, W) in [T1, T1ce, T2, FLAIR] order

        seg = np.asarray(nib.load(seg_path).dataobj, dtype=np.uint8)
        seg[seg == 4] = 3  # Enforce BraTS 2023 labels: {0: BG, 1: NCR, 2: SNFH, 3: ET}

        imgs, seg = crop_and_pad(imgs, seg, margin=4)

        # Non-zero Z-score normalization per modality
        nonzero_mask = np.any(imgs > 0, axis=0)
        for c in range(4):
            mod_data = imgs[c]
            vals = mod_data[nonzero_mask]
            if vals.size > 0:
                mean = vals.mean()
                std = vals.std() + 1e-8
                mod_data[nonzero_mask] = (vals - mean) / std
            mod_data[~nonzero_mask] = 0.0
            imgs[c] = mod_data

        np.savez_compressed(
            out_path,
            image=imgs.astype(np.float16),
            label=seg.astype(np.uint8),
        )
        return case_id, True
    except Exception as e:
        return f"{case_id} ({e})", False


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    seg_files = sorted(
        p for p in glob.glob(os.path.join(RAW_DIR, "**", "*-seg.nii"), recursive=True)
        if os.path.isfile(p)
    )

    seen = set()
    tasks = []
    for sp in seg_files:
        case_id = os.path.basename(sp).replace("-seg.nii", "")
        if case_id not in seen:
            seen.add(case_id)
            tasks.append((case_id, sp))

    print(f"Found {len(tasks)} unique labeled BraTS 2023 cases.")
    if not tasks:
        return

    success_ids = []
    failed = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for cid, ok in tqdm(ex.map(process_case, tasks), total=len(tasks)):
            if ok:
                success_ids.append(cid)
            else:
                failed.append(cid)

    print(f"Processed: {len(success_ids)} | Failed: {len(failed)}")
    if failed:
        print("Failed samples:", failed[:10])

    # Deterministic 70 / 10 / 20 patient-level split
    rng = random.Random(42)
    success_ids = sorted(success_ids)
    rng.shuffle(success_ids)

    n = len(success_ids)
    n_train = int(0.70 * n)
    n_val = int(0.10 * n)

    splits = {
        "train": success_ids[:n_train],
        "val": success_ids[n_train : n_train + n_val],
        "test": success_ids[n_train + n_val :],
    }
    split_file = os.path.join(OUT_DIR, "splits.json")
    with open(split_file, "w") as f:
        json.dump(splits, f, indent=2)
    print(f"Saved splits to {split_file}: Train={len(splits['train'])}, Val={len(splits['val'])}, Test={len(splits['test'])}")


if __name__ == "__main__":
    main()
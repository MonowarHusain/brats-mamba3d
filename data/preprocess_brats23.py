import os
import json
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import nibabel as nib
from tqdm import tqdm

RAW_DIR = r"D:\USER2\backups\BraTS2023_raw"
OUT_DIR = r"C:\USER2\datasets\BraTS2023_proc"

MOD_ORDER = ["t1", "t1c", "t2", "flair"]
# Checked in priority order so t1c/t1ce and t2f/flair match before t1/t2
MOD_RULES = [
    ("t1c", ("-t1c.nii", "-t1c.nii.gz", "-t1ce.nii", "-t1ce.nii.gz", "_t1c.nii", "_t1c.nii.gz", "_t1ce.nii", "_t1ce.nii.gz")),
    ("flair", ("-t2f.nii", "-t2f.nii.gz", "-flair.nii", "-flair.nii.gz", "_t2f.nii", "_t2f.nii.gz", "_flair.nii", "_flair.nii.gz")),
    ("t1", ("-t1n.nii", "-t1n.nii.gz", "-t1.nii", "-t1.nii.gz", "_t1n.nii", "_t1n.nii.gz", "_t1.nii", "_t1.nii.gz")),
    ("t2", ("-t2w.nii", "-t2w.nii.gz", "-t2.nii", "-t2.nii.gz", "_t2w.nii", "_t2w.nii.gz", "_t2.nii", "_t2.nii.gz")),
]
SEG_ALIASES = ("-seg.nii", "-seg.nii.gz", "_seg.nii", "_seg.nii.gz")

MIN_SHAPE = (96, 96, 96)
NUM_WORKERS = 6           # Optimal for reading from spinning HDD (D:\) without seek thrashing
USE_COMPRESSION = False   # False = 3-4x faster (~38GB SSD)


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


def process_case(task: tuple[str, list[str], str]):
    case_id, mod_paths, seg_path = task
    out_path = os.path.join(OUT_DIR, f"{case_id}.npz")
    if os.path.exists(out_path):
        return case_id, True

    try:
        vols = [nib.load(p).get_fdata(dtype=np.float32) for p in mod_paths]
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

        save_fn = np.savez_compressed if USE_COMPRESSION else np.savez
        save_fn(
            out_path,
            image=imgs.astype(np.float16),
            label=seg.astype(np.uint8),
        )
        return case_id, True
    except Exception as e:
        return f"{case_id} ({e})", False


def index_dataset(raw_dir: str):
    """Single-pass os.walk over HDD supporting all BraTS filename conventions."""
    case_map = defaultdict(dict)
    for root, _, files in os.walk(raw_dir):
        if not files:
            continue
        parts = os.path.normpath(root).split(os.sep)
        gli_parts = [p for p in parts if p.startswith("BraTS-GLI-")]
        if not gli_parts:
            continue
        case_id = gli_parts[-1]

        for fname in files:
            flow = fname.lower()
            if flow.endswith(SEG_ALIASES):
                case_map[case_id]["seg"] = os.path.join(root, fname)
                continue
            for mod_key, suffixes in MOD_RULES:
                if flow.endswith(suffixes):
                    case_map[case_id][mod_key] = os.path.join(root, fname)
                    break

    tasks = []
    incomplete = []
    for cid in sorted(case_map.keys()):
        entry = case_map[cid]
        if "seg" in entry and all(k in entry for k in MOD_ORDER):
            mod_paths = [entry[k] for k in MOD_ORDER]
            tasks.append((cid, mod_paths, entry["seg"]))
        elif "seg" in entry:
            incomplete.append((cid, list(entry.keys())))

    if incomplete:
        print(f"Warning: {len(incomplete)} cases have seg but missing modalities. Sample: {incomplete[:3]}")
    return tasks


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Indexing BraTS 2023 files in a single pass...")
    tasks = index_dataset(RAW_DIR)
    print(f"Found {len(tasks)} complete labeled BraTS 2023 cases. Launching {NUM_WORKERS} workers...")
    if not tasks:
        return

    success_ids = []
    failed = []
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as ex:
        futures = [ex.submit(process_case, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), smoothing=0.1):
            cid, ok = fut.result()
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
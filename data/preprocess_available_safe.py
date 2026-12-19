"""Full-grid BraTS preprocessing for the frozen train and validation cohort."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile

import nibabel as nib
import numpy as np

PROTOCOL = "available_safe_v1"
SHA256 = "17c16442d50be7c646100e8419484c0368d0ba9cd9dc7a7e78f615960b4fe8a6"
COUNTS = {"train": 692, "val": 98, "test": 199}
ORDER = ("T1", "T1ce", "T2", "FLAIR")
ALIASES = (("t1", "t1n"), ("t1c", "t1ce"), ("t2", "t2w"), ("flair", "t2f"), ("seg",))


def frozen(data):
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Frozen splits.json SHA-256 mismatch")
    splits = json.loads(data)
    seen = set()
    if splits.keys() != COUNTS.keys():
        raise ValueError("Wrong partitions")
    for part, count in COUNTS.items():
        ids = splits[part]
        if not isinstance(ids, list) or len(ids) != count:
            raise ValueError(f"Wrong partition size: {part}")
        for cid in ids:
            if not re.fullmatch(r"BraTS-GLI-[0-9]{5}-[0-9]{3}", cid) or cid in seen:
                raise ValueError("Unsafe or duplicate case ID")
            seen.add(cid)
    return splits


def normalize(x):
    if x.ndim != 3 or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError("Expected finite real 3D MRI")
    mask = x != 0
    values = x[mask].astype(np.float64)
    if not values.size:
        raise ValueError("Empty foreground")
    if values.min() == values.max():
        raise ValueError("Constant foreground")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        mean, std = values.mean(), values.std()
        if not np.isfinite([mean, std]).all() or std <= 0:
            raise ValueError("Degenerate foreground")
        result = np.zeros(x.shape, np.float16)
        result[mask] = (values - mean) / std
    return result, dict(mean=float(mean), std=float(std), count=int(values.size))


def labels(x):
    if x.ndim != 3 or x.dtype.kind not in "iuf" or not np.isin(x, [0, 1, 2, 3, 4]).all():
        raise ValueError("Invalid segmentation")
    return np.where(x == 4, 3, x).astype(np.uint8)


def inventory(root, cid):
    folder = root / cid
    if folder.resolve(strict=True) != folder:
        raise ValueError("Redirected case directory")
    files = list(folder.iterdir())
    paths = []
    for aliases in ALIASES:
        names = {f"{cid}{sep}{tag}.nii{ext}".lower()
                 for sep in "-_" for tag in aliases for ext in ("", ".gz")}
        matches = [p for p in files if p.name.lower() in names]
        if len(matches) != 1:
            raise ValueError(f"Expected one {aliases[0]} file")
        path = matches[0]
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError("Invalid input path")
        paths.append(path)
    return paths


def close(a, b):
    return np.allclose(a, b, atol=1e-4, rtol=0)


def headers(paths):
    volumes = []
    for path in paths:
        v = nib.load(path)
        if not isinstance(v, (nib.Nifti1Image, nib.Nifti2Image)) or len(v.shape) != 3 or min(v.shape) <= 0:
            raise ValueError("Expected 3D NIfTI")
        a = v.affine
        spacing = np.asarray(v.header.get_zooms(), dtype=float)
        unit = v.header.get_xyzt_units()[0]
        q, s = v.get_qform(coded=True)[0], v.get_sform(coded=True)[0]
        if (v.get_data_dtype().kind not in "iuf" or not np.isfinite(a).all()
                or not np.isfinite(spacing).all() or np.any(spacing <= 0)
                or np.linalg.matrix_rank(a[:3, :3]) != 3
                or not close(nib.affines.voxel_sizes(a), spacing)
                or (q is None and s is None)
                or (q is not None and s is not None and not close(q, s))):
            raise ValueError("Invalid NIfTI geometry or dtype")
        if not volumes:
            geometry = dict(shape=list(map(int, v.shape)), affine=a.tolist(),
                            spacing=spacing.tolist(), unit=unit)
        elif (v.shape != volumes[0].shape or not close(a, geometry["affine"])
              or not close(spacing, geometry["spacing"]) or unit != geometry["unit"]):
            raise ValueError("Grid mismatch")
        volumes.append(v)
    return volumes, geometry


def atomic(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(tmp, path)
        finally:
            f.close()
            tmp.unlink(missing_ok=True)


def convert(paths, dest, part, expected):
    volumes, geometry = headers(paths)
    if geometry != expected:
        raise ValueError("Geometry changed after inventory")
    label = labels(np.asarray(volumes[-1].dataobj))
    image = np.empty((4, *label.shape), np.float16)
    stats = {}
    for i, name in enumerate(ORDER):
        image[i], stats[name] = normalize(np.asarray(volumes[i].dataobj))
    provenance = dict(protocol=PROTOCOL, manifest_sha256=SHA256, partition=part,
                      order=ORDER, geometry=geometry, foreground=stats,
                      sources=[p.name for p in paths], label_map={"4": 3})
    atomic(dest, lambda f: np.savez_compressed(
        f, image=image, label=label, metadata=json.dumps(provenance, allow_nan=False)))


def run(raw, manifest, out, dry_run=False, limit=None):
    if out.is_symlink() or out.exists() or (limit is not None and limit < 1):
        raise ValueError("Require a new output directory and positive pilot limit")
    raw, manifest, out = raw.resolve(strict=True), manifest.resolve(strict=True), out.resolve()
    if not out.parent.is_dir() or any(p == out or p in out.parents for p in (raw, manifest.parent)):
        raise ValueError("Use an existing parent outside raw and historical processed roots")
    data = manifest.read_bytes()
    splits = frozen(data)
    counts = dict.fromkeys(COUNTS, 0)
    failures = []
    report = dict(protocol=PROTOCOL, manifest_sha256=SHA256, dry_run=dry_run,
                  pilot_limit=limit, expected=COUNTS, materialized=counts,
                  training_ready=False, failures=failures, status="inventory")
    jobs = []
    required = 2**30
    for part in ("train", "val"):
        for index, cid in enumerate(splits[part][:limit], 1):
            if index % 50 == 0:
                print(f"Checking {part} case {index}", flush=True)
            try:
                paths = inventory(raw, cid)
                _, geometry = headers(paths)
                required += 10 * math.prod(geometry["shape"]) + 65536
                jobs.append((part, cid, paths, geometry))
            except Exception as exc:
                failures.append(dict(case=cid, stage="inventory", error=str(exc)))
    free = shutil.disk_usage(out.parent).free
    report.update(inventoried=len(jobs), required_bytes=required, free_bytes=free)
    print(f"Inventory: {len(jobs)} valid, {len(failures)} failed, need {required}, free {free} bytes")
    if free < required:
        failures.append(dict(stage="disk", error="Insufficient free space"))
    if failures or dry_run:
        report["status"] = "blocked" if failures else "dry_run"
        return report

    def save():
        atomic(out / "run.json", lambda f: f.write(json.dumps(report, indent=2).encode()))

    out.mkdir()
    report["status"] = "incomplete"
    save()
    atomic(out / "splits.json", lambda f: f.write(data))
    for i, (part, cid, paths, geometry) in enumerate(jobs, 1):
        try:
            convert(paths, out / f"{cid}.npz", part, geometry)
            counts[part] += 1
        except Exception as exc:
            failures.append(dict(case=cid, stage="convert", error=str(exc)))
        save()
        print(f"{i}/{len(jobs)} {part} | failures {len(failures)}", flush=True)
    if not failures:
        report["training_ready"] = limit is None and all(counts[k] == COUNTS[k] for k in ("train", "val"))
        report["status"] = "complete" if report["training_ready"] else "pilot"
    save()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "manifest", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, help="First N cases per train/val partition")
    try:
        report = run(**vars(parser.parse_args()))
    except Exception as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return int(bool(report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())

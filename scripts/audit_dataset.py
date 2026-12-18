#!/usr/bin/env python3
"""
Read-only dataset integrity auditor for BraTS 2023 GLI (MCMamba3D).

Audits split manifests, raw NIfTI inventory/geometry/content, processed NPZ
integrity, cohort reconciliation, and optional duplicate content without
modifying any dataset, split, or checkpoint files.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import gzip
import hashlib
import json
import os
import random
import re
import struct
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

try:
    import nibabel as nib  # type: ignore

    HAS_NIBABEL = True
except ImportError:
    nib = None
    HAS_NIBABEL = False


MOD_ORDER = ["t1", "t1c", "t2", "flair"]
MOD_RULES = [
    ("t1c", ("-t1c.nii", "-t1c.nii.gz", "-t1ce.nii", "-t1ce.nii.gz", "_t1c.nii", "_t1c.nii.gz", "_t1ce.nii", "_t1ce.nii.gz")),
    ("flair", ("-t2f.nii", "-t2f.nii.gz", "-flair.nii", "-flair.nii.gz", "_t2f.nii", "_t2f.nii.gz", "_flair.nii", "_flair.nii.gz")),
    ("t1", ("-t1n.nii", "-t1n.nii.gz", "-t1.nii", "-t1.nii.gz", "_t1n.nii", "_t1n.nii.gz", "_t1.nii", "_t1.nii.gz")),
    ("t2", ("-t2w.nii", "-t2w.nii.gz", "-t2.nii", "-t2.nii.gz", "_t2w.nii", "_t2w.nii.gz", "_t2.nii", "_t2.nii.gz")),
]
SEG_ALIASES = ("-seg.nii", "-seg.nii.gz", "_seg.nii", "_seg.nii.gz")
ALL_RAW_KEYS = MOD_ORDER + ["seg"]

CASE_ID_REGEX = re.compile(r"^BraTS-GLI-\d{5}-\d{3}$")
CASE_ID_LOOSE_REGEX = re.compile(r"^BraTS-GLI-[A-Za-z0-9]+-\d+$")

EXPECTED_RAW_LABELS = {0, 1, 2, 3, 4}
EXPECTED_PROCESSED_LABELS = {0, 1, 2, 3}
MIN_PATCH_SHAPE = (96, 96, 96)

STATUS_PASS = "PASS"
STATUS_WARNING = "WARNING"
STATUS_FAIL = "FAIL"
STATUS_SKIPPED = "SKIPPED"
STATUS_NOT_VERIFIED = "NOT VERIFIED"

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_AUDIT_FAIL = 2

_NIFTI1_DTYPES = {
    2: ("u1", 1),
    4: ("i2", 2),
    8: ("i4", 4),
    16: ("f4", 4),
    64: ("f8", 8),
    256: ("i1", 1),
    512: ("u2", 2),
    768: ("u4", 4),
}


class AuditLogger:
    """Collects timestamped audit log lines for console and audit_log.txt."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def log(self, level: str, message: str) -> None:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] [{level}] {message}"
        self.lines.append(line)

    def write(self, path: Path) -> None:
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def get_git_commit(repo_root: Path) -> str:
    """Returns current HEAD commit hash or 'UNKNOWN' if unavailable."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "UNKNOWN"


def sha256_file(path: Path) -> str:
    """Computes streaming SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_subject_prefix(case_id: str) -> str:
    """Removes trailing session suffix (e.g., '-000') to identify subject prefix."""
    m = re.match(r"^(BraTS-GLI-\d+)-\d+$", case_id)
    if m:
        return m.group(1)
    if "-" in case_id:
        head, tail = case_id.rsplit("-", 1)
        if tail.isdigit():
            return head
    return case_id


def is_valid_case_name(case_id: str) -> bool:
    """Checks strict BraTS-GLI-XXXXX-XXX naming pattern without path separators."""
    if not isinstance(case_id, str) or not case_id:
        return False
    if "/" in case_id or "\\" in case_id or ".." in case_id:
        return False
    return bool(CASE_ID_REGEX.match(case_id))


def deterministic_split_ids(case_ids: list[str], seed: int = 42) -> dict[str, list[str]]:
    """Reproduces the exact 70/10/20 split algorithm from data/preprocess_brats23.py."""
    rng = random.Random(seed)
    ordered = sorted(case_ids)
    rng.shuffle(ordered)
    n = len(ordered)
    n_train = int(0.70 * n)
    n_val = int(0.10 * n)
    return {
        "train": ordered[:n_train],
        "val": ordered[n_train : n_train + n_val],
        "test": ordered[n_train + n_val :],
    }


def affine_to_axcodes(affine: np.ndarray) -> tuple[str, str, str]:
    """Derives RAS+ orientation axis codes from a 4x4 affine matrix."""
    rot = affine[:3, :3]
    pos_labels = ("R", "A", "S")
    neg_labels = ("L", "P", "I")
    codes = []
    for col in range(3):
        vec = rot[:, col]
        idx = int(np.argmax(np.abs(vec)))
        codes.append(pos_labels[idx] if vec[idx] >= 0 else neg_labels[idx])
    return (codes[0], codes[1], codes[2])


def _quat_to_rotmat(qb: float, qc: float, qd: float) -> np.ndarray:
    """Converts NIfTI quaternion (b, c, d) into a 3x3 rotation matrix."""
    qa_sq = max(0.0, 1.0 - (qb * qb + qc * qc + qd * qd))
    qa = float(np.sqrt(qa_sq))
    return np.array(
        [
            [qa * qa + qb * qb - qc * qc - qd * qd, 2 * (qb * qc - qa * qd), 2 * (qb * qd + qa * qc)],
            [2 * (qb * qc + qa * qd), qa * qa + qc * qc - qb * qb - qd * qd, 2 * (qc * qd - qa * qb)],
            [2 * (qb * qd - qa * qc), 2 * (qc * qd + qa * qb), qa * qa + qd * qd - qb * qb - qc * qc],
        ],
        dtype=np.float64,
    )


def _read_nifti1_stdlib(path: Path, load_data: bool) -> dict[str, Any]:
    """
    Pure-stdlib + NumPy NIfTI-1 reader used when nibabel is unavailable.
    Supports uncompressed .nii and gzip-compressed .nii.gz NIfTI-1 (348-byte header).
    """
    opener = gzip.open if path.name.lower().endswith(".nii.gz") else open
    with opener(path, "rb") as f:
        hdr = f.read(348)
        if len(hdr) < 348:
            raise ValueError(f"Truncated NIfTI header ({len(hdr)} bytes)")

        le_size = struct.unpack("<i", hdr[0:4])[0]
        be_size = struct.unpack(">i", hdr[0:4])[0]
        if le_size == 348:
            endian = "<"
        elif be_size == 348:
            endian = ">"
        else:
            raise ValueError(f"Unsupported NIfTI sizeof_hdr (le={le_size}, be={be_size})")

        dims = struct.unpack(endian + "8h", hdr[40:56])
        ndim = dims[0]
        if ndim < 1 or ndim > 7:
            raise ValueError(f"Invalid NIfTI ndim={ndim}")
        shape = tuple(int(dims[i]) for i in range(1, ndim + 1))

        datatype = struct.unpack(endian + "h", hdr[70:72])[0]
        pixdim = struct.unpack(endian + "8f", hdr[76:108])
        vox_offset = int(struct.unpack(endian + "f", hdr[108:112])[0])
        scl_slope, scl_inter = struct.unpack(endian + "2f", hdr[112:120])
        qform_code, sform_code = struct.unpack(endian + "2h", hdr[252:256])
        qparams = struct.unpack(endian + "6f", hdr[256:280])
        srow_x = struct.unpack(endian + "4f", hdr[280:296])
        srow_y = struct.unpack(endian + "4f", hdr[296:312])
        srow_z = struct.unpack(endian + "4f", hdr[312:328])

        spacing = tuple(float(abs(pixdim[i])) for i in range(1, min(ndim, 3) + 1))
        if sform_code > 0:
            affine = np.array([srow_x, srow_y, srow_z, (0.0, 0.0, 0.0, 1.0)], dtype=np.float64)
        elif qform_code > 0:
            qb, qc, qd, qx, qy, qz = qparams
            rot = _quat_to_rotmat(qb, qc, qd)
            qfac = -1.0 if pixdim[0] < 0 else 1.0
            sx, sy, sz = pixdim[1], pixdim[2], pixdim[3] * qfac
            affine = np.eye(4, dtype=np.float64)
            affine[:3, :3] = rot * np.array([sx, sy, sz], dtype=np.float64)
            affine[:3, 3] = [qx, qy, qz]
        else:
            affine = np.diag([pixdim[1] or 1.0, pixdim[2] or 1.0, pixdim[3] or 1.0, 1.0]).astype(np.float64)

        data = None
        if load_data:
            if datatype not in _NIFTI1_DTYPES:
                raise ValueError(f"Unsupported NIfTI datatype code {datatype}")
            dt_str, itemsize = _NIFTI1_DTYPES[datatype]
            np_dtype = np.dtype(endian + dt_str)
            offset = max(348, vox_offset)
            if offset > 348:
                f.read(offset - 348)
            n_elems = int(np.prod(shape))
            raw_bytes = f.read(n_elems * itemsize)
            if len(raw_bytes) < n_elems * itemsize:
                raise ValueError(f"Truncated NIfTI payload: expected {n_elems * itemsize} bytes, got {len(raw_bytes)}")
            arr = np.frombuffer(raw_bytes, dtype=np_dtype).reshape(shape, order="F")
            data = arr.astype(np.float32, copy=True)
            if np.isfinite(scl_slope) and scl_slope != 0.0:
                inter = scl_inter if np.isfinite(scl_inter) else 0.0
                if scl_slope != 1.0 or inter != 0.0:
                    data = data * np.float32(scl_slope) + np.float32(inter)

    return {
        "shape": shape,
        "affine": affine,
        "spacing": spacing,
        "axcodes": affine_to_axcodes(affine) if np.isfinite(affine).all() else ("?", "?", "?"),
        "data": data,
        "backend": "nifti1_stdlib_fallback",
    }


def read_nifti(path: Path, load_data: bool = False) -> dict[str, Any]:
    """Reads NIfTI geometry and optionally voxel data using nibabel or stdlib fallback."""
    if HAS_NIBABEL:
        img = nib.load(str(path))
        affine = np.asarray(img.affine, dtype=np.float64)
        zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
        axcodes = nib.aff2axcodes(affine) if np.isfinite(affine).all() else ("?", "?", "?")
        data = np.asarray(img.dataobj, dtype=np.float32) if load_data else None
        return {
            "shape": tuple(int(s) for s in img.shape),
            "affine": affine,
            "spacing": zooms,
            "axcodes": tuple(str(c) for c in axcodes),
            "data": data,
            "backend": "nibabel",
        }
    return _read_nifti1_stdlib(path, load_data=load_data)


def validate_segmentation_values(
    arr: np.ndarray, allowed_int_labels: set[int]
) -> dict[str, Any]:
    """
    Validates segmentation array values without unsafe float-to-int truncation
    or crashing on NaN/Inf entries.
    """
    is_float = np.issubdtype(arr.dtype, np.floating)
    if is_float:
        finite_mask = np.isfinite(arr)
        nan_count = int(np.isnan(arr).sum())
        inf_count = int(np.isinf(arr).sum())
    else:
        finite_mask = np.ones(arr.shape, dtype=bool)
        nan_count = 0
        inf_count = 0

    finite_vals = np.unique(arr[finite_mask]) if np.any(finite_mask) else np.array([], dtype=arr.dtype)
    fractional_vals: list[float] = []
    invalid_int_vals: list[int] = []
    out_of_range_vals: list[float] = []
    valid_int_vals: set[int] = set()

    if is_float and finite_vals.size > 0:
        frac_mask = finite_vals != np.floor(finite_vals)
        fractional_vals = [float(v) for v in finite_vals[frac_mask]]
        whole_vals = finite_vals[~frac_mask]
        for v in whole_vals:
            fv = float(v)
            if abs(fv) <= 1_000_000.0:
                iv = int(fv)
                if iv in allowed_int_labels:
                    valid_int_vals.add(iv)
                else:
                    invalid_int_vals.append(iv)
            else:
                out_of_range_vals.append(fv)
    else:
        for v in finite_vals:
            iv = int(v)
            if iv in allowed_int_labels:
                valid_int_vals.add(iv)
            else:
                invalid_int_vals.append(iv)

    wt_count = int(np.sum(finite_mask & (arr > 0)))
    et_count = int(np.sum(finite_mask & ((arr == 3) | (arr == 4)))) if 4 in allowed_int_labels else int(np.sum(finite_mask & (arr == 3)))

    return {
        "nan_count": nan_count,
        "inf_count": inf_count,
        "fractional_vals": sorted(fractional_vals),
        "invalid_int_vals": sorted(invalid_int_vals),
        "out_of_range_vals": sorted(out_of_range_vals),
        "valid_int_vals": sorted(valid_int_vals),
        "wt_count": wt_count,
        "et_count": et_count,
    }


def classify_raw_filename_with_prefix(filename: str) -> tuple[str | None, str | None]:
    """Classifies a raw NIfTI filename and extracts its prefix before the matched suffix."""
    flow = filename.lower()
    for suf in SEG_ALIASES:
        if flow.endswith(suf):
            return "seg", filename[: len(filename) - len(suf)]
    for mod_key, suffixes in MOD_RULES:
        for suf in suffixes:
            if flow.endswith(suf):
                return mod_key, filename[: len(filename) - len(suf)]
    return None, None


def classify_raw_filename(filename: str) -> str | None:
    """Classifies a raw NIfTI filename using exact data/preprocess_brats23.py rules."""
    key, _ = classify_raw_filename_with_prefix(filename)
    return key


def audit_splits(
    splits_path: Path | None,
    splits_explicitly_supplied: bool,
    processed_ids: set[str] | None,
    complete_raw_ids: set[str] | None,
    seed: int,
    expected_counts: dict[str, int],
    issues: list[dict[str, Any]],
    logger: AuditLogger,
) -> dict[str, Any]:
    """Audits splits.json structure, uniqueness, disjointness, naming, and determinism."""
    if splits_path is None:
        logger.log(STATUS_SKIPPED, "Split manifest verification skipped (--splits not provided and not auto-detected).")
        return {"status": STATUS_SKIPPED, "reason": "splits.json path not provided or unavailable"}

    if not splits_path.exists():
        if splits_explicitly_supplied:
            issues.append(
                {
                    "category": "split_manifest",
                    "case_id": "-",
                    "severity": STATUS_FAIL,
                    "check": "splits_path_exists",
                    "detail": f"Explicitly supplied splits manifest does not exist: {splits_path}",
                }
            )
            logger.log(STATUS_FAIL, f"Explicitly supplied splits manifest missing: {splits_path}")
            return {"status": STATUS_FAIL, "path": str(splits_path), "reason": "explicitly supplied path does not exist"}
        logger.log(STATUS_SKIPPED, f"Split manifest not found at {splits_path}; skipping.")
        return {"status": STATUS_SKIPPED, "path": str(splits_path), "reason": "file does not exist"}

    if not splits_path.is_file():
        issues.append(
            {
                "category": "split_manifest",
                "case_id": "-",
                "severity": STATUS_FAIL,
                "check": "splits_is_file",
                "detail": f"Splits path is not a regular file: {splits_path}",
            }
        )
        return {"status": STATUS_FAIL, "path": str(splits_path), "reason": "not a regular file"}

    sha256 = sha256_file(splits_path)
    try:
        raw_text = splits_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except Exception as exc:
        issues.append(
            {
                "category": "split_manifest",
                "case_id": "-",
                "severity": STATUS_FAIL,
                "check": "valid_json",
                "detail": f"Invalid JSON in splits manifest: {exc}",
            }
        )
        logger.log(STATUS_FAIL, f"Invalid JSON in {splits_path}: {exc}")
        return {"status": STATUS_FAIL, "path": str(splits_path), "sha256": sha256, "error": str(exc)}

    if not isinstance(data, dict):
        issues.append(
            {
                "category": "split_manifest",
                "case_id": "-",
                "severity": STATUS_FAIL,
                "check": "json_root_dict",
                "detail": f"Expected JSON object, got {type(data).__name__}",
            }
        )
        return {"status": STATUS_FAIL, "path": str(splits_path), "sha256": sha256, "error": "root not dict"}

    required_keys = ("train", "val", "test")
    missing_keys = [k for k in required_keys if k not in data]
    extra_keys = [k for k in data.keys() if k not in required_keys]
    if missing_keys:
        issues.append(
            {
                "category": "split_manifest",
                "case_id": "-",
                "severity": STATUS_FAIL,
                "check": "required_partitions",
                "detail": f"Missing required partition keys: {missing_keys}",
            }
        )
        return {
            "status": STATUS_FAIL,
            "path": str(splits_path),
            "sha256": sha256,
            "missing_keys": missing_keys,
            "extra_keys": extra_keys,
        }

    partition_valid_types = all(isinstance(data[k], list) and all(isinstance(x, str) for x in data[k]) for k in required_keys)
    if not partition_valid_types:
        issues.append(
            {
                "category": "split_manifest",
                "case_id": "-",
                "severity": STATUS_FAIL,
                "check": "partition_types",
                "detail": "Each partition must be a list of case ID strings.",
            }
        )
        return {"status": STATUS_FAIL, "path": str(splits_path), "sha256": sha256, "error": "invalid partition element types"}

    counts = {k: len(data[k]) for k in required_keys}
    total = sum(counts.values())
    percentages = {k: round((counts[k] / total) * 100.0, 2) if total > 0 else 0.0 for k in required_keys}

    status = STATUS_PASS

    for k in required_keys:
        if counts[k] == 0:
            status = STATUS_FAIL
            issues.append(
                {
                    "category": "split_manifest",
                    "case_id": "-",
                    "severity": STATUS_FAIL,
                    "check": "non_empty_partition",
                    "detail": f"Partition '{k}' is empty.",
                }
            )

    if total != expected_counts["total"] or any(counts[k] != expected_counts[k] for k in required_keys):
        if status != STATUS_FAIL:
            status = STATUS_WARNING
        issues.append(
            {
                "category": "split_manifest",
                "case_id": "-",
                "severity": STATUS_WARNING,
                "check": "expected_counts",
                "detail": (
                    f"Actual counts (total={total}, train={counts['train']}, val={counts['val']}, test={counts['test']}) "
                    f"differ from expected ({expected_counts})."
                ),
            }
        )

    within_duplicates: dict[str, list[str]] = {}
    invalid_names: dict[str, list[str]] = {}
    sets_by_split: dict[str, set[str]] = {}
    subjects_by_split: dict[str, set[str]] = {}
    multi_session_subjects_within: dict[str, list[str]] = {}

    for k in required_keys:
        cids = data[k]
        cnt = Counter(cids)
        dups = sorted([cid for cid, c in cnt.items() if c > 1])
        within_duplicates[k] = dups
        if dups:
            status = STATUS_FAIL
            for cid in dups:
                issues.append(
                    {
                        "category": "split_manifest",
                        "case_id": cid,
                        "severity": STATUS_FAIL,
                        "check": "duplicate_case_id",
                        "detail": f"Duplicate case ID in '{k}' (count={cnt[cid]}).",
                    }
                )

        bad_names = sorted([cid for cid in set(cids) if not is_valid_case_name(cid)])
        invalid_names[k] = bad_names
        if bad_names:
            status = STATUS_FAIL
            for cid in bad_names:
                issues.append(
                    {
                        "category": "split_manifest",
                        "case_id": cid,
                        "severity": STATUS_FAIL,
                        "check": "case_naming_pattern",
                        "detail": f"Invalid BraTS-GLI case ID '{cid}' in '{k}'.",
                    }
                )

        sets_by_split[k] = set(cids)
        subj_counts = Counter(extract_subject_prefix(cid) for cid in set(cids))
        subjects_by_split[k] = set(subj_counts.keys())
        multi_sess = sorted([s for s, c in subj_counts.items() if c > 1])
        multi_session_subjects_within[k] = multi_sess

    case_overlaps: dict[str, list[str]] = {}
    subject_overlaps: dict[str, list[str]] = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        c_ov = sorted(sets_by_split[a] & sets_by_split[b])
        s_ov = sorted(subjects_by_split[a] & subjects_by_split[b])
        pair_key = f"{a}_vs_{b}"
        case_overlaps[pair_key] = c_ov
        subject_overlaps[pair_key] = s_ov
        if c_ov:
            status = STATUS_FAIL
            for cid in c_ov:
                issues.append(
                    {
                        "category": "split_manifest",
                        "case_id": cid,
                        "severity": STATUS_FAIL,
                        "check": "cross_split_case_overlap",
                        "detail": f"Case ID '{cid}' appears in both '{a}' and '{b}'.",
                    }
                )
        if s_ov:
            status = STATUS_FAIL
            for subj in s_ov:
                issues.append(
                    {
                        "category": "split_manifest",
                        "case_id": subj,
                        "severity": STATUS_FAIL,
                        "check": "cross_split_subject_overlap",
                        "detail": f"Subject prefix '{subj}' appears in both '{a}' and '{b}'.",
                    }
                )

    all_manifest_ids = sets_by_split["train"] | sets_by_split["val"] | sets_by_split["test"]

    missing_processed: list[str] = []
    extra_processed: list[str] = []
    if processed_ids is not None:
        missing_processed = sorted(all_manifest_ids - processed_ids)
        extra_processed = sorted(processed_ids - all_manifest_ids)
        if missing_processed:
            status = STATUS_FAIL
            for cid in missing_processed:
                issues.append(
                    {
                        "category": "split_manifest",
                        "case_id": cid,
                        "severity": STATUS_FAIL,
                        "check": "manifest_missing_processed_file",
                        "detail": f"Manifest case '{cid}' has no corresponding .npz in processed_dir.",
                    }
                )
        if extra_processed:
            if status == STATUS_PASS:
                status = STATUS_WARNING
            for cid in extra_processed:
                issues.append(
                    {
                        "category": "split_manifest",
                        "case_id": cid,
                        "severity": STATUS_WARNING,
                        "check": "processed_absent_from_manifest",
                        "detail": f"Processed case '{cid}.npz' is absent from splits manifest.",
                    }
                )

    reconstruction_checks: dict[str, Any] = {}
    for source_name, candidate_ids in (
        ("from_manifest_union", all_manifest_ids),
        ("from_processed_dir", processed_ids),
        ("from_complete_raw_dir", complete_raw_ids),
    ):
        if candidate_ids is None:
            reconstruction_checks[source_name] = {"status": STATUS_SKIPPED}
            continue
        rebuilt = deterministic_split_ids(list(candidate_ids), seed=seed)
        exact_match = all(rebuilt[k] == data[k] for k in required_keys)
        set_match = all(set(rebuilt[k]) == set(data[k]) for k in required_keys)
        rec_status = STATUS_PASS if exact_match else (STATUS_WARNING if set_match else STATUS_WARNING)
        if source_name == "from_manifest_union" and not exact_match:
            issues.append(
                {
                    "category": "split_manifest",
                    "case_id": "-",
                    "severity": STATUS_WARNING,
                    "check": "deterministic_split_reconstruction",
                    "detail": f"Deterministic seed-{seed} 70/10/20 split over manifest IDs does not match exact order/assignment in splits.json.",
                }
            )
            if status == STATUS_PASS:
                status = STATUS_WARNING
        reconstruction_checks[source_name] = {
            "status": rec_status,
            "n_candidates": len(candidate_ids),
            "exact_order_match": exact_match,
            "partition_set_match": set_match,
        }

    logger.log(status, f"Split manifest audit completed: total={total}, counts={counts}, sha256={sha256[:16]}...")
    return {
        "status": status,
        "path": str(splits_path),
        "sha256": sha256,
        "extra_keys": extra_keys,
        "counts": counts,
        "total": total,
        "percentages": percentages,
        "within_split_duplicates": within_duplicates,
        "invalid_case_names": invalid_names,
        "cross_split_case_overlaps": case_overlaps,
        "cross_split_subject_overlaps": subject_overlaps,
        "multi_session_subjects_within_split": multi_session_subjects_within,
        "missing_processed_files": missing_processed,
        "extra_processed_files": extra_processed,
        "deterministic_reconstruction": reconstruction_checks,
        "all_manifest_ids": sorted(all_manifest_ids),
        "id_to_split": {cid: k for k in required_keys for cid in sets_by_split[k]},
    }


def audit_raw_inventory(
    raw_dir: Path | None,
    issues: list[dict[str, Any]],
    logger: AuditLogger,
) -> dict[str, Any]:
    """Discovers raw NIfTI files and checks per-case modality availability and consistency."""
    if raw_dir is None:
        logger.log(STATUS_SKIPPED, "Raw directory audit skipped (--raw-dir not provided).")
        return {"status": STATUS_SKIPPED, "reason": "raw_dir not provided"}
    if not raw_dir.exists():
        issues.append(
            {
                "category": "raw_inventory",
                "case_id": "-",
                "severity": STATUS_FAIL,
                "check": "raw_dir_exists",
                "detail": f"Explicitly supplied raw directory does not exist: {raw_dir}",
            }
        )
        logger.log(STATUS_FAIL, f"Explicitly supplied raw directory missing: {raw_dir}")
        return {"status": STATUS_FAIL, "path": str(raw_dir), "reason": "explicitly supplied directory does not exist"}
    if not raw_dir.is_dir():
        issues.append(
            {
                "category": "raw_inventory",
                "case_id": "-",
                "severity": STATUS_FAIL,
                "check": "raw_dir_is_directory",
                "detail": f"Raw path is not a directory: {raw_dir}",
            }
        )
        return {"status": STATUS_FAIL, "path": str(raw_dir), "reason": "not a directory"}

    case_files: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    case_dirs: dict[str, set[Path]] = defaultdict(set)
    unrecognized_in_case: dict[str, list[str]] = defaultdict(list)
    empty_files: dict[str, list[str]] = defaultdict(list)
    filename_mismatches: dict[str, list[str]] = defaultdict(list)
    nested_modality_dirs: dict[str, set[str]] = defaultdict(set)
    case_roots: dict[str, set[Path]] = defaultdict(set)
    non_gli_dirs: list[str] = []
    non_gli_files: list[str] = []

    def walk_error(exc: OSError) -> None:
        issues.append(dict(category="raw_inventory", case_id="-", severity=STATUS_FAIL,
                           check="raw_walk_error", detail=str(exc)))

    for root_str, subdirs, files in os.walk(str(raw_dir), onerror=walk_error):
        root_path = Path(root_str)
        rel_parts = root_path.relative_to(raw_dir).parts if root_path != raw_dir else ()
        gli_parts = [p for p in rel_parts if p.startswith("BraTS-GLI-")]
        if not gli_parts:
            if files:
                non_gli_files.extend(str(root_path / f) for f in files)
            elif root_path != raw_dir and not subdirs:
                non_gli_dirs.append(str(root_path))
            continue

        strict_parts = [p for p in rel_parts if is_valid_case_name(p)]
        case_id = strict_parts[0] if strict_parts else gli_parts[0]
        case_pos = rel_parts.index(case_id)
        case_roots[case_id].add(raw_dir.joinpath(*rel_parts[:case_pos + 1]))
        _ = case_files[case_id]
        if len(strict_parts) > 1:
            issues.append(dict(category="raw_inventory", case_id=case_id, severity=STATUS_FAIL,
                               check="nested_patient_id", detail=f"Multiple patient IDs in path: {root_path}"))
        for idx, part in enumerate(rel_parts[case_pos + 1:], start=case_pos + 1):
            if part.lower().endswith((".nii", ".nii.gz")):
                nested_modality_dirs[case_id].add(str(raw_dir.joinpath(*rel_parts[:idx + 1])))
        if not files:
            if not subdirs:
                _ = case_files[case_id]
                case_dirs[case_id].add(root_path)
            continue

        case_dirs[case_id].add(root_path)

        for fname in sorted(files):
            fpath = root_path / fname
            if fname.startswith(".") or fname == "Thumbs.db":
                continue
            try:
                fsize = fpath.stat().st_size
            except OSError as exc:
                issues.append(
                    {
                        "category": "raw_inventory",
                        "case_id": case_id,
                        "severity": STATUS_FAIL,
                        "check": "raw_file_stat",
                        "detail": f"Cannot stat {fpath}: {exc}",
                    }
                )
                continue

            if fsize == 0:
                empty_files[case_id].append(str(fpath))
                issues.append(
                    {
                        "category": "raw_inventory",
                        "case_id": case_id,
                        "severity": STATUS_FAIL,
                        "check": "empty_raw_file",
                        "detail": f"Zero-byte file: {fpath}",
                    }
                )

            key, fname_case_prefix = classify_raw_filename_with_prefix(fname)
            if key is None:
                unrecognized_in_case[case_id].append(fname)
            else:
                case_files[case_id][key].append(fpath)
                if fname_case_prefix != case_id:
                    filename_mismatches[case_id].append(f"{fname} (prefix='{fname_case_prefix}' != dir='{case_id}')")
                    issues.append(
                        {
                            "category": "raw_inventory",
                            "case_id": case_id,
                            "severity": STATUS_FAIL,
                            "check": "raw_filename_case_id_mismatch",
                            "detail": (
                                f"Recognized raw {key} file '{fname}' has case prefix '{fname_case_prefix}' "
                                f"which does not match parent case directory '{case_id}'."
                            ),
                        }
                    )

    inventory_rows: list[dict[str, Any]] = []
    complete_cases: dict[str, dict[str, Path]] = {}
    incomplete_case_ids: list[str] = []
    duplicate_mod_cases: list[str] = []
    filename_mismatch_cases: list[str] = []
    status = STATUS_PASS

    all_case_ids = sorted(set(case_files.keys()) | set(unrecognized_in_case.keys()) | set(empty_files.keys()))
    if len(all_case_ids) == 0:
        status = STATUS_FAIL
        issues.append(
            {
                "category": "raw_inventory",
                "case_id": "-",
                "severity": STATUS_FAIL,
                "check": "non_empty_raw_dataset",
                "detail": f"Raw directory contains zero discoverable BraTS-GLI cases: {raw_dir}",
            }
        )
    for cid in all_case_ids:
        fmap = case_files[cid]
        missing = [k for k in ALL_RAW_KEYS if len(fmap[k]) == 0]
        dups = [k for k in ALL_RAW_KEYS if len(fmap[k]) > 1]
        unrec = unrecognized_in_case.get(cid, [])
        empties = empty_files.get(cid, [])
        mismatches = filename_mismatches.get(cid, [])
        dirs = sorted(str(d) for d in case_dirs[cid])
        nested = sorted(nested_modality_dirs.get(cid, []))
        roots = sorted(str(d) for d in case_roots[cid])
        if nested:
            status = STATUS_FAIL
            issues.append(dict(category="raw_inventory", case_id=cid, severity=STATUS_FAIL,
                               check="nested_modality_identity_unverified",
                               detail=f"Modality-named directories require independent source identity verification: {nested}"))
        if len(roots) != 1:
            status = STATUS_FAIL
            issues.append(dict(category="raw_inventory", case_id=cid, severity=STATUS_FAIL,
                               check="duplicate_patient_roots", detail=f"Ambiguous patient roots: {roots}"))

        if not is_valid_case_name(cid):
            status = STATUS_WARNING if status == STATUS_PASS else status
            issues.append(
                {
                    "category": "raw_inventory",
                    "case_id": cid,
                    "severity": STATUS_WARNING,
                    "check": "raw_case_naming",
                    "detail": f"Raw case ID '{cid}' does not match strict BraTS-GLI-XXXXX-XXX pattern.",
                }
            )

        if len(dirs) > 1:
            status = STATUS_WARNING if status == STATUS_PASS else status
            issues.append(
                {
                    "category": "raw_inventory",
                    "case_id": cid,
                    "severity": STATUS_WARNING,
                    "check": "case_directory_consistency",
                    "detail": f"Case '{cid}' files span multiple directories: {dirs}",
                }
            )

        if missing:
            incomplete_case_ids.append(cid)
            if status == STATUS_PASS:
                status = STATUS_WARNING
            issues.append(
                {
                    "category": "raw_inventory",
                    "case_id": cid,
                    "severity": STATUS_WARNING,
                    "check": "missing_raw_modality",
                    "detail": f"Incomplete raw case '{cid}'; missing: {missing}",
                }
            )

        if dups:
            duplicate_mod_cases.append(cid)
            status = STATUS_FAIL
            issues.append(
                {
                    "category": "raw_inventory",
                    "case_id": cid,
                    "severity": STATUS_FAIL,
                    "check": "duplicate_raw_modality",
                    "detail": f"Duplicate modality matches for '{cid}': { {k: [p.name for p in fmap[k]] for k in dups} }",
                }
            )

        if empties or mismatches:
            status = STATUS_FAIL
        if mismatches:
            filename_mismatch_cases.append(cid)

        if unrec:
            if status == STATUS_PASS:
                status = STATUS_WARNING
            issues.append(
                {
                    "category": "raw_inventory",
                    "case_id": cid,
                    "severity": STATUS_WARNING,
                    "check": "unrecognized_raw_files",
                    "detail": f"Unrecognized files in '{cid}': {unrec}",
                }
            )

        is_complete = not (missing or empties or mismatches or nested or dups) and len(roots) == 1
        if is_complete:
            complete_cases[cid] = {k: sorted(fmap[k])[0] for k in ALL_RAW_KEYS}
        elif cid not in incomplete_case_ids:
            incomplete_case_ids.append(cid)

        inventory_rows.append(
            {
                "case_id": cid,
                "subject_prefix": extract_subject_prefix(cid),
                "has_t1": int(len(fmap["t1"]) > 0),
                "has_t1c": int(len(fmap["t1c"]) > 0),
                "has_t2": int(len(fmap["t2"]) > 0),
                "has_flair": int(len(fmap["flair"]) > 0),
                "has_seg": int(len(fmap["seg"]) > 0),
                "is_complete": int(is_complete),
                "duplicate_keys": ";".join(dups),
                "filename_mismatch_count": len(mismatches),
                "unrecognized_count": len(unrec),
                "empty_file_count": len(empties),
                "dir_count": len(dirs),
                "case_dir": roots[0] if roots else "",
                "nested_modality_dir_count": len(nested),
            }
        )

    if any(i.get("category") == "raw_inventory" and i.get("severity") == STATUS_FAIL for i in issues):
        status = STATUS_FAIL
    logger.log(
        status,
        f"Raw inventory completed: total_cases={len(all_case_ids)}, complete={len(complete_cases)}, "
        f"incomplete={len(incomplete_case_ids)}, duplicate_mod_cases={len(duplicate_mod_cases)}, "
        f"filename_mismatch_cases={len(filename_mismatch_cases)}, non_gli_files={len(non_gli_files)}",
    )
    return {
        "status": status,
        "path": str(raw_dir),
        "total_raw_cases": len(all_case_ids),
        "complete_raw_cases": len(complete_cases),
        "incomplete_raw_cases": incomplete_case_ids,
        "duplicate_mod_cases": duplicate_mod_cases,
        "filename_mismatch_cases": filename_mismatch_cases,
        "nested_modality_case_ids": sorted(nested_modality_dirs),
        "non_gli_file_count": len(non_gli_files),
        "non_gli_dir_count": len(non_gli_dirs),
        "inventory_rows": inventory_rows,
        "complete_cases_map": complete_cases,
        "all_raw_ids": all_case_ids,
    }


def audit_raw_nifti_content_and_geometry(
    complete_cases: dict[str, dict[str, Path]],
    mode: str,
    affine_atol: float,
    spacing_atol: float,
    expected_spacing: tuple[float, float, float],
    max_cases: int | None,
    require_nibabel: bool,
    geometry_issues: list[dict[str, Any]],
    label_issues: list[dict[str, Any]],
    data_issues: list[dict[str, Any]],
    logger: AuditLogger,
) -> dict[str, Any]:
    """Audits NIfTI geometry (quick/full) and raw voxel/label contents (full)."""
    if mode == "manifest":
        return {"status": STATUS_SKIPPED, "reason": "mode=manifest"}
    if not complete_cases:
        return {"status": STATUS_SKIPPED, "reason": "no complete raw cases available"}

    if require_nibabel and not HAS_NIBABEL:
        data_issues.append(
            {
                "category": "raw_nifti",
                "case_id": "-",
                "severity": STATUS_FAIL,
                "check": "require_nibabel",
                "detail": "Production nibabel backend required (--require-nibabel) but nibabel is not installed.",
            }
        )
        logger.log(STATUS_FAIL, "nibabel is required (--require-nibabel) but unavailable.")
        return {
            "status": STATUS_FAIL,
            "geometry_status": STATUS_FAIL,
            "content_status": STATUS_FAIL if mode == "full" else STATUS_SKIPPED,
            "cases_discovered": len(complete_cases),
            "cases_checked": 0,
            "cases_uninspected": len(complete_cases),
            "is_sampled": False,
            "backends_used": [],
            "definitive_geometry_certified": False,
            "certification_status": STATUS_NOT_VERIFIED,
        }

    load_data = mode == "full"
    all_case_ids = sorted(complete_cases.keys())
    case_ids = all_case_ids[:max_cases] if max_cases is not None else all_case_ids
    uninspected_ids = all_case_ids[len(case_ids) :]
    is_sampled = len(uninspected_ids) > 0

    backends_used: set[str] = set()
    geom_status = STATUS_PASS
    content_status = STATUS_PASS if load_data else STATUS_SKIPPED
    empty_et_cases = 0
    empty_wt_cases = 0
    raw_label_4_cases = 0
    invalid_case_ids: set[str] = set()
    valid_case_ids: set[str] = set()

    if is_sampled:
        data_issues.append(
            {
                "category": "audit_coverage",
                "case_id": "-",
                "severity": STATUS_WARNING,
                "check": "sampled_raw_coverage",
                "detail": f"Raw NIfTI audit inspected {len(case_ids)}/{len(all_case_ids)} complete cases (--max-cases={max_cases}); {len(uninspected_ids)} uninspected.",
            }
        )

    for index, cid in enumerate(case_ids, 1):
        if load_data and (index == 1 or index % 50 == 0 or index == len(case_ids)):
            print(f"Raw full audit: case {index}/{len(case_ids)}", flush=True)
        fmap = complete_cases[cid]
        ref_meta: dict[str, Any] | None = None
        case_ok = True
        for key in ALL_RAW_KEYS:
            fpath = fmap[key]
            try:
                info = read_nifti(fpath, load_data=load_data)
            except Exception as exc:
                case_ok = False
                geom_status = STATUS_FAIL
                if load_data:
                    content_status = STATUS_FAIL
                geometry_issues.append(
                    {
                        "source": "raw_nifti",
                        "case_id": cid,
                        "modality": key,
                        "severity": STATUS_FAIL,
                        "issue_type": "unreadable_nifti",
                        "detail": f"Failed reading {fpath.name}: {exc}",
                    }
                )
                continue

            backends_used.add(info["backend"])
            shape = info["shape"]
            affine = info["affine"]
            spacing = info["spacing"]
            axcodes = info["axcodes"]

            if len(shape) != 3:
                case_ok = False
                geom_status = STATUS_FAIL
                geometry_issues.append(
                    {
                        "source": "raw_nifti",
                        "case_id": cid,
                        "modality": key,
                        "severity": STATUS_FAIL,
                        "issue_type": "unexpected_ndim",
                        "detail": f"Expected 3D volume, got shape={shape}",
                    }
                )

            if not np.isfinite(affine).all():
                case_ok = False
                geom_status = STATUS_FAIL
                geometry_issues.append(
                    {
                        "source": "raw_nifti",
                        "case_id": cid,
                        "modality": key,
                        "severity": STATUS_FAIL,
                        "issue_type": "non_finite_affine",
                        "detail": f"Non-finite values in affine of {fpath.name}",
                    }
                )

            if len(spacing) != 3 or not np.allclose(spacing, expected_spacing, atol=spacing_atol):
                case_ok = False
                geom_status = STATUS_FAIL
                geometry_issues.append(
                    {
                        "source": "raw_nifti",
                        "case_id": cid,
                        "modality": key,
                        "severity": STATUS_FAIL,
                        "issue_type": "spacing_mismatch",
                        "detail": f"Spacing {spacing} differs from expected {expected_spacing} (atol={spacing_atol})",
                    }
                )

            if ref_meta is None:
                ref_meta = info
            else:
                if shape != ref_meta["shape"]:
                    case_ok = False
                    geom_status = STATUS_FAIL
                    geometry_issues.append(
                        {
                            "source": "raw_nifti",
                            "case_id": cid,
                            "modality": key,
                            "severity": STATUS_FAIL,
                            "issue_type": "shape_mismatch_within_case",
                            "detail": f"Shape {shape} != reference {ref_meta['shape']}",
                        }
                    )
                if not np.allclose(affine, ref_meta["affine"], atol=affine_atol):
                    case_ok = False
                    geom_status = STATUS_FAIL
                    max_diff = float(np.max(np.abs(affine - ref_meta["affine"])))
                    geometry_issues.append(
                        {
                            "source": "raw_nifti",
                            "case_id": cid,
                            "modality": key,
                            "severity": STATUS_FAIL,
                            "issue_type": "affine_mismatch_within_case",
                            "detail": f"Affine differs from reference (max_abs_diff={max_diff:.6g}, atol={affine_atol})",
                        }
                    )
                if axcodes != ref_meta["axcodes"]:
                    case_ok = False
                    geom_status = STATUS_FAIL
                    geometry_issues.append(
                        {
                            "source": "raw_nifti",
                            "case_id": cid,
                            "modality": key,
                            "severity": STATUS_FAIL,
                            "issue_type": "orientation_mismatch_within_case",
                            "detail": f"Orientation {axcodes} != reference {ref_meta['axcodes']}",
                        }
                    )

            if load_data and info["data"] is not None:
                arr = info["data"]
                if key == "seg":
                    seg_check = validate_segmentation_values(arr, EXPECTED_RAW_LABELS)
                    if seg_check["nan_count"] > 0 or seg_check["inf_count"] > 0:
                        case_ok = False
                        content_status = STATUS_FAIL
                        label_issues.append(
                            {
                                "source": "raw_nifti",
                                "case_id": cid,
                                "severity": STATUS_FAIL,
                                "issue_type": "non_finite_seg",
                                "detail": f"Segmentation contains NaN={seg_check['nan_count']}, Inf={seg_check['inf_count']}.",
                            }
                        )
                    if seg_check["fractional_vals"]:
                        case_ok = False
                        content_status = STATUS_FAIL
                        label_issues.append(
                            {
                                "source": "raw_nifti",
                                "case_id": cid,
                                "severity": STATUS_FAIL,
                                "issue_type": "fractional_raw_label",
                                "detail": f"Fractional segmentation values detected (never truncated): {seg_check['fractional_vals'][:10]}",
                            }
                        )
                    if 4 in seg_check["valid_int_vals"]:
                        raw_label_4_cases += 1
                    invalid_vals = seg_check["invalid_int_vals"] + seg_check["out_of_range_vals"]
                    if invalid_vals:
                        case_ok = False
                        content_status = STATUS_FAIL
                        label_issues.append(
                            {
                                "source": "raw_nifti",
                                "case_id": cid,
                                "severity": STATUS_FAIL,
                                "issue_type": "invalid_raw_label",
                                "detail": f"Unexpected raw seg labels {invalid_vals[:10]}; allowed {sorted(EXPECTED_RAW_LABELS)}",
                            }
                        )
                    wt_count = seg_check["wt_count"]
                    et_count = seg_check["et_count"]
                    if wt_count == 0:
                        empty_wt_cases += 1
                        if content_status == STATUS_PASS:
                            content_status = STATUS_WARNING
                        label_issues.append(
                            {
                                "source": "raw_nifti",
                                "case_id": cid,
                                "severity": STATUS_WARNING,
                                "issue_type": "empty_whole_tumor",
                                "detail": "Raw segmentation has zero finite tumor voxels (WT=0).",
                            }
                        )
                    if et_count == 0:
                        empty_et_cases += 1
                else:
                    n_nan = int(np.isnan(arr).sum())
                    n_inf = int(np.isinf(arr).sum())
                    if n_nan > 0 or n_inf > 0:
                        case_ok = False
                        content_status = STATUS_FAIL
                        data_issues.append(
                            {
                                "category": "raw_content",
                                "case_id": cid,
                                "severity": STATUS_FAIL,
                                "check": f"{key}_finite_values",
                                "detail": f"Raw {key} contains NaN={n_nan}, Inf={n_inf}.",
                            }
                        )
                    else:
                        vmin = float(arr.min())
                        vmax = float(arr.max())
                        if np.all(arr == 0):
                            case_ok = False
                            content_status = STATUS_FAIL
                            data_issues.append(
                                {
                                    "category": "raw_content",
                                    "case_id": cid,
                                    "severity": STATUS_FAIL,
                                    "check": f"{key}_all_zero",
                                    "detail": f"Raw {key} volume is entirely zero.",
                                }
                            )
                        elif vmin == vmax:
                            case_ok = False
                            content_status = STATUS_FAIL
                            data_issues.append(
                                {
                                    "category": "raw_content",
                                    "case_id": cid,
                                    "severity": STATUS_FAIL,
                                    "check": f"{key}_constant",
                                    "detail": f"Raw {key} volume is constant ({vmin}).",
                                }
                            )
                        elif int(np.sum(arr > 0)) == 0:
                            if content_status == STATUS_PASS:
                                content_status = STATUS_WARNING
                            data_issues.append(
                                {
                                    "category": "raw_content",
                                    "case_id": cid,
                                    "severity": STATUS_WARNING,
                                    "check": f"{key}_no_positive_foreground",
                                    "detail": f"Raw {key} has zero voxels > 0 (min={vmin:.4g}, max={vmax:.4g}).",
                                }
                            )
        if case_ok:
            valid_case_ids.add(cid)
        else:
            invalid_case_ids.add(cid)

    definitive_certified = bool(HAS_NIBABEL and len(case_ids) > 0 and backends_used == {"nibabel"} and geom_status == STATUS_PASS and not is_sampled)
    cert_status = STATUS_PASS if definitive_certified else STATUS_NOT_VERIFIED
    if "nifti1_stdlib_fallback" in backends_used:
        data_issues.append(
            {
                "category": "nifti_backend",
                "case_id": "-",
                "severity": STATUS_WARNING,
                "check": "production_nibabel_backend",
                "detail": "Fallback NIfTI-1 reader used (nibabel unavailable); suitable for synthetic development tests only, not definitive clinical geometry certification.",
            }
        )

    logger.log(
        geom_status,
        f"Raw NIfTI geometry check ({len(case_ids)}/{len(all_case_ids)} cases, backends={sorted(backends_used)}, certified={definitive_certified}): {geom_status}",
    )
    if load_data:
        logger.log(
            content_status,
            f"Raw NIfTI content check: {content_status} (valid={len(valid_case_ids)}, invalid={len(invalid_case_ids)}, empty_et={empty_et_cases}, empty_wt={empty_wt_cases}, raw_label_4={raw_label_4_cases})",
        )
    overall_nifti = STATUS_FAIL if STATUS_FAIL in (geom_status, content_status) else (STATUS_WARNING if (STATUS_WARNING in (geom_status, content_status) or is_sampled) else STATUS_PASS)
    return {
        "status": overall_nifti,
        "geometry_status": geom_status,
        "content_status": content_status,
        "cases_discovered": len(all_case_ids),
        "cases_checked": len(case_ids),
        "cases_uninspected": len(uninspected_ids),
        "valid_cases": len(valid_case_ids),
        "invalid_cases": len(invalid_case_ids),
        "is_sampled": is_sampled,
        "backends_used": sorted(backends_used),
        "definitive_geometry_certified": definitive_certified,
        "certification_status": cert_status,
        "empty_et_cases": empty_et_cases if load_data else None,
        "empty_wt_cases": empty_wt_cases if load_data else None,
        "raw_label_4_cases": raw_label_4_cases if load_data else None,
    }


def _read_npy_header_from_npz(zf: zipfile.ZipFile, member: str) -> tuple[tuple[int, ...], np.dtype]:
    """Reads .npy header metadata inside an NPZ archive without loading full voxel arrays."""
    with zf.open(member, "r") as fp:
        version = np.lib.format.read_magic(fp)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(fp)
        elif version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(fp)
        else:
            shape, _, dtype = np.lib.format._read_array_header(fp, version)
        return tuple(int(x) for x in shape), dtype


def audit_processed_npz(
    processed_dir: Path | None,
    mode: str,
    max_cases: int | None,
    patch_size: tuple[int, int, int],
    norm_thresholds: dict[str, float],
    hash_duplicates: bool,
    array_fingerprints: bool,
    label_issues: list[dict[str, Any]],
    data_issues: list[dict[str, Any]],
    logger: AuditLogger,
    include_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Validates processed NPZ files one-by-one using allow_pickle=False."""
    if processed_dir is None:
        logger.log(STATUS_SKIPPED, "Processed NPZ audit skipped (--processed-dir not provided).")
        return {"status": STATUS_SKIPPED, "reason": "processed_dir not provided"}
    if not processed_dir.exists():
        data_issues.append(
            {
                "category": "processed_npz",
                "case_id": "-",
                "severity": STATUS_FAIL,
                "check": "processed_dir_exists",
                "detail": f"Explicitly supplied processed directory does not exist: {processed_dir}",
            }
        )
        logger.log(STATUS_FAIL, f"Explicitly supplied processed directory missing: {processed_dir}")
        return {"status": STATUS_FAIL, "path": str(processed_dir), "reason": "explicitly supplied directory does not exist"}
    if not processed_dir.is_dir():
        data_issues.append(
            {
                "category": "processed_npz",
                "case_id": "-",
                "severity": STATUS_FAIL,
                "check": "processed_dir_is_directory",
                "detail": f"Processed path is not a directory: {processed_dir}",
            }
        )
        return {"status": STATUS_FAIL, "path": str(processed_dir), "reason": "not a directory"}

    all_npz_files = sorted(p for p in processed_dir.glob("*.npz")
                           if include_ids is None or p.stem in include_ids)
    if len(all_npz_files) == 0:
        data_issues.append(
            {
                "category": "processed_npz",
                "case_id": "-",
                "severity": STATUS_FAIL,
                "check": "non_empty_processed_dataset",
                "detail": f"Processed directory contains zero .npz files: {processed_dir}",
            }
        )
        logger.log(STATUS_FAIL, f"Processed directory is empty (0 .npz files): {processed_dir}")
        return {
            "status": STATUS_FAIL,
            "path": str(processed_dir),
            "total_discovered": 0,
            "total_processed": 0,
            "cases_inspected": 0,
            "cases_uninspected": 0,
            "is_sampled": False,
            "valid_processed": 0,
            "invalid_processed": 0,
            "below_patch_size_cases": 0,
            "all_processed_ids": [],
            "inspected_processed_ids": [],
            "uninspected_processed_ids": [],
            "valid_processed_ids": [],
            "invalid_processed_ids": [],
            "below_patch_size_ids": [],
            "inventory_rows": [],
            "file_hashes": {},
            "array_hashes": {},
        }

    inspected_files = all_npz_files[:max_cases] if (max_cases is not None and mode != "manifest") else all_npz_files
    inspected_set = {p.stem for p in inspected_files}
    uninspected_files = [p for p in all_npz_files if p.stem not in inspected_set]
    is_sampled = len(uninspected_files) > 0

    inventory_rows: list[dict[str, Any]] = []
    valid_ids: set[str] = set()
    invalid_ids: set[str] = set()
    below_patch_size_ids: list[str] = []
    all_ids: list[str] = [p.stem for p in all_npz_files]
    inspected_ids: list[str] = []
    uninspected_ids: list[str] = [p.stem for p in uninspected_files]
    file_hashes: dict[str, list[str]] = defaultdict(list)
    array_hashes: dict[str, list[str]] = defaultdict(list)

    status = STATUS_PASS
    empty_et_cases = 0
    empty_wt_cases = 0
    suspicious_norm_cases = 0
    constant_channel_cases = 0
    load_arrays = mode == "full"

    if is_sampled:
        status = STATUS_WARNING
        data_issues.append(
            {
                "category": "audit_coverage",
                "case_id": "-",
                "severity": STATUS_WARNING,
                "check": "sampled_processed_coverage",
                "detail": f"Processed NPZ audit inspected {len(inspected_files)}/{len(all_npz_files)} files (--max-cases={max_cases}); {len(uninspected_files)} discovered files uninspected.",
            }
        )

    for index, npz_path in enumerate(inspected_files, 1):
        if load_arrays and (index == 1 or index % 50 == 0 or index == len(inspected_files)):
            print(f"Processed full audit: case {index}/{len(inspected_files)}", flush=True)
        cid = npz_path.stem
        inspected_ids.append(cid)
        file_sha = sha256_file(npz_path) if hash_duplicates else ""
        if file_sha:
            file_hashes[file_sha].append(cid)

        case_ok = True
        img_shape: tuple[int, ...] = ()
        lbl_shape: tuple[int, ...] = ()
        img_dtype = ""
        lbl_dtype = ""
        nan_count = 0
        inf_count = 0
        zero_channels: list[int] = []
        constant_channels: list[int] = []
        suspicious_norm_channels: list[str] = []
        fg_voxels = 0
        bg_zero_frac = ""
        et_voxels = 0
        wt_voxels = 0
        ch_mins: list[str] = []
        ch_maxs: list[str] = []
        ch_means: list[str] = []
        ch_stds: list[str] = []
        arr_fp = ""

        if mode == "manifest":
            inventory_rows.append(
                {
                    "case_id": cid,
                    "file_name": npz_path.name,
                    "size_bytes": npz_path.stat().st_size,
                    "inspected": 0,
                    "valid": STATUS_NOT_VERIFIED,
                }
            )
            continue

        try:
            if not load_arrays:
                with zipfile.ZipFile(npz_path, "r") as zf:
                    names = set(zf.namelist())
                    if "image.npy" not in names or "label.npy" not in names:
                        raise KeyError(f"Missing required keys in {npz_path.name}; found {sorted(names)}")
                    img_shape, img_dt = _read_npy_header_from_npz(zf, "image.npy")
                    lbl_shape, lbl_dt = _read_npy_header_from_npz(zf, "label.npy")
                    if img_dt == object or lbl_dt == object:
                        raise ValueError("Object dtype requires pickle (prohibited)")
                    img_dtype = str(img_dt)
                    lbl_dtype = str(lbl_dt)
            else:
                with np.load(npz_path, allow_pickle=False) as data:
                    keys = set(data.files)
                    if "image" not in keys or "label" not in keys:
                        raise KeyError(f"Missing required keys in {npz_path.name}; found {sorted(keys)}")
                    img = data["image"]
                    lbl = data["label"]
                    img_shape = tuple(int(s) for s in img.shape)
                    lbl_shape = tuple(int(s) for s in lbl.shape)
                    img_dtype = str(img.dtype)
                    lbl_dtype = str(lbl.dtype)

                    if img.size == 0 or lbl.size == 0:
                        raise ValueError("Empty image or label array")

                    img_f32 = img.astype(np.float32, copy=False)
                    nan_count = int(np.isnan(img_f32).sum())
                    inf_count = int(np.isinf(img_f32).sum())
                    if nan_count > 0 or inf_count > 0:
                        case_ok = False
                        status = STATUS_FAIL
                        data_issues.append(
                            {
                                "category": "processed_npz",
                                "case_id": cid,
                                "severity": STATUS_FAIL,
                                "check": "npz_finite_image",
                                "detail": f"Processed image contains NaN={nan_count}, Inf={inf_count}.",
                            }
                        )

                    if len(img_shape) == 4 and img_shape[0] == 4:
                        fg_mask = np.any(img_f32 != 0, axis=0)
                        fg_voxels = int(fg_mask.sum())
                        total_voxels = int(np.prod(img_shape[1:]))
                        bg_zero_frac = f"{1.0 - (fg_voxels / max(1, total_voxels)):.4f}"
                        for c in range(4):
                            ch = img_f32[c]
                            if np.all(ch == 0):
                                zero_channels.append(c)
                            nz = ch[fg_mask] if fg_voxels > 0 else ch
                            finite_nz = nz[np.isfinite(nz)]
                            if finite_nz.size > 0:
                                cmin = float(finite_nz.min())
                                cmax = float(finite_nz.max())
                                cmean = float(finite_nz.mean())
                                cstd = float(finite_nz.std())
                                ch_mins.append(f"{cmin:.4f}")
                                ch_maxs.append(f"{cmax:.4f}")
                                ch_means.append(f"{cmean:.4f}")
                                ch_stds.append(f"{cstd:.4f}")

                                if c not in zero_channels and (cmin == cmax or cstd == 0.0):
                                    constant_channels.append(c)
                                elif c not in zero_channels:
                                    reasons = []
                                    if abs(cmean) > norm_thresholds["mean_abs_warn"]:
                                        reasons.append(f"|mean|={abs(cmean):.2f}>{norm_thresholds['mean_abs_warn']}")
                                    if cstd < norm_thresholds["std_min_warn"]:
                                        reasons.append(f"std={cstd:.2f}<{norm_thresholds['std_min_warn']}")
                                    if cstd > norm_thresholds["std_max_warn"]:
                                        reasons.append(f"std={cstd:.2f}>{norm_thresholds['std_max_warn']}")
                                    if max(abs(cmin), abs(cmax)) > norm_thresholds["max_abs_warn"]:
                                        reasons.append(f"max_abs={max(abs(cmin), abs(cmax)):.2f}>{norm_thresholds['max_abs_warn']}")
                                    if reasons:
                                        suspicious_norm_channels.append(f"ch{c}:{'&'.join(reasons)}")
                            else:
                                ch_mins.append("nan")
                                ch_maxs.append("nan")
                                ch_means.append("nan")
                                ch_stds.append("nan")

                        if zero_channels:
                            case_ok = False
                            status = STATUS_FAIL
                            data_issues.append(
                                {
                                    "category": "processed_npz",
                                    "case_id": cid,
                                    "severity": STATUS_FAIL,
                                    "check": "npz_missing_channel",
                                    "detail": f"Channel(s) {zero_channels} are entirely zero in {npz_path.name}.",
                                }
                            )
                        if constant_channels:
                            constant_channel_cases += 1
                            case_ok = False
                            status = STATUS_FAIL
                            data_issues.append(
                                {
                                    "category": "processed_npz",
                                    "case_id": cid,
                                    "severity": STATUS_FAIL,
                                    "check": "npz_constant_channel",
                                    "detail": f"Channel(s) {constant_channels} have zero foreground variance / constant intensity in {npz_path.name}.",
                                }
                            )
                        if suspicious_norm_channels:
                            suspicious_norm_cases += 1
                            if status == STATUS_PASS:
                                status = STATUS_WARNING
                            data_issues.append(
                                {
                                    "category": "processed_normalization",
                                    "case_id": cid,
                                    "severity": STATUS_WARNING,
                                    "check": "suspicious_normalization",
                                    "detail": f"Heuristic Z-score normalization warning in {npz_path.name}: {suspicious_norm_channels}",
                                }
                            )

                    lbl_check = validate_segmentation_values(lbl, EXPECTED_PROCESSED_LABELS)
                    if lbl_check["nan_count"] > 0 or lbl_check["inf_count"] > 0:
                        case_ok = False
                        status = STATUS_FAIL
                        label_issues.append(
                            {
                                "source": "processed_npz",
                                "case_id": cid,
                                "severity": STATUS_FAIL,
                                "issue_type": "non_finite_processed_label",
                                "detail": f"Processed label contains NaN={lbl_check['nan_count']}, Inf={lbl_check['inf_count']}.",
                            }
                        )
                    if lbl_check["fractional_vals"]:
                        case_ok = False
                        status = STATUS_FAIL
                        label_issues.append(
                            {
                                "source": "processed_npz",
                                "case_id": cid,
                                "severity": STATUS_FAIL,
                                "issue_type": "fractional_processed_label",
                                "detail": f"Fractional processed labels detected: {lbl_check['fractional_vals'][:10]}",
                            }
                        )
                    bad_lbl = lbl_check["invalid_int_vals"] + lbl_check["out_of_range_vals"]
                    if bad_lbl:
                        case_ok = False
                        status = STATUS_FAIL
                        label_issues.append(
                            {
                                "source": "processed_npz",
                                "case_id": cid,
                                "severity": STATUS_FAIL,
                                "issue_type": "invalid_processed_label",
                                "detail": f"Unexpected processed labels {bad_lbl[:10]}; allowed {sorted(EXPECTED_PROCESSED_LABELS)}",
                            }
                        )

                    wt_voxels = lbl_check["wt_count"]
                    et_voxels = lbl_check["et_count"]
                    if wt_voxels == 0:
                        empty_wt_cases += 1
                        if status == STATUS_PASS:
                            status = STATUS_WARNING
                        label_issues.append(
                            {
                                "source": "processed_npz",
                                "case_id": cid,
                                "severity": STATUS_WARNING,
                                "issue_type": "empty_whole_tumor",
                                "detail": "Processed segmentation has WT=0.",
                            }
                        )
                    if et_voxels == 0:
                        empty_et_cases += 1

                    if array_fingerprints:
                        h_arr = hashlib.sha256()
                        h_arr.update(np.ascontiguousarray(img).tobytes())
                        h_arr.update(np.ascontiguousarray(lbl).tobytes())
                        arr_fp = h_arr.hexdigest()
                        array_hashes[arr_fp].append(cid)

            # Schema checks common to quick & full
            if len(img_shape) != 4 or img_shape[0] != 4:
                case_ok = False
                status = STATUS_FAIL
                data_issues.append(
                    {
                        "category": "processed_npz",
                        "case_id": cid,
                        "severity": STATUS_FAIL,
                        "check": "npz_image_shape",
                        "detail": f"Expected image shape (4, D, H, W), got {img_shape}.",
                    }
                )
            elif any(d < m for d, m in zip(img_shape[1:], patch_size)):
                below_patch_size_ids.append(cid)
                case_ok = False
                status = STATUS_FAIL
                data_issues.append(
                    {
                        "category": "processed_npz",
                        "case_id": cid,
                        "severity": STATUS_FAIL,
                        "check": "npz_below_patch_size",
                        "detail": f"Spatial dims {img_shape[1:]} smaller than required training patch size {patch_size}.",
                    }
                )

            if len(lbl_shape) != 3 or (len(img_shape) == 4 and lbl_shape != img_shape[1:]):
                case_ok = False
                status = STATUS_FAIL
                data_issues.append(
                    {
                        "category": "processed_npz",
                        "case_id": cid,
                        "severity": STATUS_FAIL,
                        "check": "npz_shape_mismatch",
                        "detail": f"Image spatial shape {img_shape[1:] if len(img_shape) >= 1 else img_shape} != label shape {lbl_shape}.",
                    }
                )

            if img_dtype not in ("float16", "float32"):
                if status == STATUS_PASS:
                    status = STATUS_WARNING
                data_issues.append(
                    {
                        "category": "processed_npz",
                        "case_id": cid,
                        "severity": STATUS_WARNING,
                        "check": "npz_image_dtype",
                        "detail": f"Expected float16/float32 image dtype, got {img_dtype}.",
                    }
                )
            if not lbl_dtype.startswith(("uint", "int")):
                case_ok = False
                status = STATUS_FAIL
                data_issues.append(
                    {
                        "category": "processed_npz",
                        "case_id": cid,
                        "severity": STATUS_FAIL,
                        "check": "npz_label_dtype",
                        "detail": f"Expected integer label dtype, got {lbl_dtype}.",
                    }
                )

        except Exception as exc:
            case_ok = False
            status = STATUS_FAIL
            data_issues.append(
                {
                    "category": "processed_npz",
                    "case_id": cid,
                    "severity": STATUS_FAIL,
                    "check": "npz_load_integrity",
                    "detail": f"Failed validating {npz_path.name}: {exc}",
                }
            )

        if case_ok:
            valid_ids.add(cid)
        else:
            invalid_ids.add(cid)

        inventory_rows.append(
            {
                "case_id": cid,
                "file_name": npz_path.name,
                "size_bytes": npz_path.stat().st_size,
                "inspected": 1,
                "image_shape": "x".join(map(str, img_shape)),
                "label_shape": "x".join(map(str, lbl_shape)),
                "image_dtype": img_dtype,
                "label_dtype": lbl_dtype,
                "nan_count": nan_count,
                "inf_count": inf_count,
                "zero_channels": ";".join(map(str, zero_channels)),
                "constant_channels": ";".join(map(str, constant_channels)),
                "suspicious_norm": ";".join(suspicious_norm_channels),
                "fg_voxels": fg_voxels,
                "bg_zero_frac": bg_zero_frac,
                "wt_voxels": wt_voxels,
                "et_voxels": et_voxels,
                "ch_mins": ";".join(ch_mins),
                "ch_maxs": ";".join(ch_maxs),
                "ch_means": ";".join(ch_means),
                "ch_stds": ";".join(ch_stds),
                "sha256": file_sha,
                "array_fingerprint": arr_fp,
                "valid": int(case_ok),
            }
        )

    if mode != "manifest":
        for npz_path in uninspected_files:
            inventory_rows.append(
                {
                    "case_id": npz_path.stem,
                    "file_name": npz_path.name,
                    "size_bytes": npz_path.stat().st_size,
                    "inspected": 0,
                    "valid": STATUS_NOT_VERIFIED,
                }
            )

    logger.log(
        status,
        f"Processed NPZ audit ({mode}): discovered={len(all_npz_files)}, inspected={len(inspected_ids)}, "
        f"uninspected={len(uninspected_ids)}, valid={len(valid_ids)}, invalid={len(invalid_ids)}",
    )
    return {
        "status": status,
        "path": str(processed_dir),
        "total_discovered": len(all_npz_files),
        "total_processed": len(all_npz_files),
        "cases_inspected": len(inspected_ids) if mode != "manifest" else 0,
        "cases_uninspected": len(uninspected_ids) if mode != "manifest" else len(all_npz_files),
        "is_sampled": is_sampled,
        "valid_processed": len(valid_ids),
        "invalid_processed": len(invalid_ids),
        "below_patch_size_cases": len(below_patch_size_ids),
        "constant_channel_cases": constant_channel_cases if load_arrays else None,
        "suspicious_norm_cases": suspicious_norm_cases if load_arrays else None,
        "all_processed_ids": all_ids,
        "inspected_processed_ids": inspected_ids if mode != "manifest" else [],
        "uninspected_processed_ids": uninspected_ids if mode != "manifest" else all_ids,
        "valid_processed_ids": sorted(valid_ids),
        "invalid_processed_ids": sorted(invalid_ids),
        "below_patch_size_ids": sorted(below_patch_size_ids),
        "empty_et_cases": empty_et_cases if load_arrays else None,
        "empty_wt_cases": empty_wt_cases if load_arrays else None,
        "inventory_rows": inventory_rows,
        "file_hashes": {h: cids for h, cids in file_hashes.items() if len(cids) > 1},
        "array_hashes": {h: cids for h, cids in array_hashes.items() if len(cids) > 1},
    }


def reconcile_cohort(
    raw_res: dict[str, Any],
    proc_res: dict[str, Any],
    split_res: dict[str, Any],
    expected_total: int,
    issues: list[dict[str, Any]],
    logger: AuditLogger,
) -> dict[str, Any]:
    """Reconciles raw cases, complete raw cases, processed NPZ files, and split manifest."""
    raw_available = raw_res.get("status") not in (STATUS_SKIPPED,) and "all_raw_ids" in raw_res
    proc_available = proc_res.get("status") not in (STATUS_SKIPPED,) and "all_processed_ids" in proc_res
    split_available = split_res.get("status") not in (STATUS_SKIPPED,) and "all_manifest_ids" in split_res

    if not (raw_available or proc_available or split_available):
        any_failed = STATUS_FAIL in (raw_res.get("status"), proc_res.get("status"), split_res.get("status"))
        rec_st = STATUS_FAIL if any_failed else STATUS_SKIPPED
        msg = (
            "Cohort reconciliation failed because input path(s) failed initial validation."
            if any_failed
            else "Cohort reconciliation skipped (no raw, processed, or split inputs available)."
        )
        logger.log(rec_st, msg)
        return {"status": rec_st, "rows": [], "discrepancy_status": STATUS_NOT_VERIFIED, "reason": msg}

    raw_all = set(raw_res.get("all_raw_ids", [])) if raw_available else set()
    raw_complete = set(raw_res.get("complete_cases_map", {}).keys()) if raw_available else set()
    raw_dups = set(raw_res.get("duplicate_mod_cases", [])) if raw_available else set()
    proc_all = set(proc_res.get("all_processed_ids", [])) if proc_available else set()
    proc_inspected = set(proc_res.get("inspected_processed_ids", [])) if proc_available else set()
    proc_valid = set(proc_res.get("valid_processed_ids", [])) if proc_available else set()
    proc_invalid = set(proc_res.get("invalid_processed_ids", [])) if proc_available else set()
    manifest_all = set(split_res.get("all_manifest_ids", [])) if split_available else set()
    id_to_split = split_res.get("id_to_split", {}) if split_available else {}

    union_ids = sorted(raw_all | proc_all | manifest_all)
    rows: list[dict[str, Any]] = []
    subj_counter = Counter(extract_subject_prefix(c) for c in union_ids)

    raw_missing_proc = sorted(raw_complete - proc_all) if (raw_available and proc_available) else []
    proc_missing_raw = sorted(proc_all - raw_all) if (raw_available and proc_available) else []
    proc_missing_manifest = sorted(proc_all - manifest_all) if (proc_available and split_available) else []
    manifest_missing_proc = sorted(manifest_all - proc_all) if (proc_available and split_available) else []

    status = STATUS_PASS
    if raw_missing_proc or proc_missing_raw or proc_missing_manifest:
        if status == STATUS_PASS:
            status = STATUS_WARNING
    if manifest_missing_proc:
        status = STATUS_FAIL

    manifest_missing_complete_raw = sorted(manifest_all - raw_complete) if raw_available and split_available else []
    if manifest_missing_complete_raw:
        status = STATUS_FAIL
        for cid in manifest_missing_complete_raw:
            issues.append(dict(category="cohort_reconciliation", case_id=cid, severity=STATUS_FAIL,
                               check="manifest_missing_complete_raw",
                               detail="Manifest case lacks a complete identity-verified raw case."))

    for cid in union_ids:
        in_raw = cid in raw_all
        in_raw_comp = cid in raw_complete
        in_proc = cid in proc_all
        is_proc_inspected = cid in proc_inspected
        in_proc_valid = cid in proc_valid
        in_proc_invalid = cid in proc_invalid
        split_name = id_to_split.get(cid, "")
        notes: list[str] = []

        if raw_available and not in_raw:
            notes.append("missing_in_raw")
        if in_raw and not in_raw_comp:
            notes.append("incomplete_raw")
        if cid in raw_dups:
            notes.append("duplicate_raw_modality")
        if proc_available and not in_proc:
            notes.append("missing_processed_npz")
        if in_proc and in_proc_invalid:
            notes.append("invalid_processed_npz")
        elif in_proc and not is_proc_inspected:
            notes.append("uninspected_processed_npz")
        if split_available and not split_name:
            notes.append("absent_from_splits_json")

        rec_status = STATUS_PASS
        if "invalid_processed_npz" in notes or ("missing_processed_npz" in notes and split_name):
            rec_status = STATUS_FAIL
        elif notes:
            rec_status = STATUS_WARNING

        if not proc_available:
            proc_valid_col: Any = STATUS_SKIPPED
        elif not in_proc:
            proc_valid_col = 0
        elif not is_proc_inspected:
            proc_valid_col = STATUS_NOT_VERIFIED
        else:
            proc_valid_col = int(in_proc_valid)

        rows.append(
            {
                "case_id": cid,
                "subject_prefix": extract_subject_prefix(cid),
                "subject_session_count": subj_counter[extract_subject_prefix(cid)],
                "raw_present": int(in_raw) if raw_available else STATUS_SKIPPED,
                "raw_complete": int(in_raw_comp) if raw_available else STATUS_SKIPPED,
                "processed_present": int(in_proc) if proc_available else STATUS_SKIPPED,
                "processed_valid": proc_valid_col,
                "manifest_split": split_name if split_available else STATUS_SKIPPED,
                "reconciliation_status": rec_status,
                "notes": ";".join(notes),
            }
        )

    # Investigate 989 vs 1,251 discrepancy without inventing causes
    observed_cohort = len(manifest_all) if split_available else (len(proc_all) if proc_available else len(raw_all))
    if raw_available and raw_res.get("total_raw_cases", 0) >= 1251:
        discrepancy_note = (
            f"Raw directory contains {raw_res['total_raw_cases']} cases vs {observed_cohort} in downstream manifest/processed; "
            f"incomplete={len(raw_res.get('incomplete_raw_cases', []))}, raw_missing_proc={len(raw_missing_proc)}."
        )
        discrepancy_status = STATUS_WARNING if observed_cohort != raw_res["total_raw_cases"] else STATUS_PASS
    elif raw_available:
        discrepancy_note = (
            f"Raw directory itself holds {raw_res['total_raw_cases']} BraTS-GLI cases (non-GLI files={raw_res.get('non_gli_file_count', 0)}); "
            f"1,251-case literature cohort discrepancy remains UNRESOLVED (raw archive appears to contain {raw_res['total_raw_cases']} cases)."
        )
        discrepancy_status = STATUS_NOT_VERIFIED
    else:
        discrepancy_note = "989 vs 1,251 case discrepancy UNRESOLVED (raw directory unavailable for inspection)."
        discrepancy_status = STATUS_NOT_VERIFIED

    logger.log(status, f"Cohort reconciliation completed: union={len(union_ids)}, expected={expected_total}, discrepancy={discrepancy_status}")
    return {
        "status": status,
        "union_count": len(union_ids),
        "raw_missing_processed": raw_missing_proc,
        "processed_missing_raw": proc_missing_raw,
        "processed_missing_manifest": proc_missing_manifest,
        "manifest_missing_processed": manifest_missing_proc,
        "manifest_missing_complete_raw": manifest_missing_complete_raw,
        "multi_session_subjects": sorted([s for s, c in subj_counter.items() if c > 1]),
        "discrepancy_989_vs_1251": {
            "status": discrepancy_status,
            "observed_cohort_count": observed_cohort,
            "literature_reference_count": 1251,
            "note": discrepancy_note,
        },
        "rows": rows,
    }


def audit_duplicates(
    raw_res: dict[str, Any],
    proc_res: dict[str, Any],
    split_res: dict[str, Any],
    hash_duplicates: bool,
    array_fingerprints: bool,
    issues: list[dict[str, Any]],
    logger: AuditLogger,
) -> dict[str, Any]:
    """Optional duplicate file SHA-256 and decoded-array fingerprint audit."""
    if not hash_duplicates and not array_fingerprints:
        logger.log(STATUS_SKIPPED, "Duplicate content audit skipped (enable --hash-duplicates / --array-fingerprints).")
        return {"status": STATUS_SKIPPED, "reason": "optional duplicate hashing disabled by default"}

    id_to_split = split_res.get("id_to_split", {})
    suspicious_matches: list[dict[str, Any]] = []
    status = STATUS_PASS

    if hash_duplicates and raw_res.get("complete_cases_map"):
        raw_hashes: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for cid, fmap in raw_res["complete_cases_map"].items():
            for mod_key, fpath in fmap.items():
                raw_hashes[sha256_file(fpath)].append((cid, mod_key))
        for digest, items in raw_hashes.items():
            if len(items) > 1:
                splits = sorted({id_to_split.get(cid, "unknown") for cid, _ in items})
                cross_split = len(splits) > 1
                if cross_split:
                    status = STATUS_WARNING
                suspicious_matches.append(
                    {
                        "kind": "raw_file_sha256",
                        "digest": digest,
                        "matches": [f"{cid}:{m}" for cid, m in items],
                        "cross_split": cross_split,
                        "splits": splits,
                    }
                )
                issues.append(
                    {
                        "category": "duplicate_content",
                        "case_id": ",".join(c for c, _ in items),
                        "severity": STATUS_WARNING,
                        "check": "raw_sha256_duplicate",
                        "detail": f"Identical raw file SHA-256 ({digest[:12]}...) across {[f'{c}:{m}' for c, m in items]} (cross_split={cross_split}).",
                    }
                )

    for label, dup_map in (
        ("processed_file_sha256", proc_res.get("file_hashes", {})),
        ("processed_array_fingerprint", proc_res.get("array_hashes", {})),
    ):
        for digest, cids in dup_map.items():
            splits = sorted({id_to_split.get(cid, "unknown") for cid in cids})
            cross_split = len(splits) > 1
            status = STATUS_WARNING
            suspicious_matches.append(
                {
                    "kind": label,
                    "digest": digest,
                    "matches": cids,
                    "cross_split": cross_split,
                    "splits": splits,
                }
            )
            issues.append(
                {
                    "category": "duplicate_content",
                    "case_id": ",".join(cids),
                    "severity": STATUS_WARNING,
                    "check": label,
                    "detail": f"Identical {label} ({digest[:12]}...) across {cids} (cross_split={cross_split}; inspect manually).",
                }
            )

    logger.log(status, f"Duplicate content audit completed: matches={len(suspicious_matches)}")
    return {"status": status, "suspicious_matches": suspicious_matches}


def build_missing_modality_code_audit() -> dict[str, Any]:
    """Static summary of verified preprocessing and evaluation leakage/mismatch risks."""
    return {
        "status": STATUS_WARNING,
        "findings": [
            {
                "id": "MM-01",
                "classification": "indirect_preprocessing_dependence",
                "certainty": "CONFIRMED",
                "source": "data/preprocess_brats23.py#L30,L76-L85",
                "description": "crop_and_pad and Z-score nonzero_mask use np.any(imgs > 0, axis=0) across all 4 modalities jointly.",
                "proposed_solution": "Compute per-modality foreground masks during normalization or store raw affine/mask metadata without cross-modality support coupling.",
            },
            {
                "id": "MM-02",
                "classification": "deployment_mismatch_and_indirect_dependence",
                "certainty": "CONFIRMED",
                "source": "scripts/eval_15_subsets.py#L132-L142,L169; scripts/eval_hd95_and_qualitative.py#L102-L112,L136",
                "description": "Evaluation bounding-box crop is computed from unmasked img before multiplying by modality mask v_chunk.",
                "proposed_solution": "Compute evaluation bounding box strictly from (img * v) or evaluate on a deterministic full-volume grid.",
            },
            {
                "id": "MM-03",
                "classification": "direct_input_leakage",
                "certainty": "CONFIRMED_THEORETICAL_RISK",
                "source": "models/mc_mamba3d.py#L81-L91,L119",
                "description": "MCMamba3D.forward(x, v) does not internally enforce x = x * v; relies on caller masking.",
                "proposed_solution": "Enforce x = x * v[:, :, None, None, None] at entry of MCMamba3D.forward (scheduled Day 03).",
            },
            {
                "id": "MM-04",
                "classification": "deployment_mismatch",
                "certainty": "CONFIRMED",
                "source": "train.py#L21 vs scripts/eval_15_subsets.py#L206",
                "description": "Validation during training uses overlap=0.25 full-volume sliding window; post-hoc 15-subset eval uses overlap=0.0 bbox-cropped.",
                "proposed_solution": "Unify validation and benchmark inference under a single configurable evaluator (scheduled Day 07).",
            },
        ],
    }


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    """Writes a deterministic UTF-8 CSV file with headers even when rows are empty."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def evaluate_training_readiness(
    mode: str,
    overall_status: str,
    split_res: dict[str, Any],
    raw_res: dict[str, Any],
    raw_nifti_res: dict[str, Any],
    proc_res: dict[str, Any],
    recon_res: dict[str, Any],
) -> dict[str, Any]:
    """
    Determines whether the audited dataset state supports launching training.
    A skipped, sampled, fallback-NIfTI, or failed audit must never imply readiness.
    """
    reasons: list[str] = []

    if mode != "full":
        reasons.append(f"Audit mode is '{mode}'; full content verification ('full') is required for training readiness.")
    if overall_status == STATUS_FAIL:
        reasons.append("Overall audit status is FAIL.")

    for label, res in (
        ("splits", split_res),
        ("processed_npz", proc_res),
        ("reconciliation", recon_res),
    ):
        st = res.get("status")
        if st == STATUS_SKIPPED:
            reasons.append(f"Required check '{label}' was SKIPPED.")
        elif st == STATUS_FAIL:
            reasons.append(f"Required check '{label}' returned FAIL.")

    if proc_res.get("status") not in (STATUS_SKIPPED, STATUS_FAIL):
        if proc_res.get("total_discovered", 0) == 0:
            reasons.append("No processed NPZ files discovered.")
        if proc_res.get("is_sampled"):
            reasons.append(
                f"Processed NPZ audit was sampled ({proc_res.get('cases_inspected')}/{proc_res.get('total_discovered')} inspected)."
            )
        if proc_res.get("below_patch_size_cases", 0) > 0:
            reasons.append(
                f"{proc_res['below_patch_size_cases']} processed NPZ case(s) have spatial dimensions smaller than configured training patch size."
            )

    if raw_res.get("status") == STATUS_SKIPPED:
        reasons.append("Raw dataset audit was SKIPPED (raw-to-processed provenance unverified).")
    elif raw_res.get("status") == STATUS_FAIL:
        reasons.append("Raw inventory check returned FAIL.")

    if raw_nifti_res.get("status") == STATUS_SKIPPED:
        reasons.append("Raw NIfTI geometry/content check was SKIPPED.")
    else:
        if raw_nifti_res.get("is_sampled"):
            reasons.append(
                f"Raw NIfTI audit was sampled ({raw_nifti_res.get('cases_checked')}/{raw_nifti_res.get('cases_discovered')} inspected)."
            )
        if not raw_nifti_res.get("definitive_geometry_certified", False):
            reasons.append("Raw NIfTI geometry not definitively certified with nibabel backend.")

    ready = len(reasons) == 0
    if not ready:
        tr_status = "NOT_READY"
        requires_manual_review = True
        manual_review_note = "Training readiness gates failed or remain incomplete; resolve blocking reasons before training."
    elif overall_status == STATUS_WARNING:
        tr_status = "READY_WITH_WARNINGS"
        requires_manual_review = True
        manual_review_note = "Audit passed blocking checks with WARNINGs; manual review of all WARNING findings is required before launching training."
    else:
        tr_status = "READY"
        requires_manual_review = False
        manual_review_note = ""

    return {
        "status": tr_status,
        "ready": ready,
        "requires_manual_review": requires_manual_review,
        "manual_review_note": manual_review_note,
        "reasons": reasons,
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Renders human-readable audit_report.md from audit_summary.json payload."""
    tr = summary["training_readiness"]
    checks = summary["checks"]
    proc = checks["processed_npz"]
    rn = checks["raw_nifti"]
    lines = [
        "# BraTS 2023 Dataset Integrity Audit Report",
        "",
        f"- **Timestamp:** `{summary['timestamp']}`",
        f"- **Git Commit:** `{summary['git_commit']}`",
        f"- **Audit Mode:** `{summary['config']['mode']}`",
        f"- **Audit Scope:** `{summary['config']['scope']}` (status/readiness apply only to this scope)",
        f"- **Overall Status:** **`{summary['overall_status']}`**",
        f"- **Training Readiness:** **`{tr['status']}`**",
        f"- **Runtime (s):** `{summary['runtime_seconds']:.3f}`",
        "",
        "## Dataset Paths & Configuration",
        "",
        f"- **Raw Dir:** `{summary['paths']['raw_dir']}`",
        f"- **Processed Dir:** `{summary['paths']['processed_dir']}`",
        f"- **Splits Manifest:** `{summary['paths']['splits']}`",
        f"- **Output Dir:** `{summary['paths']['output_dir']}`",
        f"- **Required Training Patch Size:** `{tuple(summary['config']['patch_size'])}`",
        f"- **NIfTI Reader Backend Available:** `{'nibabel' if summary['environment']['has_nibabel'] else 'nifti1_stdlib_fallback'}`",
        "",
        "## Check Status Matrix",
        "",
        "| Check Domain | Status | Key Counts / Notes |",
        "|---|---|---|",
    ]
    lines.append(f"| Split Manifest (`B1`) | `{checks['splits']['status']}` | total={checks['splits'].get('total', '-')}, counts={checks['splits'].get('counts', '-')} |")
    lines.append(f"| Raw Inventory (`B2`) | `{checks['raw_inventory']['status']}` | total={checks['raw_inventory'].get('total_raw_cases', '-')}, complete={checks['raw_inventory'].get('complete_raw_cases', '-')} |")
    lines.append(f"| Raw Geometry (`B3`) | `{rn.get('geometry_status', rn['status'])}` | inspected={rn.get('cases_checked', '-')}/{rn.get('cases_discovered', '-')}, certified={rn.get('definitive_geometry_certified', False)} |")
    lines.append(f"| Raw MRI Content (`B4`) | `{rn.get('content_status', rn['status'])}` | valid={rn.get('valid_cases', '-')}, invalid={rn.get('invalid_cases', '-')}, empty_et={rn.get('empty_et_cases', '-')} |")
    lines.append(f"| Processed NPZ (`B5`) | `{proc['status']}` | discovered={proc.get('total_discovered', '-')}, inspected={proc.get('cases_inspected', '-')}, valid={proc.get('valid_processed', '-')}, invalid={proc.get('invalid_processed', '-')} |")
    lines.append(f"| Cohort Reconciliation (`B6`) | `{checks['reconciliation']['status']}` | union={checks['reconciliation'].get('union_count', '-')} |")
    lines.append(f"| Missing-Modality Audit (`B7`) | `{checks['missing_modality_code']['status']}` | static findings={len(checks['missing_modality_code']['findings'])} |")
    lines.append(f"| Duplicate Content (`B8`) | `{checks['duplicates']['status']}` | matches={len(checks['duplicates'].get('suspicious_matches', []))} |")
    archive = summary.get("archive_inventory")
    if archive is not None:
        lines.extend([
            "", "## Full archive inventory (not full archive certification)", "",
            f"- Raw: {archive['raw_total']}, complete: {archive['raw_complete']}, nested: {archive['nested_raw_cases']}; status: {archive['raw_inventory_status']}.",
            f"- Processed: {archive['processed_total']}, quick-invalid: {archive['processed_quick_invalid']}; quick status: {archive['processed_quick_status']}.",
            f"- Excluded raw IDs: {len(archive['excluded_raw_ids'])}; excluded processed IDs: {len(archive['excluded_processed_ids'])}.",
            f"- Excluded findings: {archive['excluded_issue_counts']}. See excluded_issues.csv.",
            f"- Nested raw case set exactly equals raw IDs outside frozen manifest: {archive['nested_matches_manifest_complement']}.",
            "- Excluded cases are NOT approved for training, validation, or testing. No identity mapping is inferred.",
            "- Archive inventory issues remain open even if the historical scope passes. Raw-to-processed numerical consistency and preprocessing leakage remain separate gates.",
        ])
    lines.extend(
        [
            "",
            "## Training Readiness Assessment",
            "",
            f"- **Status:** `{tr['status']}`",
            f"- **Requires Manual Review Before Training:** `{tr['requires_manual_review']}`",
        ]
    )
    if tr.get("manual_review_note"):
        lines.append(f"- **Review Requirement:** {tr['manual_review_note']}")
    if tr["reasons"]:
        for r in tr["reasons"]:
            lines.append(f"- Blocking / Limiting Reason: {r}")
    elif tr["status"] == "READY_WITH_WARNINGS":
        lines.append("- Blocking gates passed, but WARNING findings require manual inspection prior to training.")
    else:
        lines.append("- All full-coverage, split, NPZ, and nibabel-certified raw geometry gates passed.")

    lines.extend(
        [
            "",
            "## Verification Boundary & Normalization Notes",
            "",
            "- **NIfTI Backend Boundary:** Definitive clinical geometry certification requires `nibabel`. The pure-Python NIfTI-1 fallback reader supports synthetic development tests only and cannot independently certify clinical geometry or full dataset readiness.",
            "- **Normalization Thresholds:** Heuristic sanity warning thresholds (`|mean| <= {mean_abs_warn}`, `{std_min_warn} <= std <= {std_max_warn}`, `max_abs <= {max_abs_warn}`) check standardized Z-score behavior rather than universal clinical intensity bounds.".format(**summary["config"]["norm_thresholds"]),
            "- **Raw-to-Processed Numerical Consistency:** Separate pending verification task (not performed by structural/content audit alone).",
            "",
            "## 989 vs. 1,251 Case Discrepancy",
            "",
            f"- **Status:** `{(archive['cohort_discrepancy'] if archive else checks['reconciliation'].get('discrepancy_989_vs_1251', {})).get('status', STATUS_NOT_VERIFIED)}`",
            f"- **Note:** {(archive['cohort_discrepancy'] if archive else checks['reconciliation'].get('discrepancy_989_vs_1251', {})).get('note', 'Not evaluated.')}",
            "",
            "## Issue Counts by Severity",
            "",
            f"- `FAIL`: {summary['issue_counts']['FAIL']}",
            f"- `WARNING`: {summary['issue_counts']['WARNING']}",
            "",
            "## Exit Codes",
            "",
            "- `0`: Completed without `FAIL` findings.",
            "- `1`: Fatal execution/configuration error.",
            "- `2`: One or more dataset integrity checks returned `FAIL`.",
            "",
        ]
    )
    return "\n".join(lines)


def scope_raw_inventory(raw: dict[str, Any], ids: set[str], issues: list[dict[str, Any]]) -> dict[str, Any]:
    """Create an explicit manifest-only view, without changing the global inventory."""
    if "all_raw_ids" not in raw:
        return dict(raw)
    result = dict(raw)
    result["all_raw_ids"] = sorted(set(raw["all_raw_ids"]) & ids)
    result["inventory_rows"] = [r for r in raw["inventory_rows"] if r["case_id"] in ids]
    result["complete_cases_map"] = {k: v for k, v in raw["complete_cases_map"].items() if k in ids}
    for key in ("incomplete_raw_cases", "duplicate_mod_cases", "filename_mismatch_cases", "nested_modality_case_ids"):
        result[key] = sorted(set(raw.get(key, [])) & ids)
    result["total_raw_cases"] = len(result["all_raw_ids"])
    result["complete_raw_cases"] = len(result["complete_cases_map"])
    severities = {i["severity"] for i in issues}
    result["status"] = STATUS_FAIL if STATUS_FAIL in severities else (
        STATUS_WARNING if STATUS_WARNING in severities else STATUS_PASS)
    missing = sorted(ids - set(result["complete_cases_map"]))
    for cid in missing:
        issues.append(dict(category="raw_inventory", case_id=cid, severity=STATUS_FAIL,
                           check="scope_missing_complete_raw", detail="Manifest case is absent or not identity-verified."))
    if missing:
        result["status"] = STATUS_FAIL
    return result


def run_audit(args: argparse.Namespace) -> int:
    """Executes all configured dataset audit phases and writes reports."""
    t0 = time.time()
    logger = AuditLogger()
    repo_root = Path(__file__).resolve().parent.parent

    out_dir = Path(args.output_dir)

    raw_dir = Path(args.raw_dir) if args.raw_dir else None
    proc_dir = Path(args.processed_dir) if args.processed_dir else None
    splits_explicitly_supplied = args.splits is not None
    splits_path = (
        Path(args.splits)
        if splits_explicitly_supplied
        else (proc_dir / "splits.json" if proc_dir and (proc_dir / "splits.json").exists() else None)
    )

    expected_counts = dict(total=args.expected_total, train=args.expected_train,
                           val=args.expected_val, test=args.expected_test)
    scope_ids = None
    if args.scope == "manifest":
        if (args.mode == "manifest" or raw_dir is None or proc_dir is None or
                not splits_explicitly_supplied or not args.expected_splits_sha256):
            raise ValueError("Manifest scope requires quick/full mode, raw/processed paths, explicit splits and --expected-splits-sha256.")
        if sha256_file(splits_path).lower() != args.expected_splits_sha256.lower():
            raise ValueError("Frozen split SHA-256 mismatch; refusing manifest-scoped audit.")
        preflight = audit_splits(splits_path, True, None, None, args.seed, expected_counts, [], logger)
        if preflight["status"] == STATUS_FAIL or not preflight.get("all_manifest_ids"):
            raise ValueError("Invalid split manifest; refusing to select a cohort.")
        if preflight["counts"] != {k: expected_counts[k] for k in ("train", "val", "test")} or preflight["total"] != expected_counts["total"]:
            raise ValueError("Frozen manifest counts differ from declared counts.")
        scope_ids = set(preflight["all_manifest_ids"])

    # Prevent writing audit files inside input data directories.
    out_resolved = out_dir.resolve()
    for source in (raw_dir, proc_dir):
        if source is not None and (out_resolved == source.resolve() or source.resolve() in out_resolved.parents):
            raise ValueError("Output directory must be outside raw and processed datasets.")
    out_dir.mkdir(parents=True, exist_ok=True)

    patch_size = tuple(int(x) for x in args.patch_size)
    norm_thresholds = {
        "mean_abs_warn": float(args.norm_mean_abs_warn),
        "std_min_warn": float(args.norm_std_min_warn),
        "std_max_warn": float(args.norm_std_max_warn),
        "max_abs_warn": float(args.norm_max_abs_warn),
    }

    logger.log("INFO", f"Starting dataset audit (mode={args.mode}, has_nibabel={HAS_NIBABEL}, patch_size={patch_size})")

    data_issues: list[dict[str, Any]] = []
    geometry_issues: list[dict[str, Any]] = []
    label_issues: list[dict[str, Any]] = []

    global_raw_issues: list[dict[str, Any]] = []
    global_proc_issues: list[dict[str, Any]] = []
    excluded_issues: list[dict[str, Any]] = []
    global_raw = None
    global_proc = None
    if scope_ids is not None:
        global_raw = audit_raw_inventory(raw_dir, global_raw_issues, logger)
        # Retain the entire raw inventory and all raw findings, including excluded cases.
        outside_raw = set(global_raw.get("all_raw_ids", [])) - scope_ids
        excluded_issues.extend(i for i in global_raw_issues if i["case_id"] in outside_raw)
        data_issues.extend(i for i in global_raw_issues if i["case_id"] not in outside_raw)
        raw_res = scope_raw_inventory(global_raw, scope_ids, data_issues)
        # Quick inventory checks for ALL processed archives, not only selected cases.
        global_proc = audit_processed_npz(proc_dir, "quick", None, patch_size, norm_thresholds,
                                         False, False, [], global_proc_issues, logger)
        outside_proc = set(global_proc.get("all_processed_ids", [])) - scope_ids
        excluded_issues.extend(i for i in global_proc_issues if i["case_id"] in outside_proc)
        # Global I/O errors (not assigned to an excluded ID) must never be hidden.
        data_issues.extend(i for i in global_proc_issues if i["case_id"] not in outside_proc
                           and i["case_id"] not in scope_ids)
        if outside_raw or outside_proc:
            data_issues.append(dict(category="audit_scope", case_id="-", severity=STATUS_WARNING,
                                    check="manifest_scope_exclusions",
                                    detail=f"Only frozen manifest cohort is eligible; excluded raw={len(outside_raw)}, processed={len(outside_proc)}. See archive inventory and excluded_issues.csv."))
    else:
        raw_res = audit_raw_inventory(raw_dir, data_issues, logger) if args.mode != "manifest" else {"status": STATUS_SKIPPED, "reason": "mode=manifest"}

    raw_nifti_res = audit_raw_nifti_content_and_geometry(
        complete_cases=raw_res.get("complete_cases_map", {}),
        mode=args.mode,
        affine_atol=args.affine_atol,
        spacing_atol=args.spacing_atol,
        expected_spacing=tuple(args.expected_spacing),
        max_cases=args.max_cases,
        require_nibabel=args.require_nibabel,
        geometry_issues=geometry_issues,
        label_issues=label_issues,
        data_issues=data_issues,
        logger=logger,
    )

    proc_res = audit_processed_npz(
        processed_dir=proc_dir,
        mode=args.mode,
        max_cases=args.max_cases,
        patch_size=patch_size,
        norm_thresholds=norm_thresholds,
        hash_duplicates=args.hash_duplicates,
        array_fingerprints=args.array_fingerprints,
        label_issues=label_issues,
        data_issues=data_issues,
        logger=logger,
        include_ids=scope_ids,
    )

    proc_id_set = set(proc_res["all_processed_ids"]) if "all_processed_ids" in proc_res else None
    comp_raw_set = set(raw_res["complete_cases_map"].keys()) if "complete_cases_map" in raw_res else None

    split_res = audit_splits(
        splits_path=splits_path,
        splits_explicitly_supplied=splits_explicitly_supplied,
        processed_ids=proc_id_set,
        complete_raw_ids=comp_raw_set,
        seed=args.seed,
        expected_counts={
            "total": args.expected_total,
            "train": args.expected_train,
            "val": args.expected_val,
            "test": args.expected_test,
        },
        issues=data_issues,
        logger=logger,
    )

    if scope_ids is not None and (split_res.get("sha256", "").lower() != args.expected_splits_sha256.lower()
                                  or set(split_res.get("all_manifest_ids", [])) != scope_ids):
        data_issues.append(dict(category="audit_scope", case_id="-", severity=STATUS_FAIL,
                                check="scope_manifest_changed", detail="Frozen manifest changed during audit."))
    recon_res = reconcile_cohort(
        raw_res=raw_res,
        proc_res=proc_res,
        split_res=split_res,
        expected_total=args.expected_total,
        issues=data_issues,
        logger=logger,
    )

    dup_res = audit_duplicates(
        raw_res=raw_res,
        proc_res=proc_res,
        split_res=split_res,
        hash_duplicates=args.hash_duplicates,
        array_fingerprints=args.array_fingerprints,
        issues=data_issues,
        logger=logger,
    )

    mm_code_res = build_missing_modality_code_audit()
    archive = None
    if scope_ids is not None:
        archive_recon = reconcile_cohort(global_raw, global_proc, split_res, args.expected_total, [], logger)
        archive = {
            "scope": "full archive inventory only; excluded cases NOT certified",
            "raw_inventory_status": global_raw["status"],
            "raw_total": global_raw.get("total_raw_cases", 0),
            "raw_complete": global_raw.get("complete_raw_cases", 0),
            "nested_raw_cases": len(global_raw.get("nested_modality_case_ids", [])),
            "processed_quick_status": global_proc["status"],
            "processed_total": global_proc.get("total_discovered", 0),
            "processed_quick_invalid": global_proc.get("invalid_processed", 0),
            "excluded_raw_ids": sorted(outside_raw),
            "excluded_processed_ids": sorted(outside_proc),
            "excluded_issue_counts": {st: sum(i["severity"] == st for i in excluded_issues)
                                       for st in (STATUS_FAIL, STATUS_WARNING)},
            "cohort_discrepancy": archive_recon["discrepancy_989_vs_1251"],
            "nested_matches_manifest_complement": bool(global_raw.get("all_raw_ids")) and
                set(global_raw.get("nested_modality_case_ids", [])) == outside_raw and
                scope_ids <= set(global_raw["all_raw_ids"]),
        }

    all_issues = data_issues + geometry_issues + label_issues
    fail_count = sum(1 for i in all_issues if i.get("severity") == STATUS_FAIL)
    warn_count = sum(1 for i in all_issues if i.get("severity") == STATUS_WARNING)

    statuses = [
        split_res["status"],
        raw_res["status"],
        raw_nifti_res["status"],
        proc_res["status"],
        recon_res["status"],
        dup_res["status"],
    ]
    if fail_count > 0 or STATUS_FAIL in statuses:
        overall_status = STATUS_FAIL
    elif warn_count > 0 or STATUS_WARNING in statuses:
        overall_status = STATUS_WARNING
    elif all(s == STATUS_SKIPPED for s in statuses):
        overall_status = STATUS_SKIPPED
    else:
        overall_status = STATUS_PASS

    training_readiness = evaluate_training_readiness(
        mode=args.mode,
        overall_status=overall_status,
        split_res=split_res,
        raw_res=raw_res,
        raw_nifti_res=raw_nifti_res,
        proc_res=proc_res,
        recon_res=recon_res,
    )

    raw_summary = {k: v for k, v in raw_res.items() if k not in ("inventory_rows", "complete_cases_map", "all_raw_ids")}
    proc_summary = {
        k: v
        for k, v in proc_res.items()
        if k not in ("inventory_rows", "all_processed_ids", "inspected_processed_ids", "uninspected_processed_ids", "valid_processed_ids", "invalid_processed_ids", "below_patch_size_ids", "file_hashes", "array_hashes")
    }
    recon_summary = {k: v for k, v in recon_res.items() if k != "rows"}
    split_summary = {k: v for k, v in split_res.items() if k not in ("all_manifest_ids", "id_to_split")}

    runtime_sec = time.time() - t0
    summary = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": get_git_commit(repo_root),
        "overall_status": overall_status,
        "training_readiness": training_readiness,
        "runtime_seconds": round(runtime_sec, 4),
        "environment": {
            "python": sys.version.split()[0],
            "platform": sys.platform,
            "has_nibabel": HAS_NIBABEL,
        },
        "config": {
            "mode": args.mode,
            "scope": args.scope,
            "expected_splits_sha256": args.expected_splits_sha256,
            "seed": args.seed,
            "patch_size": list(patch_size),
            "norm_thresholds": norm_thresholds,
            "require_nibabel": args.require_nibabel,
            "expected_counts": {
                "total": args.expected_total,
                "train": args.expected_train,
                "val": args.expected_val,
                "test": args.expected_test,
            },
            "affine_atol": args.affine_atol,
            "spacing_atol": args.spacing_atol,
            "expected_spacing": list(args.expected_spacing),
            "hash_duplicates": args.hash_duplicates,
            "array_fingerprints": args.array_fingerprints,
            "max_cases": args.max_cases,
        },
        "paths": {
            "raw_dir": str(raw_dir) if raw_dir else None,
            "processed_dir": str(proc_dir) if proc_dir else None,
            "splits": str(splits_path) if splits_path else None,
            "output_dir": str(out_dir),
        },
        "issue_counts": {"FAIL": fail_count, "WARNING": warn_count},
        "archive_inventory": archive,
        "checks": {
            "splits": split_summary,
            "raw_inventory": raw_summary,
            "raw_nifti": raw_nifti_res,
            "processed_npz": proc_summary,
            "reconciliation": recon_summary,
            "missing_modality_code": mm_code_res,
            "duplicates": dup_res,
        },
    }

    (out_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "split_integrity.json").write_text(json.dumps(split_summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "audit_report.md").write_text(render_markdown_report(summary), encoding="utf-8")

    raw_fields = ["case_id", "subject_prefix", "has_t1", "has_t1c", "has_t2", "has_flair", "has_seg", "is_complete", "duplicate_keys", "filename_mismatch_count", "unrecognized_count", "empty_file_count", "dir_count", "case_dir", "nested_modality_dir_count"]
    write_csv(out_dir / "raw_inventory.csv", raw_fields, raw_res.get("inventory_rows", []))
    if archive is not None:
        write_csv(out_dir / "raw_inventory_all.csv", raw_fields, global_raw.get("inventory_rows", []))
        write_csv(out_dir / "processed_inventory_all_quick.csv",
                  ["case_id", "file_name", "size_bytes", "inspected", "image_shape", "label_shape", "image_dtype", "label_dtype", "valid"],
                  global_proc.get("inventory_rows", []))
        write_csv(out_dir / "excluded_issues.csv", ["category", "case_id", "severity", "check", "detail"], excluded_issues)
        write_csv(out_dir / "cohort_reconciliation_all.csv",
                  ["case_id", "subject_prefix", "subject_session_count", "raw_present", "raw_complete", "processed_present", "processed_valid", "manifest_split", "reconciliation_status", "notes"],
                  archive_recon.get("rows", []))
    write_csv(
        out_dir / "processed_inventory.csv",
        [
            "case_id", "file_name", "size_bytes", "inspected", "image_shape", "label_shape",
            "image_dtype", "label_dtype", "nan_count", "inf_count", "zero_channels",
            "constant_channels", "suspicious_norm", "fg_voxels", "bg_zero_frac",
            "wt_voxels", "et_voxels", "ch_mins", "ch_maxs", "ch_means", "ch_stds",
            "sha256", "array_fingerprint", "valid",
        ],
        proc_res.get("inventory_rows", []),
    )
    write_csv(
        out_dir / "geometry_issues.csv",
        ["source", "case_id", "modality", "severity", "issue_type", "detail"],
        geometry_issues,
    )
    write_csv(
        out_dir / "label_issues.csv",
        ["source", "case_id", "severity", "issue_type", "detail"],
        label_issues,
    )
    write_csv(
        out_dir / "data_integrity_issues.csv",
        ["category", "case_id", "severity", "check", "detail"],
        data_issues,
    )
    write_csv(
        out_dir / "cohort_reconciliation.csv",
        ["case_id", "subject_prefix", "subject_session_count", "raw_present", "raw_complete", "processed_present", "processed_valid", "manifest_split", "reconciliation_status", "notes"],
        recon_res.get("rows", []),
    )

    logger.log("INFO", f"Audit finished: overall_status={overall_status}, training_readiness={training_readiness['status']}, fail={fail_count}, warn={warn_count}, runtime={runtime_sec:.3f}s")
    logger.write(out_dir / "audit_log.txt")

    return EXIT_AUDIT_FAIL if overall_status == STATUS_FAIL else EXIT_OK


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only BraTS 2023 dataset integrity auditor (Exit codes: 0=no FAIL, 1=execution error, 2=integrity FAIL)."
    )
    parser.add_argument("--raw-dir", type=str, default=None, help="Path to raw BraTS 2023 NIfTI directory")
    parser.add_argument("--processed-dir", type=str, default=None, help="Path to preprocessed NPZ directory")
    parser.add_argument("--splits", type=str, default=None, help="Path to splits.json (auto-detected in processed-dir if omitted)")
    parser.add_argument("--output-dir", type=str, default="dataset_audit", help="Directory to write audit reports")
    parser.add_argument("--mode", choices=["manifest", "quick", "full"], default="full", help="Audit depth mode")
    parser.add_argument("--scope", choices=["all", "manifest"], default="all",
                        help="Default audits every discovered case; manifest scope verifies the frozen manifest cohort and reports excluded archive findings separately.")
    parser.add_argument("--expected-splits-sha256", help="Required frozen split SHA-256 with --scope manifest")
    parser.add_argument("--seed", type=int, default=42, help="Expected split RNG seed")
    parser.add_argument("--patch-size", type=int, nargs=3, default=[96, 96, 96], help="Required minimum spatial patch dimensions (D H W)")
    parser.add_argument("--require-nibabel", action="store_true", help="Fail if production nibabel NIfTI backend is unavailable")
    parser.add_argument("--norm-mean-abs-warn", type=float, default=1.0, help="Heuristic warning threshold for |foreground mean| on standardized NPZ")
    parser.add_argument("--norm-std-min-warn", type=float, default=0.2, help="Heuristic warning threshold for minimum foreground std on standardized NPZ")
    parser.add_argument("--norm-std-max-warn", type=float, default=5.0, help="Heuristic warning threshold for maximum foreground std on standardized NPZ")
    parser.add_argument("--norm-max-abs-warn", type=float, default=50.0, help="Heuristic warning threshold for max(|intensity|) on standardized NPZ")
    parser.add_argument("--expected-total", type=int, default=989)
    parser.add_argument("--expected-train", type=int, default=692)
    parser.add_argument("--expected-val", type=int, default=98)
    parser.add_argument("--expected-test", type=int, default=199)
    parser.add_argument("--affine-atol", type=float, default=1e-4)
    parser.add_argument("--spacing-atol", type=float, default=1e-4)
    parser.add_argument("--expected-spacing", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    parser.add_argument("--hash-duplicates", action="store_true", help="Enable optional streaming SHA-256 duplicate content audit")
    parser.add_argument("--array-fingerprints", action="store_true", help="Enable optional decoded-array fingerprint check in full mode")
    parser.add_argument("--max-cases", type=int, default=None, help="Optional cap on raw/processed cases deeply inspected (full inventory still discovered)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    try:
        args = parser.parse_args(argv)
        return run_audit(args)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_ERROR
    except Exception as exc:
        print(f"FATAL AUDIT ERROR: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())

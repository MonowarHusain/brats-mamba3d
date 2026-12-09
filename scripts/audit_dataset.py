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


def classify_raw_filename(filename: str) -> str | None:
    """Classifies a raw NIfTI filename using exact data/preprocess_brats23.py rules."""
    flow = filename.lower()
    if flow.endswith(SEG_ALIASES):
        return "seg"
    for mod_key, suffixes in MOD_RULES:
        if flow.endswith(suffixes):
            return mod_key
    return None


def audit_splits(
    splits_path: Path | None,
    processed_ids: set[str] | None,
    complete_raw_ids: set[str] | None,
    seed: int,
    expected_counts: dict[str, int],
    issues: list[dict[str, Any]],
    logger: AuditLogger,
) -> dict[str, Any]:
    """Audits splits.json structure, uniqueness, disjointness, naming, and determinism."""
    if splits_path is None:
        logger.log(STATUS_SKIPPED, "Split manifest verification skipped (--splits not provided and not found).")
        return {"status": STATUS_SKIPPED, "reason": "splits.json path not provided or unavailable"}

    if not splits_path.exists():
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
        logger.log(STATUS_SKIPPED, f"Raw directory not found at {raw_dir}; skipping.")
        return {"status": STATUS_SKIPPED, "path": str(raw_dir), "reason": "directory does not exist"}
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
    non_gli_dirs: list[str] = []
    non_gli_files: list[str] = []

    for root_str, subdirs, files in os.walk(str(raw_dir)):
        root_path = Path(root_str)
        rel_parts = root_path.relative_to(raw_dir).parts if root_path != raw_dir else ()
        gli_parts = [p for p in rel_parts if p.startswith("BraTS-GLI-")]
        if not gli_parts:
            if files:
                non_gli_files.extend(str(root_path / f) for f in files)
            elif root_path != raw_dir and not subdirs:
                non_gli_dirs.append(str(root_path))
            continue

        case_id = gli_parts[-1]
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

            key = classify_raw_filename(fname)
            if key is None:
                unrecognized_in_case[case_id].append(fname)
            else:
                case_files[case_id][key].append(fpath)

    inventory_rows: list[dict[str, Any]] = []
    complete_cases: dict[str, dict[str, Path]] = {}
    incomplete_case_ids: list[str] = []
    duplicate_mod_cases: list[str] = []
    status = STATUS_PASS

    all_case_ids = sorted(set(case_files.keys()) | set(unrecognized_in_case.keys()) | set(empty_files.keys()))
    for cid in all_case_ids:
        fmap = case_files[cid]
        missing = [k for k in ALL_RAW_KEYS if len(fmap[k]) == 0]
        dups = [k for k in ALL_RAW_KEYS if len(fmap[k]) > 1]
        unrec = unrecognized_in_case.get(cid, [])
        empties = empty_files.get(cid, [])
        dirs = sorted(str(d) for d in case_dirs[cid])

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

        if empties:
            status = STATUS_FAIL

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

        is_complete = (len(missing) == 0) and (len(empties) == 0)
        if is_complete:
            # Take sorted first path deterministically if duplicate exists (dup already flagged FAIL)
            complete_cases[cid] = {k: sorted(fmap[k])[0] for k in ALL_RAW_KEYS}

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
                "unrecognized_count": len(unrec),
                "empty_file_count": len(empties),
                "dir_count": len(dirs),
                "case_dir": dirs[0] if dirs else "",
            }
        )

    logger.log(
        status,
        f"Raw inventory completed: total_cases={len(all_case_ids)}, complete={len(complete_cases)}, "
        f"incomplete={len(incomplete_case_ids)}, duplicate_mod_cases={len(duplicate_mod_cases)}, non_gli_files={len(non_gli_files)}",
    )
    return {
        "status": status,
        "path": str(raw_dir),
        "total_raw_cases": len(all_case_ids),
        "complete_raw_cases": len(complete_cases),
        "incomplete_raw_cases": incomplete_case_ids,
        "duplicate_mod_cases": duplicate_mod_cases,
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

    load_data = mode == "full"
    case_ids = sorted(complete_cases.keys())
    if max_cases is not None:
        case_ids = case_ids[:max_cases]

    backends_used: set[str] = set()
    geom_status = STATUS_PASS
    content_status = STATUS_PASS if load_data else STATUS_SKIPPED
    empty_et_cases = 0
    empty_wt_cases = 0
    raw_label_4_cases = 0

    for cid in case_ids:
        fmap = complete_cases[cid]
        ref_meta: dict[str, Any] | None = None
        for key in ALL_RAW_KEYS:
            fpath = fmap[key]
            try:
                info = read_nifti(fpath, load_data=load_data)
            except Exception as exc:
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
                    if not np.isfinite(arr).all():
                        content_status = STATUS_FAIL
                        label_issues.append(
                            {
                                "source": "raw_nifti",
                                "case_id": cid,
                                "severity": STATUS_FAIL,
                                "issue_type": "non_finite_seg",
                                "detail": "Segmentation contains NaN/Inf values.",
                            }
                        )
                    uniq_vals = set(int(v) for v in np.unique(arr))
                    if 4 in uniq_vals:
                        raw_label_4_cases += 1
                    invalid_vals = sorted(uniq_vals - EXPECTED_RAW_LABELS)
                    if invalid_vals:
                        content_status = STATUS_FAIL
                        label_issues.append(
                            {
                                "source": "raw_nifti",
                                "case_id": cid,
                                "severity": STATUS_FAIL,
                                "issue_type": "invalid_raw_label",
                                "detail": f"Unexpected raw seg labels {invalid_vals}; allowed {sorted(EXPECTED_RAW_LABELS)}",
                            }
                        )
                    wt_count = int(np.sum(arr > 0))
                    et_count = int(np.sum((arr == 3) | (arr == 4)))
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
                                "detail": "Raw segmentation has zero tumor voxels (WT=0).",
                            }
                        )
                    if et_count == 0:
                        empty_et_cases += 1
                else:
                    n_nan = int(np.isnan(arr).sum())
                    n_inf = int(np.isinf(arr).sum())
                    if n_nan > 0 or n_inf > 0:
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

    logger.log(
        geom_status,
        f"Raw NIfTI geometry check ({len(case_ids)} cases, backends={sorted(backends_used)}): {geom_status}",
    )
    if load_data:
        logger.log(
            content_status,
            f"Raw NIfTI content check: {content_status} (empty_et={empty_et_cases}, empty_wt={empty_wt_cases}, raw_label_4={raw_label_4_cases})",
        )
    return {
        "status": STATUS_FAIL if STATUS_FAIL in (geom_status, content_status) else (STATUS_WARNING if STATUS_WARNING in (geom_status, content_status) else STATUS_PASS),
        "geometry_status": geom_status,
        "content_status": content_status,
        "cases_checked": len(case_ids),
        "backends_used": sorted(backends_used),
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
    hash_duplicates: bool,
    array_fingerprints: bool,
    label_issues: list[dict[str, Any]],
    data_issues: list[dict[str, Any]],
    logger: AuditLogger,
) -> dict[str, Any]:
    """Validates processed NPZ files one-by-one using allow_pickle=False."""
    if processed_dir is None:
        logger.log(STATUS_SKIPPED, "Processed NPZ audit skipped (--processed-dir not provided).")
        return {"status": STATUS_SKIPPED, "reason": "processed_dir not provided"}
    if not processed_dir.exists():
        logger.log(STATUS_SKIPPED, f"Processed directory not found at {processed_dir}; skipping.")
        return {"status": STATUS_SKIPPED, "path": str(processed_dir), "reason": "directory does not exist"}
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

    npz_files = sorted(processed_dir.glob("*.npz"))
    if max_cases is not None:
        npz_files = npz_files[:max_cases]

    inventory_rows: list[dict[str, Any]] = []
    valid_ids: set[str] = set()
    invalid_ids: set[str] = set()
    all_ids: list[str] = []
    file_hashes: dict[str, list[str]] = defaultdict(list)
    array_hashes: dict[str, list[str]] = defaultdict(list)

    status = STATUS_PASS
    empty_et_cases = 0
    empty_wt_cases = 0
    load_arrays = mode == "full"

    for npz_path in npz_files:
        cid = npz_path.stem
        all_ids.append(cid)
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
        fg_voxels = 0
        et_voxels = 0
        wt_voxels = 0
        ch_means: list[str] = []
        ch_stds: list[str] = []
        arr_fp = ""

        if mode == "manifest":
            inventory_rows.append({"case_id": cid, "file_name": npz_path.name, "size_bytes": npz_path.stat().st_size, "valid": 1})
            valid_ids.add(cid)
            continue

        try:
            if not load_arrays:
                # Quick mode: inspect archive headers without allocating full voxel arrays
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
                        for c in range(4):
                            ch = img_f32[c]
                            if np.all(ch == 0):
                                zero_channels.append(c)
                            nz = ch[fg_mask] if fg_voxels > 0 else ch
                            finite_nz = nz[np.isfinite(nz)]
                            if finite_nz.size > 0:
                                ch_means.append(f"{float(finite_nz.mean()):.4f}")
                                ch_stds.append(f"{float(finite_nz.std()):.4f}")
                            else:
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

                    uniq_lbl = set(int(v) for v in np.unique(lbl))
                    bad_lbl = sorted(uniq_lbl - EXPECTED_PROCESSED_LABELS)
                    if bad_lbl:
                        case_ok = False
                        status = STATUS_FAIL
                        label_issues.append(
                            {
                                "source": "processed_npz",
                                "case_id": cid,
                                "severity": STATUS_FAIL,
                                "issue_type": "invalid_processed_label",
                                "detail": f"Unexpected processed labels {bad_lbl}; allowed {sorted(EXPECTED_PROCESSED_LABELS)}",
                            }
                        )

                    wt_voxels = int(np.sum(lbl > 0))
                    et_voxels = int(np.sum(lbl == 3))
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
            elif any(d < m for d, m in zip(img_shape[1:], MIN_PATCH_SHAPE)):
                if status == STATUS_PASS:
                    status = STATUS_WARNING
                data_issues.append(
                    {
                        "category": "processed_npz",
                        "case_id": cid,
                        "severity": STATUS_WARNING,
                        "check": "npz_min_spatial_shape",
                        "detail": f"Spatial dims {img_shape[1:]} smaller than patch size {MIN_PATCH_SHAPE}.",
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
                "image_shape": "x".join(map(str, img_shape)),
                "label_shape": "x".join(map(str, lbl_shape)),
                "image_dtype": img_dtype,
                "label_dtype": lbl_dtype,
                "nan_count": nan_count,
                "inf_count": inf_count,
                "zero_channels": ";".join(map(str, zero_channels)),
                "fg_voxels": fg_voxels,
                "wt_voxels": wt_voxels,
                "et_voxels": et_voxels,
                "ch_means": ";".join(ch_means),
                "ch_stds": ";".join(ch_stds),
                "sha256": file_sha,
                "array_fingerprint": arr_fp,
                "valid": int(case_ok),
            }
        )

    logger.log(
        status,
        f"Processed NPZ audit ({mode}): total={len(npz_files)}, valid={len(valid_ids)}, invalid={len(invalid_ids)}",
    )
    return {
        "status": status,
        "path": str(processed_dir),
        "total_processed": len(npz_files),
        "valid_processed": len(valid_ids),
        "invalid_processed": len(invalid_ids),
        "all_processed_ids": all_ids,
        "valid_processed_ids": sorted(valid_ids),
        "invalid_processed_ids": sorted(invalid_ids),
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
    raw_available = raw_res.get("status") not in (STATUS_SKIPPED,)
    proc_available = proc_res.get("status") not in (STATUS_SKIPPED,)
    split_available = split_res.get("status") not in (STATUS_SKIPPED,) and "all_manifest_ids" in split_res

    if not (raw_available or proc_available or split_available):
        logger.log(STATUS_SKIPPED, "Cohort reconciliation skipped (no raw, processed, or split inputs available).")
        return {"status": STATUS_SKIPPED, "rows": [], "discrepancy_status": STATUS_NOT_VERIFIED}

    raw_all = set(raw_res.get("all_raw_ids", [])) if raw_available else set()
    raw_complete = set(raw_res.get("complete_cases_map", {}).keys()) if raw_available else set()
    raw_dups = set(raw_res.get("duplicate_mod_cases", [])) if raw_available else set()
    proc_all = set(proc_res.get("all_processed_ids", [])) if proc_available else set()
    proc_valid = set(proc_res.get("valid_processed_ids", [])) if proc_available else set()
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

    for cid in union_ids:
        in_raw = cid in raw_all
        in_raw_comp = cid in raw_complete
        in_proc = cid in proc_all
        in_proc_valid = cid in proc_valid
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
        if in_proc and not in_proc_valid:
            notes.append("invalid_processed_npz")
        if split_available and not split_name:
            notes.append("absent_from_splits_json")

        rec_status = STATUS_PASS
        if "invalid_processed_npz" in notes or ("missing_processed_npz" in notes and split_name):
            rec_status = STATUS_FAIL
        elif notes:
            rec_status = STATUS_WARNING

        rows.append(
            {
                "case_id": cid,
                "subject_prefix": extract_subject_prefix(cid),
                "subject_session_count": subj_counter[extract_subject_prefix(cid)],
                "raw_present": int(in_raw) if raw_available else "SKIPPED",
                "raw_complete": int(in_raw_comp) if raw_available else "SKIPPED",
                "processed_present": int(in_proc) if proc_available else "SKIPPED",
                "processed_valid": int(in_proc_valid) if proc_available else "SKIPPED",
                "manifest_split": split_name if split_available else "SKIPPED",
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


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Renders human-readable audit_report.md from audit_summary.json payload."""
    lines = [
        "# BraTS 2023 Dataset Integrity Audit Report",
        "",
        f"- **Timestamp:** `{summary['timestamp']}`",
        f"- **Git Commit:** `{summary['git_commit']}`",
        f"- **Audit Mode:** `{summary['config']['mode']}`",
        f"- **Overall Status:** **`{summary['overall_status']}`**",
        f"- **Runtime (s):** `{summary['runtime_seconds']:.3f}`",
        "",
        "## Dataset Paths & Configuration",
        "",
        f"- **Raw Dir:** `{summary['paths']['raw_dir']}`",
        f"- **Processed Dir:** `{summary['paths']['processed_dir']}`",
        f"- **Splits Manifest:** `{summary['paths']['splits']}`",
        f"- **Output Dir:** `{summary['paths']['output_dir']}`",
        f"- **NIfTI Reader Backend Available:** `{'nibabel' if summary['environment']['has_nibabel'] else 'nifti1_stdlib_fallback'}`",
        "",
        "## Check Status Matrix",
        "",
        "| Check Domain | Status | Key Counts / Notes |",
        "|---|---|---|",
    ]
    checks = summary["checks"]
    lines.append(f"| Split Manifest (`B1`) | `{checks['splits']['status']}` | total={checks['splits'].get('total', '-')}, counts={checks['splits'].get('counts', '-')} |")
    lines.append(f"| Raw Inventory (`B2`) | `{checks['raw_inventory']['status']}` | total={checks['raw_inventory'].get('total_raw_cases', '-')}, complete={checks['raw_inventory'].get('complete_raw_cases', '-')} |")
    lines.append(f"| Raw Geometry (`B3`) | `{checks['raw_nifti'].get('geometry_status', checks['raw_nifti']['status'])}` | checked={checks['raw_nifti'].get('cases_checked', '-')} |")
    lines.append(f"| Raw MRI Content (`B4`) | `{checks['raw_nifti'].get('content_status', checks['raw_nifti']['status'])}` | empty_et={checks['raw_nifti'].get('empty_et_cases', '-')} |")
    lines.append(f"| Processed NPZ (`B5`) | `{checks['processed_npz']['status']}` | total={checks['processed_npz'].get('total_processed', '-')}, valid={checks['processed_npz'].get('valid_processed', '-')} |")
    lines.append(f"| Cohort Reconciliation (`B6`) | `{checks['reconciliation']['status']}` | union={checks['reconciliation'].get('union_count', '-')} |")
    lines.append(f"| Missing-Modality Audit (`B7`) | `{checks['missing_modality_code']['status']}` | static findings={len(checks['missing_modality_code']['findings'])} |")
    lines.append(f"| Duplicate Content (`B8`) | `{checks['duplicates']['status']}` | matches={len(checks['duplicates'].get('suspicious_matches', []))} |")
    lines.extend(
        [
            "",
            "## 989 vs. 1,251 Case Discrepancy",
            "",
            f"- **Status:** `{checks['reconciliation'].get('discrepancy_989_vs_1251', {}).get('status', STATUS_NOT_VERIFIED)}`",
            f"- **Note:** {checks['reconciliation'].get('discrepancy_989_vs_1251', {}).get('note', 'Not evaluated.')}",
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


def run_audit(args: argparse.Namespace) -> int:
    """Executes all configured dataset audit phases and writes reports."""
    t0 = time.time()
    logger = AuditLogger()
    repo_root = Path(__file__).resolve().parent.parent

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_dir = Path(args.raw_dir) if args.raw_dir else None
    proc_dir = Path(args.processed_dir) if args.processed_dir else None
    splits_path = Path(args.splits) if args.splits else (proc_dir / "splits.json" if proc_dir and (proc_dir / "splits.json").exists() else None)

    logger.log("INFO", f"Starting dataset audit (mode={args.mode}, has_nibabel={HAS_NIBABEL})")

    data_issues: list[dict[str, Any]] = []
    geometry_issues: list[dict[str, Any]] = []
    label_issues: list[dict[str, Any]] = []

    raw_res = audit_raw_inventory(raw_dir, data_issues, logger) if args.mode != "manifest" else {"status": STATUS_SKIPPED, "reason": "mode=manifest"}
    raw_nifti_res = audit_raw_nifti_content_and_geometry(
        complete_cases=raw_res.get("complete_cases_map", {}),
        mode=args.mode,
        affine_atol=args.affine_atol,
        spacing_atol=args.spacing_atol,
        expected_spacing=tuple(args.expected_spacing),
        max_cases=args.max_cases,
        geometry_issues=geometry_issues,
        label_issues=label_issues,
        data_issues=data_issues,
        logger=logger,
    )

    proc_res = audit_processed_npz(
        processed_dir=proc_dir,
        mode=args.mode,
        max_cases=args.max_cases,
        hash_duplicates=args.hash_duplicates,
        array_fingerprints=args.array_fingerprints,
        label_issues=label_issues,
        data_issues=data_issues,
        logger=logger,
    )

    proc_id_set = set(proc_res["all_processed_ids"]) if "all_processed_ids" in proc_res else None
    comp_raw_set = set(raw_res["complete_cases_map"].keys()) if "complete_cases_map" in raw_res else None

    split_res = audit_splits(
        splits_path=splits_path,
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

    # Strip large per-case lists from JSON summary (stored in CSVs instead)
    raw_summary = {k: v for k, v in raw_res.items() if k not in ("inventory_rows", "complete_cases_map", "all_raw_ids")}
    proc_summary = {k: v for k, v in proc_res.items() if k not in ("inventory_rows", "all_processed_ids", "valid_processed_ids", "invalid_processed_ids", "file_hashes", "array_hashes")}
    recon_summary = {k: v for k, v in recon_res.items() if k != "rows"}
    split_summary = {k: v for k, v in split_res.items() if k not in ("all_manifest_ids", "id_to_split")}

    runtime_sec = time.time() - t0
    summary = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": get_git_commit(repo_root),
        "overall_status": overall_status,
        "runtime_seconds": round(runtime_sec, 4),
        "environment": {
            "python": sys.version.split()[0],
            "platform": sys.platform,
            "has_nibabel": HAS_NIBABEL,
        },
        "config": {
            "mode": args.mode,
            "seed": args.seed,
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

    # Write required output files
    (out_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "split_integrity.json").write_text(json.dumps(split_summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "audit_report.md").write_text(render_markdown_report(summary), encoding="utf-8")

    write_csv(
        out_dir / "raw_inventory.csv",
        ["case_id", "subject_prefix", "has_t1", "has_t1c", "has_t2", "has_flair", "has_seg", "is_complete", "duplicate_keys", "unrecognized_count", "empty_file_count", "dir_count", "case_dir"],
        raw_res.get("inventory_rows", []),
    )
    write_csv(
        out_dir / "processed_inventory.csv",
        ["case_id", "file_name", "size_bytes", "image_shape", "label_shape", "image_dtype", "label_dtype", "nan_count", "inf_count", "zero_channels", "fg_voxels", "wt_voxels", "et_voxels", "ch_means", "ch_stds", "sha256", "array_fingerprint", "valid"],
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

    logger.log("INFO", f"Audit finished: overall_status={overall_status}, fail={fail_count}, warn={warn_count}, runtime={runtime_sec:.3f}s")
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
    parser.add_argument("--seed", type=int, default=42, help="Expected split RNG seed")
    parser.add_argument("--expected-total", type=int, default=989)
    parser.add_argument("--expected-train", type=int, default=692)
    parser.add_argument("--expected-val", type=int, default=98)
    parser.add_argument("--expected-test", type=int, default=199)
    parser.add_argument("--affine-atol", type=float, default=1e-4)
    parser.add_argument("--spacing-atol", type=float, default=1e-4)
    parser.add_argument("--expected-spacing", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    parser.add_argument("--hash-duplicates", action="store_true", help="Enable optional streaming SHA-256 duplicate content audit")
    parser.add_argument("--array-fingerprints", action="store_true", help="Enable optional decoded-array fingerprint check in full mode")
    parser.add_argument("--max-cases", type=int, default=None, help="Optional cap on raw/processed cases inspected (for smoke tests)")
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

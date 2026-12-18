"""Synthetic unit tests for scripts/audit_dataset.py (no real medical data required)."""

from __future__ import annotations

import csv
import gzip
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audit_dataset as ad  # noqa: E402


def write_synthetic_nifti1_gz(
    path: Path,
    volume: np.ndarray,
    affine: np.ndarray | None = None,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> None:
    """Writes a minimal valid NIfTI-1 .nii.gz file compatible with nibabel and stdlib fallback."""
    assert volume.ndim == 3
    d, h, w = volume.shape
    if affine is None:
        affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0]).astype(np.float64)

    if volume.dtype == np.uint8:
        dt_code, bitpix = 2, 8
        arr = np.asfortranarray(volume, dtype="<u1")
    else:
        dt_code, bitpix = 16, 32
        arr = np.asfortranarray(volume, dtype="<f4")

    hdr = bytearray(348)
    struct.pack_into("<i", hdr, 0, 348)
    struct.pack_into("<8h", hdr, 40, 3, d, h, w, 1, 1, 1, 1)
    struct.pack_into("<h", hdr, 70, dt_code)
    struct.pack_into("<h", hdr, 72, bitpix)
    struct.pack_into("<8f", hdr, 76, 1.0, spacing[0], spacing[1], spacing[2], 1.0, 1.0, 1.0, 1.0)
    struct.pack_into("<f", hdr, 108, 352.0)  # vox_offset
    struct.pack_into("<2f", hdr, 112, 1.0, 0.0)  # scl_slope, scl_inter
    struct.pack_into("<2h", hdr, 252, 0, 1)  # qform_code=0, sform_code=1
    struct.pack_into("<4f", hdr, 280, *affine[0].tolist())
    struct.pack_into("<4f", hdr, 296, *affine[1].tolist())
    struct.pack_into("<4f", hdr, 312, *affine[2].tolist())
    hdr[344:348] = b"n+1\x00"

    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as f:
        f.write(hdr)
        f.write(b"\x00\x00\x00\x00")
        f.write(arr.tobytes(order="F"))


def make_valid_raw_case(
    raw_dir: Path,
    case_id: str,
    shape: tuple[int, int, int] = (12, 12, 12),
    affine: np.ndarray | None = None,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    with_et: bool = True,
    seed: int = 0,
) -> Path:
    """Creates a complete 5-file BraTS-style raw NIfTI case directory."""
    rng = np.random.default_rng(seed)
    case_dir = raw_dir / case_id
    case_dir.mkdir(parents=True, exist_ok=True)

    suffix_map = {
        "t1": f"{case_id}-t1n.nii.gz",
        "t1c": f"{case_id}-t1c.nii.gz",
        "t2": f"{case_id}-t2w.nii.gz",
        "flair": f"{case_id}-t2f.nii.gz",
    }
    for idx, (_, fname) in enumerate(suffix_map.items()):
        vol = np.zeros(shape, dtype=np.float32)
        vol[2:-2, 2:-2, 2:-2] = rng.uniform(10.0, 100.0, size=(shape[0] - 4, shape[1] - 4, shape[2] - 4)) + idx
        write_synthetic_nifti1_gz(case_dir / fname, vol, affine=affine, spacing=spacing)

    seg = np.zeros(shape, dtype=np.uint8)
    seg[4:8, 4:8, 4:8] = 2
    seg[5:7, 5:7, 5:7] = 1
    if with_et:
        seg[5:6, 5:6, 5:6] = 3
    write_synthetic_nifti1_gz(case_dir / f"{case_id}-seg.nii.gz", seg, affine=affine, spacing=spacing)
    return case_dir


def make_valid_npz(
    proc_dir: Path,
    case_id: str,
    shape: tuple[int, int, int] = (96, 96, 96),
    with_et: bool = True,
    seed: int = 0,
) -> Path:
    """Creates a valid preprocessed .npz file matching data/preprocess_brats23.py schema."""
    rng = np.random.default_rng(seed)
    proc_dir.mkdir(parents=True, exist_ok=True)
    img = np.zeros((4, *shape), dtype=np.float16)
    img[:, 8:-8, 8:-8, 8:-8] = rng.normal(0.0, 1.0, size=(4, shape[0] - 16, shape[1] - 16, shape[2] - 16)).astype(np.float16)
    lbl = np.zeros(shape, dtype=np.uint8)
    lbl[20:40, 20:40, 20:40] = 2
    lbl[25:35, 25:35, 25:35] = 1
    if with_et:
        lbl[28:32, 28:32, 28:32] = 3
    out_path = proc_dir / f"{case_id}.npz"
    np.savez(out_path, image=img, label=lbl)
    return out_path


class TestDatasetAuditor(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="mcmamba_audit_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run_cli(self, raw_dir: Path | None, proc_dir: Path | None, splits: Path | None, out_dir: Path, mode: str = "full", extra: list[str] | None = None) -> tuple[int, dict]:
        argv = ["--output-dir", str(out_dir), "--mode", mode]
        if raw_dir is not None:
            argv += ["--raw-dir", str(raw_dir)]
        if proc_dir is not None:
            argv += ["--processed-dir", str(proc_dir)]
        if splits is not None:
            argv += ["--splits", str(splits)]
        if extra:
            argv += extra
        rc = ad.main(argv)
        summary = json.loads((out_dir / "audit_summary.json").read_text(encoding="utf-8"))
        return rc, summary

    def test_01_valid_split_manifest_and_22_deterministic_reconstruction(self) -> None:
        cids = [f"BraTS-GLI-{i:05d}-000" for i in range(1, 11)]
        splits = ad.deterministic_split_ids(cids, seed=42)
        proc = self.tmp / "proc"
        for i, cid in enumerate(cids):
            make_valid_npz(proc, cid, shape=(96, 96, 96), seed=i)
        sp_path = proc / "splits.json"
        sp_path.write_text(json.dumps(splits), encoding="utf-8")

        out = self.tmp / "out"
        rc, summary = self._run_cli(
            None, proc, sp_path, out, mode="quick",
            extra=["--expected-total", "10", "--expected-train", "7", "--expected-val", "1", "--expected-test", "2"],
        )
        self.assertEqual(rc, ad.EXIT_OK)
        self.assertEqual(summary["checks"]["splits"]["status"], ad.STATUS_PASS)
        self.assertTrue(summary["checks"]["splits"]["deterministic_reconstruction"]["from_manifest_union"]["exact_order_match"])
        self.assertEqual(len(summary["checks"]["splits"]["sha256"]), 64)

    def test_02_duplicate_case_ids_in_split(self) -> None:
        sp = self.tmp / "splits.json"
        sp.write_text(json.dumps({
            "train": ["BraTS-GLI-00001-000", "BraTS-GLI-00001-000"],
            "val": ["BraTS-GLI-00002-000"],
            "test": ["BraTS-GLI-00003-000"],
        }), encoding="utf-8")
        rc, summary = self._run_cli(None, None, sp, self.tmp / "out", mode="manifest")
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(summary["checks"]["splits"]["within_split_duplicates"]["train"], ["BraTS-GLI-00001-000"])

    def test_03_cross_split_case_overlap(self) -> None:
        sp = self.tmp / "splits.json"
        sp.write_text(json.dumps({
            "train": ["BraTS-GLI-00001-000"],
            "val": ["BraTS-GLI-00001-000"],
            "test": ["BraTS-GLI-00002-000"],
        }), encoding="utf-8")
        rc, summary = self._run_cli(None, None, sp, self.tmp / "out", mode="manifest")
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(summary["checks"]["splits"]["cross_split_case_overlaps"]["train_vs_val"], ["BraTS-GLI-00001-000"])

    def test_04_cross_split_subject_prefix_overlap(self) -> None:
        sp = self.tmp / "splits.json"
        sp.write_text(json.dumps({
            "train": ["BraTS-GLI-00001-000"],
            "val": ["BraTS-GLI-00002-000"],
            "test": ["BraTS-GLI-00001-001"],
        }), encoding="utf-8")
        rc, summary = self._run_cli(None, None, sp, self.tmp / "out", mode="manifest")
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(summary["checks"]["splits"]["cross_split_subject_overlaps"]["train_vs_test"], ["BraTS-GLI-00001"])

    def test_05_invalid_json_manifest(self) -> None:
        sp = self.tmp / "splits.json"
        sp.write_text("{broken json", encoding="utf-8")
        rc, summary = self._run_cli(None, None, sp, self.tmp / "out", mode="manifest")
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(summary["checks"]["splits"]["status"], ad.STATUS_FAIL)

    def test_06_invalid_case_naming(self) -> None:
        sp = self.tmp / "splits.json"
        sp.write_text(json.dumps({
            "train": ["bad_case_name"],
            "val": ["BraTS-GLI-00002-000"],
            "test": ["BraTS-GLI-00003-000"],
        }), encoding="utf-8")
        rc, summary = self._run_cli(None, None, sp, self.tmp / "out", mode="manifest")
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(summary["checks"]["splits"]["invalid_case_names"]["train"], ["bad_case_name"])

    def test_07_missing_processed_and_08_extra_processed_file(self) -> None:
        proc = self.tmp / "proc"
        make_valid_npz(proc, "BraTS-GLI-00001-000")
        make_valid_npz(proc, "BraTS-GLI-00099-000")  # Extra file not in manifest
        sp = proc / "splits.json"
        sp.write_text(json.dumps({
            "train": ["BraTS-GLI-00001-000"],
            "val": ["BraTS-GLI-00002-000"],  # Missing file
            "test": ["BraTS-GLI-00003-000"],  # Missing file
        }), encoding="utf-8")
        rc, summary = self._run_cli(None, proc, sp, self.tmp / "out", mode="quick")
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(summary["checks"]["splits"]["missing_processed_files"], ["BraTS-GLI-00002-000", "BraTS-GLI-00003-000"])
        self.assertEqual(summary["checks"]["splits"]["extra_processed_files"], ["BraTS-GLI-00099-000"])

    def test_09_valid_npz_and_20_empty_et_handling(self) -> None:
        proc = self.tmp / "proc"
        make_valid_npz(proc, "BraTS-GLI-00001-000", with_et=True, seed=1)
        make_valid_npz(proc, "BraTS-GLI-00002-000", with_et=False, seed=2)
        rc, summary = self._run_cli(None, proc, None, self.tmp / "out", mode="full")
        self.assertEqual(rc, ad.EXIT_OK)
        self.assertEqual(summary["checks"]["processed_npz"]["status"], ad.STATUS_PASS)
        self.assertEqual(summary["checks"]["processed_npz"]["valid_processed"], 2)
        self.assertEqual(summary["checks"]["processed_npz"]["empty_et_cases"], 1)

    def test_10_missing_npz_keys(self) -> None:
        proc = self.tmp / "proc"
        proc.mkdir(parents=True)
        np.savez(proc / "BraTS-GLI-00001-000.npz", image=np.zeros((4, 96, 96, 96), dtype=np.float16))
        rc, summary = self._run_cli(None, proc, None, self.tmp / "out", mode="full")
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(summary["checks"]["processed_npz"]["invalid_processed"], 1)

    def test_11_incorrect_mri_channel_count(self) -> None:
        proc = self.tmp / "proc"
        proc.mkdir(parents=True)
        np.savez(
            proc / "BraTS-GLI-00001-000.npz",
            image=np.ones((3, 96, 96, 96), dtype=np.float16),
            label=np.zeros((96, 96, 96), dtype=np.uint8),
        )
        rc, summary = self._run_cli(None, proc, None, self.tmp / "out", mode="full")
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(summary["checks"]["processed_npz"]["invalid_processed"], 1)

    def test_12_mri_and_seg_shape_mismatch(self) -> None:
        proc = self.tmp / "proc"
        proc.mkdir(parents=True)
        np.savez(
            proc / "BraTS-GLI-00001-000.npz",
            image=np.ones((4, 96, 96, 96), dtype=np.float16),
            label=np.zeros((96, 96, 95), dtype=np.uint8),
        )
        rc, summary = self._run_cli(None, proc, None, self.tmp / "out", mode="full")
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(summary["checks"]["processed_npz"]["invalid_processed"], 1)

    def test_13_nan_and_inf_detection(self) -> None:
        proc = self.tmp / "proc"
        p = make_valid_npz(proc, "BraTS-GLI-00001-000")
        with np.load(p, allow_pickle=False) as d:
            img = d["image"].copy()
            lbl = d["label"].copy()
        img[0, 10, 10, 10] = np.nan
        img[1, 12, 12, 12] = np.inf
        np.savez(p, image=img, label=lbl)

        rc, summary = self._run_cli(None, proc, None, self.tmp / "out", mode="full")
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(summary["checks"]["processed_npz"]["invalid_processed"], 1)

    def test_14_invalid_labels_in_processed_npz(self) -> None:
        proc = self.tmp / "proc"
        p = make_valid_npz(proc, "BraTS-GLI-00001-000")
        with np.load(p, allow_pickle=False) as d:
            img = d["image"].copy()
            lbl = d["label"].copy()
        lbl[30, 30, 30] = 4  # Unmapped label 4 in processed NPZ must fail
        np.savez(p, image=img, label=lbl)

        rc, summary = self._run_cli(None, proc, None, self.tmp / "out", mode="full")
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(summary["checks"]["processed_npz"]["invalid_processed"], 1)

    def test_15_corrupted_npz(self) -> None:
        proc = self.tmp / "proc"
        proc.mkdir(parents=True)
        (proc / "BraTS-GLI-00001-000.npz").write_bytes(b"not a zip archive")
        rc, summary = self._run_cli(None, proc, None, self.tmp / "out", mode="full")
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(summary["checks"]["processed_npz"]["invalid_processed"], 1)

    def test_16_missing_raw_modality(self) -> None:
        raw = self.tmp / "raw"
        cdir = make_valid_raw_case(raw, "BraTS-GLI-00001-000")
        (cdir / "BraTS-GLI-00001-000-t2w.nii.gz").unlink()
        rc, summary = self._run_cli(raw, None, None, self.tmp / "out", mode="quick")
        self.assertEqual(rc, ad.EXIT_OK)  # Warning, not FAIL
        self.assertEqual(summary["checks"]["raw_inventory"]["status"], ad.STATUS_WARNING)
        self.assertEqual(summary["checks"]["raw_inventory"]["incomplete_raw_cases"], ["BraTS-GLI-00001-000"])

    def test_17_duplicate_raw_modality_file(self) -> None:
        raw = self.tmp / "raw"
        cdir = make_valid_raw_case(raw, "BraTS-GLI-00001-000")
        shutil.copy2(cdir / "BraTS-GLI-00001-000-t1n.nii.gz", cdir / "BraTS-GLI-00001-000_t1.nii.gz")
        rc, summary = self._run_cli(raw, None, None, self.tmp / "out", mode="quick")
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(summary["checks"]["raw_inventory"]["duplicate_mod_cases"], ["BraTS-GLI-00001-000"])

    def test_18_nifti_affine_mismatch(self) -> None:
        raw = self.tmp / "raw"
        cdir = make_valid_raw_case(raw, "BraTS-GLI-00001-000")
        shifted_affine = np.eye(4, dtype=np.float64)
        shifted_affine[0, 3] = 5.0
        vol = np.ones((12, 12, 12), dtype=np.float32) * 20.0
        write_synthetic_nifti1_gz(cdir / "BraTS-GLI-00001-000-t2w.nii.gz", vol, affine=shifted_affine)

        out = self.tmp / "out"
        rc, summary = self._run_cli(raw, None, None, out, mode="quick")
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(summary["checks"]["raw_nifti"]["geometry_status"], ad.STATUS_FAIL)
        with (out / "geometry_issues.csv").open(encoding="utf-8") as f:
            geom_rows = list(csv.DictReader(f))
        self.assertTrue(any(r["issue_type"] == "affine_mismatch_within_case" for r in geom_rows))

    def test_19_nifti_spacing_mismatch(self) -> None:
        raw = self.tmp / "raw"
        make_valid_raw_case(raw, "BraTS-GLI-00001-000", spacing=(1.0, 1.0, 2.0))
        out = self.tmp / "out"
        rc, summary = self._run_cli(raw, None, None, out, mode="quick")
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        with (out / "geometry_issues.csv").open(encoding="utf-8") as f:
            geom_rows = list(csv.DictReader(f))
        self.assertTrue(any(r["issue_type"] == "spacing_mismatch" for r in geom_rows))

    def test_20_empty_et_region_handling_raw_and_processed(self) -> None:
        raw = self.tmp / "raw"
        proc = self.tmp / "proc"
        make_valid_raw_case(raw, "BraTS-GLI-00001-000", with_et=False, seed=1)
        make_valid_npz(proc, "BraTS-GLI-00001-000", with_et=False, seed=1)
        rc, summary = self._run_cli(raw, proc, None, self.tmp / "out", mode="full")
        self.assertEqual(rc, ad.EXIT_OK)
        self.assertEqual(summary["checks"]["raw_nifti"]["empty_et_cases"], 1)
        self.assertEqual(summary["checks"]["processed_npz"]["empty_et_cases"], 1)
        self.assertEqual(summary["checks"]["raw_nifti"]["content_status"], ad.STATUS_PASS)

    def test_21_raw_vs_processed_reconciliation(self) -> None:
        raw = self.tmp / "raw"
        proc = self.tmp / "proc"
        make_valid_raw_case(raw, "BraTS-GLI-00001-000", with_et=False, seed=1)
        make_valid_raw_case(raw, "BraTS-GLI-00002-000", with_et=True, seed=2)  # Raw only
        make_valid_npz(proc, "BraTS-GLI-00001-000", with_et=False, seed=1)
        make_valid_npz(proc, "BraTS-GLI-00003-000", with_et=True, seed=3)  # Processed only
        sp = proc / "splits.json"
        sp.write_text(json.dumps({
            "train": ["BraTS-GLI-00001-000"],
            "val": ["BraTS-GLI-00003-000"],
            "test": ["BraTS-GLI-00004-000"],  # Missing processed
        }), encoding="utf-8")

        out = self.tmp / "dataset_audit"
        rc, summary = self._run_cli(raw, proc, sp, out, mode="full")
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)

        recon = summary["checks"]["reconciliation"]
        self.assertEqual(recon["raw_missing_processed"], ["BraTS-GLI-00002-000"])
        self.assertEqual(recon["processed_missing_raw"], ["BraTS-GLI-00003-000"])
        self.assertEqual(recon["manifest_missing_processed"], ["BraTS-GLI-00004-000"])

    def test_24_correct_report_generation(self) -> None:
        raw = self.tmp / "raw"
        proc = self.tmp / "proc"
        make_valid_raw_case(raw, "BraTS-GLI-00001-000", seed=1)
        make_valid_npz(proc, "BraTS-GLI-00001-000", seed=1)
        sp = proc / "splits.json"
        sp.write_text(json.dumps({"train": ["BraTS-GLI-00001-000"], "val": [], "test": []}), encoding="utf-8")

        out = self.tmp / "dataset_audit"
        rc, summary = self._run_cli(raw, proc, sp, out, mode="full")
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)  # Empty val/test partitions fail
        self.assertIn("timestamp", summary)
        self.assertIn("git_commit", summary)
        self.assertIn("runtime_seconds", summary)

        expected_files = [
            "audit_summary.json",
            "audit_report.md",
            "split_integrity.json",
            "raw_inventory.csv",
            "processed_inventory.csv",
            "geometry_issues.csv",
            "label_issues.csv",
            "data_integrity_issues.csv",
            "cohort_reconciliation.csv",
            "audit_log.txt",
        ]
        for fname in expected_files:
            self.assertTrue((out / fname).exists(), f"Missing output file: {fname}")

    def test_23_omitted_optional_inputs_skipped_not_ready(self) -> None:
        out = self.tmp / "out"
        rc, summary = self._run_cli(None, None, None, out, mode="full")
        self.assertEqual(rc, ad.EXIT_OK)
        self.assertEqual(summary["overall_status"], ad.STATUS_SKIPPED)
        self.assertEqual(summary["checks"]["splits"]["status"], ad.STATUS_SKIPPED)
        self.assertEqual(summary["checks"]["raw_inventory"]["status"], ad.STATUS_SKIPPED)
        self.assertEqual(summary["checks"]["processed_npz"]["status"], ad.STATUS_SKIPPED)
        self.assertEqual(summary["training_readiness"]["status"], "NOT_READY")

    def test_25_read_only_operation_and_optional_duplicate_hashing(self) -> None:
        raw = self.tmp / "raw"
        proc = self.tmp / "proc"
        make_valid_raw_case(raw, "BraTS-GLI-00001-000", seed=10)
        make_valid_raw_case(raw, "BraTS-GLI-00002-000", seed=20)
        make_valid_raw_case(raw, "BraTS-GLI-00003-000", seed=30)
        p1 = make_valid_npz(proc, "BraTS-GLI-00001-000", seed=10)
        p2 = proc / "BraTS-GLI-00002-000.npz"
        shutil.copy2(p1, p2)  # Identical NPZ across splits to test B8
        make_valid_npz(proc, "BraTS-GLI-00003-000", seed=30)
        sp = proc / "splits.json"
        sp.write_text(json.dumps({
            "train": ["BraTS-GLI-00001-000"],
            "val": ["BraTS-GLI-00002-000"],
            "test": ["BraTS-GLI-00003-000"],
        }), encoding="utf-8")

        tracked = sorted(list(raw.rglob("*")) + list(proc.rglob("*")))
        before = {
            str(p): (p.stat().st_mtime_ns, ad.sha256_file(p))
            for p in tracked if p.is_file()
        }

        out = self.tmp / "out"
        rc, summary = self._run_cli(
            raw, proc, sp, out, mode="full",
            extra=[
                "--expected-total", "3", "--expected-train", "1", "--expected-val", "1", "--expected-test", "1",
                "--hash-duplicates", "--array-fingerprints",
            ],
        )
        self.assertEqual(rc, ad.EXIT_OK)
        self.assertEqual(summary["checks"]["duplicates"]["status"], ad.STATUS_WARNING)
        self.assertGreaterEqual(len(summary["checks"]["duplicates"]["suspicious_matches"]), 2)

        after = {
            str(p): (p.stat().st_mtime_ns, ad.sha256_file(p))
            for p in tracked if p.is_file()
        }
        self.assertEqual(before, after, "Auditor modified input files or timestamps!")

    def test_26_explicit_nonexistent_paths_fail(self) -> None:
        out = self.tmp / "out"
        rc, summary = self._run_cli(
            self.tmp / "nonexistent_raw",
            self.tmp / "nonexistent_proc",
            self.tmp / "nonexistent_splits.json",
            out,
            mode="full",
        )
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(summary["overall_status"], ad.STATUS_FAIL)
        self.assertEqual(summary["checks"]["splits"]["status"], ad.STATUS_FAIL)
        self.assertEqual(summary["checks"]["raw_inventory"]["status"], ad.STATUS_FAIL)
        self.assertEqual(summary["checks"]["processed_npz"]["status"], ad.STATUS_FAIL)
        self.assertEqual(summary["training_readiness"]["status"], "NOT_READY")

    def test_27_empty_dataset_directories_fail(self) -> None:
        raw = self.tmp / "empty_raw"
        proc = self.tmp / "empty_proc"
        raw.mkdir()
        proc.mkdir()
        out = self.tmp / "out"
        rc, summary = self._run_cli(raw, proc, None, out, mode="full")
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(summary["checks"]["raw_inventory"]["status"], ad.STATUS_FAIL)
        self.assertEqual(summary["checks"]["processed_npz"]["status"], ad.STATUS_FAIL)
        self.assertEqual(summary["training_readiness"]["status"], "NOT_READY")

    def test_28_invalid_training_dimensions_configurable_patch_size(self) -> None:
        proc = self.tmp / "proc"
        make_valid_npz(proc, "BraTS-GLI-00001-000", shape=(64, 96, 96), seed=1)
        out1 = self.tmp / "out1"
        rc1, s1 = self._run_cli(None, proc, None, out1, mode="full")
        self.assertEqual(rc1, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(s1["checks"]["processed_npz"]["below_patch_size_cases"], 1)
        self.assertEqual(s1["training_readiness"]["status"], "NOT_READY")

        out2 = self.tmp / "out2"
        rc2, s2 = self._run_cli(None, proc, None, out2, mode="full", extra=["--patch-size", "64", "96", "96"])
        self.assertEqual(rc2, ad.EXIT_OK)
        self.assertEqual(s2["checks"]["processed_npz"]["below_patch_size_cases"], 0)

    def test_29_fractional_raw_segmentation_labels_rejected(self) -> None:
        raw = self.tmp / "raw"
        cdir = make_valid_raw_case(raw, "BraTS-GLI-00001-000", seed=1)
        seg_frac = np.zeros((12, 12, 12), dtype=np.float32)
        seg_frac[4:7, 4:7, 4:7] = 1.5  # Fractional label must not be truncated to 1
        write_synthetic_nifti1_gz(cdir / "BraTS-GLI-00001-000-seg.nii.gz", seg_frac)

        out = self.tmp / "out"
        rc, summary = self._run_cli(raw, None, None, out, mode="full")
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(summary["checks"]["raw_nifti"]["content_status"], ad.STATUS_FAIL)
        with (out / "label_issues.csv").open(encoding="utf-8") as f:
            lbl_rows = list(csv.DictReader(f))
        self.assertTrue(any(r["issue_type"] == "fractional_raw_label" for r in lbl_rows))

    def test_30_non_finite_raw_seg_no_crash_and_continues(self) -> None:
        raw = self.tmp / "raw"
        c1 = make_valid_raw_case(raw, "BraTS-GLI-00001-000", seed=1)
        make_valid_raw_case(raw, "BraTS-GLI-00002-000", seed=2)
        seg_bad = np.zeros((12, 12, 12), dtype=np.float32)
        seg_bad[4:6, 4:6, 4:6] = 2.0
        seg_bad[5, 5, 5] = np.nan
        seg_bad[6, 6, 6] = np.inf
        write_synthetic_nifti1_gz(c1 / "BraTS-GLI-00001-000-seg.nii.gz", seg_bad)

        out = self.tmp / "out"
        rc, summary = self._run_cli(raw, None, None, out, mode="full")
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(summary["checks"]["raw_nifti"]["cases_checked"], 2)
        self.assertEqual(summary["checks"]["raw_nifti"]["invalid_cases"], 1)
        self.assertEqual(summary["checks"]["raw_nifti"]["valid_cases"], 1)
        with (out / "label_issues.csv").open(encoding="utf-8") as f:
            lbl_rows = list(csv.DictReader(f))
        self.assertTrue(any(r["issue_type"] == "non_finite_seg" and r["case_id"] == "BraTS-GLI-00001-000" for r in lbl_rows))
        self.assertTrue((out / "audit_report.md").exists())
        self.assertTrue((out / "audit_log.txt").exists())

    def test_31_limited_max_cases_coverage_no_false_missing_files(self) -> None:
        cids = [f"BraTS-GLI-{i:05d}-000" for i in range(1, 5)]
        splits = {"train": cids[:2], "val": [cids[2]], "test": [cids[3]]}
        proc = self.tmp / "proc"
        for i, cid in enumerate(cids):
            make_valid_npz(proc, cid, shape=(96, 96, 96), seed=i)
        sp = proc / "splits.json"
        sp.write_text(json.dumps(splits), encoding="utf-8")

        out = self.tmp / "out"
        rc, summary = self._run_cli(
            None, proc, sp, out, mode="full",
            extra=["--max-cases", "2", "--expected-total", "4", "--expected-train", "2", "--expected-val", "1", "--expected-test", "1"],
        )
        self.assertEqual(rc, ad.EXIT_OK)
        self.assertEqual(summary["checks"]["splits"]["missing_processed_files"], [])
        self.assertEqual(summary["checks"]["processed_npz"]["total_discovered"], 4)
        self.assertEqual(summary["checks"]["processed_npz"]["cases_inspected"], 2)
        self.assertEqual(summary["checks"]["processed_npz"]["cases_uninspected"], 2)
        self.assertTrue(summary["checks"]["processed_npz"]["is_sampled"])
        self.assertEqual(summary["training_readiness"]["status"], "NOT_READY")
        with (out / "cohort_reconciliation.csv").open(encoding="utf-8") as f:
            rec_rows = {r["case_id"]: r for r in csv.DictReader(f)}
        self.assertEqual(rec_rows[cids[3]]["processed_valid"], ad.STATUS_NOT_VERIFIED)

    def test_32_constant_channel_and_suspicious_normalization_thresholds(self) -> None:
        proc_const = self.tmp / "proc_const"
        p_const = make_valid_npz(proc_const, "BraTS-GLI-00001-000", seed=1)
        with np.load(p_const, allow_pickle=False) as d:
            img = d["image"].copy()
            lbl = d["label"].copy()
        img[2] = np.float16(3.5)  # Constant non-zero channel
        np.savez(p_const, image=img, label=lbl)
        rc_c, s_c = self._run_cli(None, proc_const, None, self.tmp / "out_c", mode="full")
        self.assertEqual(rc_c, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(s_c["checks"]["processed_npz"]["constant_channel_cases"], 1)

        proc_norm = self.tmp / "proc_norm"
        p_norm = make_valid_npz(proc_norm, "BraTS-GLI-00001-000", seed=2)
        with np.load(p_norm, allow_pickle=False) as d:
            img2 = d["image"].copy()
            lbl2 = d["label"].copy()
        img2[0, 8:-8, 8:-8, 8:-8] = img2[0, 8:-8, 8:-8, 8:-8] + np.float16(4.0)  # Shifted mean ~4.0
        np.savez(p_norm, image=img2, label=lbl2)
        rc_n1, s_n1 = self._run_cli(None, proc_norm, None, self.tmp / "out_n1", mode="full")
        self.assertEqual(rc_n1, ad.EXIT_OK)
        self.assertEqual(s_n1["overall_status"], ad.STATUS_WARNING)
        self.assertEqual(s_n1["checks"]["processed_npz"]["suspicious_norm_cases"], 1)

        rc_n2, s_n2 = self._run_cli(None, proc_norm, None, self.tmp / "out_n2", mode="full", extra=["--norm-mean-abs-warn", "10.0"])
        self.assertEqual(rc_n2, ad.EXIT_OK)
        self.assertEqual(s_n2["checks"]["processed_npz"]["suspicious_norm_cases"], 0)

    def test_33_nifti_backend_certification_boundary(self) -> None:
        raw = self.tmp / "raw"
        make_valid_raw_case(raw, "BraTS-GLI-00001-000", seed=1)
        out = self.tmp / "out"
        rc, summary = self._run_cli(raw, None, None, out, mode="quick")
        self.assertEqual(rc, ad.EXIT_OK)
        if not ad.HAS_NIBABEL:
            self.assertFalse(summary["checks"]["raw_nifti"]["definitive_geometry_certified"])
            self.assertEqual(summary["checks"]["raw_nifti"]["certification_status"], ad.STATUS_NOT_VERIFIED)
            self.assertEqual(summary["training_readiness"]["status"], "NOT_READY")
            rc_req, _ = self._run_cli(raw, None, None, self.tmp / "out_req", mode="quick", extra=["--require-nibabel"])
            self.assertEqual(rc_req, ad.EXIT_AUDIT_FAIL)

    def test_34_raw_filename_case_id_mismatch_fails(self) -> None:
        raw = self.tmp / "raw"
        cdir = make_valid_raw_case(raw, "BraTS-GLI-00001-000", seed=1)
        (cdir / "BraTS-GLI-00001-000-t1n.nii.gz").rename(cdir / "BraTS-GLI-99999-000-t1n.nii.gz")

        out = self.tmp / "out"
        rc, summary = self._run_cli(raw, None, None, out, mode="quick")
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(summary["checks"]["raw_inventory"]["status"], ad.STATUS_FAIL)
        self.assertEqual(summary["checks"]["raw_inventory"]["filename_mismatch_cases"], ["BraTS-GLI-00001-000"])
        self.assertEqual(summary["training_readiness"]["status"], "NOT_READY")
        with (out / "data_integrity_issues.csv").open(encoding="utf-8") as f:
            issues = list(csv.DictReader(f))
        self.assertTrue(any(r["check"] == "raw_filename_case_id_mismatch" for r in issues))

    def test_35_ready_with_warnings_requires_manual_review(self) -> None:
        tr_warn = ad.evaluate_training_readiness(
            mode="full",
            overall_status=ad.STATUS_WARNING,
            split_res={"status": ad.STATUS_PASS},
            raw_res={"status": ad.STATUS_PASS},
            raw_nifti_res={"status": ad.STATUS_PASS, "is_sampled": False, "definitive_geometry_certified": True},
            proc_res={"status": ad.STATUS_WARNING, "total_discovered": 10, "is_sampled": False, "below_patch_size_cases": 0},
            recon_res={"status": ad.STATUS_PASS},
        )
        self.assertEqual(tr_warn["status"], "READY_WITH_WARNINGS")
        self.assertTrue(tr_warn["ready"])
        self.assertTrue(tr_warn["requires_manual_review"])
        self.assertIn("manual review", tr_warn["manual_review_note"].lower())

        tr_ok = ad.evaluate_training_readiness(
            mode="full",
            overall_status=ad.STATUS_PASS,
            split_res={"status": ad.STATUS_PASS},
            raw_res={"status": ad.STATUS_PASS},
            raw_nifti_res={"status": ad.STATUS_PASS, "is_sampled": False, "definitive_geometry_certified": True},
            proc_res={"status": ad.STATUS_PASS, "total_discovered": 10, "is_sampled": False, "below_patch_size_cases": 0},
            recon_res={"status": ad.STATUS_PASS},
        )
        self.assertEqual(tr_ok["status"], "READY")
        self.assertFalse(tr_ok["requires_manual_review"])


    def _make_scoped_fixture(self):
        raw, proc = self.tmp / "raw", self.tmp / "proc"
        cids = [f"BraTS-GLI-{i:05d}-000" for i in range(1, 4)]
        for i, cid in enumerate(cids):
            make_valid_raw_case(raw, cid, seed=i)
            make_valid_npz(proc, cid, seed=i)
        excluded = "BraTS-GLI-00004-000"
        case = make_valid_raw_case(raw, excluded, seed=4)
        suffixes = {"t1n": "t1", "t1c": "t1ce", "t2w": "t2", "t2f": "flair"}
        for key, alias in suffixes.items():
            src = case / f"{excluded}-{key}.nii.gz"
            tmp_file = case / f"temp-{key}.nii.gz"
            src.rename(tmp_file)
            src.mkdir()
            tmp_file.rename(src / f"00000057_brain_{alias}.nii.gz")
        (proc / f"{excluded}.npz").write_bytes(b"not a valid NPZ")
        sp = proc / "splits.json"
        sp.write_text(json.dumps({"train": [cids[0]], "val": [cids[1]], "test": [cids[2]]}), encoding="utf-8")
        flags = ["--expected-total", "3", "--expected-train", "1", "--expected-val", "1", "--expected-test", "1",
                 "--scope", "manifest", "--expected-splits-sha256", ad.sha256_file(sp)]
        return raw, proc, sp, cids, excluded, flags

    def test_36_nested_modality_dirs_not_phantom_patients(self):
        raw, proc, sp, cids, excluded, flags = self._make_scoped_fixture()
        rc, result = self._run_cli(raw, proc, sp, self.tmp / "all", mode="quick", extra=flags[:8])
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        r = result["checks"]["raw_inventory"]
        self.assertEqual(r["total_raw_cases"], 4)
        self.assertEqual(r["complete_raw_cases"], 3)
        self.assertEqual(r["nested_modality_case_ids"], [excluded])
        self.assertEqual(r["filename_mismatch_cases"], [excluded])
        self.assertEqual(result["checks"]["processed_npz"]["invalid_processed"], 1)

    def test_37_manifest_scope_preserves_excluded_failures_and_full_coverage(self):
        raw, proc, sp, cids, excluded, flags = self._make_scoped_fixture()
        out = self.tmp / "scoped"
        paths = [p for p in list(raw.rglob("*")) + list(proc.rglob("*")) if p.is_file()]
        before = {str(p): (ad.sha256_file(p),p.stat().st_mtime_ns) for p in paths}
        rc, result = self._run_cli(raw, proc, sp, out, mode="full", extra=flags)
        self.assertEqual(rc, ad.EXIT_OK)
        self.assertEqual(result["config"]["scope"], "manifest")
        self.assertEqual(result["checks"]["raw_nifti"]["cases_checked"], 3)
        self.assertEqual(result["checks"]["processed_npz"]["cases_inspected"], 3)
        self.assertEqual(result["checks"]["processed_npz"]["valid_processed"], 3)
        self.assertEqual(result["archive_inventory"]["raw_total"], 4)
        self.assertEqual(result["archive_inventory"]["raw_inventory_status"], ad.STATUS_FAIL)
        self.assertEqual(result["archive_inventory"]["processed_quick_status"], ad.STATUS_FAIL)
        self.assertEqual(result["archive_inventory"]["excluded_raw_ids"], [excluded])
        self.assertEqual(result["archive_inventory"]["excluded_processed_ids"], [excluded])
        self.assertEqual(result["archive_inventory"]["processed_quick_invalid"], 1)
        self.assertTrue(result["archive_inventory"]["nested_matches_manifest_complement"])
        with (out / "excluded_issues.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertTrue(any(r["case_id"] == excluded and r["check"] == "npz_load_integrity" for r in rows))
        self.assertTrue(any(r["case_id"] == excluded and r["check"] == "nested_modality_identity_unverified" for r in rows))
        self.assertEqual({str(p): (ad.sha256_file(p),p.stat().st_mtime_ns) for p in paths}, before)
        self.assertEqual(result["training_readiness"]["status"], "READY_WITH_WARNINGS" if ad.HAS_NIBABEL else "NOT_READY")
        self.assertTrue(result["training_readiness"]["requires_manual_review"])

    def test_38_manifest_scope_missing_raw_blocks_readiness(self):
        raw, proc, sp, cids, excluded, flags = self._make_scoped_fixture()
        shutil.rmtree(raw / cids[0])
        rc, result = self._run_cli(raw, proc, sp, self.tmp / "scoped", mode="quick", extra=flags)
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(result["checks"]["reconciliation"]["manifest_missing_complete_raw"], [cids[0]])
        self.assertEqual(result["training_readiness"]["status"], "NOT_READY")

    def test_39_manifest_scope_missing_processed_blocks_readiness(self):
        raw, proc, sp, cids, excluded, flags = self._make_scoped_fixture()
        (proc / f"{cids[0]}.npz").unlink()
        rc, result = self._run_cli(raw, proc, sp, self.tmp / "scoped", mode="quick", extra=flags)
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(result["checks"]["splits"]["missing_processed_files"], [cids[0]])

    def test_40_manifest_scope_hash_mismatch_refuses_audit(self):
        raw, proc, sp, cids, excluded, flags = self._make_scoped_fixture()
        flags[-1] = "0" * 64
        out = self.tmp / "scoped"
        rc = ad.main(["--raw-dir", str(raw), "--processed-dir", str(proc), "--splits", str(sp),
                      "--mode", "quick", "--output-dir", str(out)] + flags)
        self.assertEqual(rc, ad.EXIT_ERROR)
        self.assertFalse(out.exists())

    def test_41_manifest_scope_included_nested_not_approved(self):
        raw, proc, sp, cids, excluded, flags = self._make_scoped_fixture()
        sp.write_text(json.dumps({"train": [excluded], "val": [cids[1]], "test": [cids[2]]}), encoding="utf-8")
        flags[-1] = ad.sha256_file(sp)
        rc, result = self._run_cli(raw, proc, sp, self.tmp / "scoped", mode="quick", extra=flags)
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(result["checks"]["raw_inventory"]["status"], ad.STATUS_FAIL)
        self.assertEqual(result["checks"]["processed_npz"]["invalid_processed"], 1)

    def test_42_manifest_scope_sampled_not_ready(self):
        raw, proc, sp, cids, excluded, flags = self._make_scoped_fixture()
        rc, result = self._run_cli(raw, proc, sp, self.tmp / "scoped", mode="full", extra=flags + ["--max-cases", "1"])
        self.assertEqual(rc, ad.EXIT_OK)
        self.assertTrue(result["checks"]["processed_npz"]["is_sampled"])
        self.assertEqual(result["training_readiness"]["status"], "NOT_READY")

    def test_43_manifest_scope_excluded_raw_and_global_path_errors_distinct(self):
        raw, proc, sp, cids, excluded, flags = self._make_scoped_fixture()
        rc, result = self._run_cli(self.tmp / "missing", proc, sp, self.tmp / "scoped", mode="quick", extra=flags)
        self.assertEqual(rc, ad.EXIT_AUDIT_FAIL)
        self.assertEqual(result["checks"]["raw_inventory"]["status"], ad.STATUS_FAIL)
        self.assertEqual(result["training_readiness"]["status"], "NOT_READY")

    def test_44_audit_refuses_output_under_dataset(self):
        raw, proc, sp, cids, excluded, flags = self._make_scoped_fixture()
        out = proc / "reports"
        rc = ad.main(["--raw-dir", str(raw), "--processed-dir", str(proc), "--splits", str(sp),
                      "--mode", "quick", "--output-dir", str(out)] + flags)
        self.assertEqual(rc, ad.EXIT_ERROR)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()

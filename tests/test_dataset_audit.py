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

    def test_23_unavailable_dataset_directories_skipped_cleanly(self) -> None:
        out = self.tmp / "out"
        rc, summary = self._run_cli(
            self.tmp / "nonexistent_raw",
            self.tmp / "nonexistent_proc",
            self.tmp / "nonexistent_splits.json",
            out,
            mode="full",
        )
        self.assertEqual(rc, ad.EXIT_OK)
        self.assertEqual(summary["overall_status"], ad.STATUS_SKIPPED)
        self.assertEqual(summary["checks"]["splits"]["status"], ad.STATUS_SKIPPED)
        self.assertEqual(summary["checks"]["raw_inventory"]["status"], ad.STATUS_SKIPPED)
        self.assertEqual(summary["checks"]["processed_npz"]["status"], ad.STATUS_SKIPPED)

    def test_25_read_only_operation_and_optional_duplicate_hashing(self) -> None:
        raw = self.tmp / "raw"
        proc = self.tmp / "proc"
        make_valid_raw_case(raw, "BraTS-GLI-00001-000", seed=10)
        p1 = make_valid_npz(proc, "BraTS-GLI-00001-000", seed=10)
        p2 = proc / "BraTS-GLI-00002-000.npz"
        shutil.copy2(p1, p2)  # Identical NPZ across splits to test B8
        sp = proc / "splits.json"
        sp.write_text(json.dumps({
            "train": ["BraTS-GLI-00001-000"],
            "val": ["BraTS-GLI-00002-000"],
            "test": ["BraTS-GLI-00001-000"],  # Also test wait: keep valid distinct test ID? No, test dup hash only
        }), encoding="utf-8")
        # Fix test partition so only B8 duplicate warning triggers cleanly
        make_valid_npz(proc, "BraTS-GLI-00003-000", seed=30)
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


if __name__ == "__main__":
    unittest.main()

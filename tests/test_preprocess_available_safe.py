"""Synthetic inputs only. The production manifest pin is never changed on disk."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np

from data import preprocess_available_safe as p


class Protocol(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name).resolve()
        self.raw, self.out = base / "raw", base / "out"
        self.manifest = base / "old" / "splits.json"
        self.manifest.parent.mkdir()
        self.ids = [f"BraTS-GLI-{i:05d}-000" for i in range(5)]
        a, b, c, test, excluded = self.ids
        self.parts = dict(train=[a, b], val=[c], test=[test])
        self.data = (json.dumps(self.parts) + "\r\n").encode()
        self.manifest.write_bytes(self.data)
        for key, value in [("SHA256", hashlib.sha256(self.data).hexdigest()),
                           ("COUNTS", dict(train=2, val=1, test=1))]:
            mock = patch.object(p, key, value)
            mock.start()
            self.addCleanup(mock.stop)
        self.x = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
        self.affine = np.diag([-1., 2., 3., 1.])
        for cid in (test, excluded):
            (self.raw / cid).mkdir(parents=True)
        for cid in self.ids[:3]:
            (self.raw / cid).mkdir(parents=True)
            for i in range(4):
                self.write(cid, i, np.roll(self.x, i, axis=2))
            self.write(cid, 4, self.x % 5)

    def write(self, cid, i, x, affine=None):
        path = self.raw / cid / f"{cid}-{p.ALIASES[i][-1]}.nii.gz"
        nib.save(nib.Nifti1Image(x, self.affine if affine is None else affine), path)

    def process(self, **kw):
        return p.run(self.raw, self.manifest, self.out, **kw)

    def test_all_subsets(self):
        cid = self.ids[0]
        self.process(limit=1)
        with np.load(self.out / (cid + ".npz")) as f:
            baseline = f["image"]
        rng = np.random.default_rng(1)
        paths = p.inventory(self.raw, cid)
        for mask in range(1, 16):
            available = [i for i in range(4) if mask & (1 << i)]
            for i in range(4):
                x = np.roll(self.x, i, axis=2)
                if i not in available:
                    x = rng.normal(size=x.shape) * 1e6
                self.write(cid, i, x)
            dest = self.out / f"changed{mask}.npz"
            p.convert(paths, dest, "train", p.headers(paths)[1])
            with np.load(dest) as f:
                np.testing.assert_array_equal(f["image"][available], baseline[available])
            # Read only available channels, with no other input to normalization.
            for i in available:
                channel = np.asarray(nib.load(paths[i]).dataobj)
                np.testing.assert_array_equal(p.normalize(channel)[0], baseline[i])

    def test_normalization(self):
        x = np.array([[[0., -2., 4.]]])
        np.testing.assert_array_equal(p.normalize(x)[0], [[[0, -1, 1]]])

    def test_invalid(self):
        for x in [np.ones(3), self.x * 0, self.x > 0, np.ones_like(self.x),
                  np.full(self.x.shape, 0.1), self.x + np.nan, self.x + np.inf, self.x.astype(complex)]:
            with self.assertRaises(ValueError):
                p.normalize(x)
        for bad in [-1, 256, 1.5, np.inf, np.nan, 5]:
            with self.assertRaises(ValueError):
                p.labels(np.array([[[bad]]]))

    def test_grid(self):
        shifted = self.affine.copy()
        shifted[0, 3] = 1
        for x, a in [(self.x, shifted), (self.x, np.eye(4)), (self.x[:2], self.affine)]:
            self.write(self.ids[0], 4, x % 5, a)
            self.assertEqual(self.process()["status"], "blocked")
            self.assertFalse(self.out.exists())

    def test_full(self):
        with patch.object(p, "inventory", wraps=p.inventory) as spy:
            report = self.process()
        self.assertEqual([c.args[1] for c in spy.call_args_list], self.ids[:3])
        self.assertTrue(report["training_ready"])
        self.assertEqual(report["materialized"], dict(train=2, val=1, test=0))
        self.assertEqual((self.out / "splits.json").read_bytes(), self.data)
        with np.load(self.out / (self.ids[0] + ".npz")) as f:
            self.assertEqual(f["image"].dtype, np.float16)
            self.assertEqual(f["image"].shape, (4, 3, 4, 5))
            self.assertEqual(f["label"].dtype, np.uint8)
            np.testing.assert_array_equal(f["label"], np.minimum(self.x % 5, 3))
            meta = json.loads(str(f["metadata"]))
            self.assertEqual(meta["geometry"]["affine"], self.affine.tolist())
            self.assertEqual(meta["protocol"], "available_safe_v1")
        with self.assertRaises(ValueError):
            self.process()

    def test_manifest(self):
        self.manifest.write_bytes(self.data + b" ")
        with patch.object(p, "inventory") as spy, self.assertRaises(ValueError):
            self.process()
        spy.assert_not_called()
        for ids in [[], [self.ids[0]], ["../x"]]:
            data = json.dumps(dict(self.parts, test=ids)).encode()
            with patch.object(p, "SHA256", hashlib.sha256(data).hexdigest()), self.assertRaises(ValueError):
                p.frozen(data)

    def test_isolation(self):
        for path in (self.raw / "new", self.manifest.parent / "new", self.manifest.parent):
            with self.assertRaises(ValueError):
                p.run(self.raw, self.manifest, path)
        self.assertEqual(self.manifest.read_bytes(), self.data)

    def test_preflight(self):
        with patch.object(p, "convert") as spy:
            self.assertEqual(self.process(dry_run=True)["status"], "dry_run")
            with patch.object(p.shutil, "disk_usage") as usage:
                usage.return_value.free = 0
                self.assertEqual(self.process()["status"], "blocked")
            spy.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_pilot(self):
        r = self.process(limit=1)
        self.assertFalse(r["training_ready"])
        self.assertEqual(r["materialized"], dict(train=1, val=1, test=0))

    def test_failure(self):
        self.write(self.ids[0], 4, self.x % 5 + .5)
        r = self.process()
        self.assertEqual(json.loads((self.out / "run.json").read_bytes()), r)
        self.assertFalse(r["training_ready"])
        self.assertEqual(len(r["failures"]), 1)
        self.assertFalse((self.out / (self.ids[0] + ".npz")).exists())

    def test_atomic_failure(self):
        with patch.object(np, "savez_compressed", side_effect=OSError("failed")):
            self.assertFalse(self.process()["training_ready"])
        self.assertEqual(sorted(x.name for x in self.out.iterdir()), ["run.json", "splits.json"])

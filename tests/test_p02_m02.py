"""Synthetic P01 archives, native inference and matched training safeguards."""
import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import native_eval as ev
import train_m02 as tr
from data import preprocess_available_safe as p


class Probe(torch.nn.Module):
    """Deliberately ignores the mask so leakage is observable."""
    def forward(self, x, v, no_mod_cond):
        return x.sum(1, keepdim=True).expand(-1, 3, -1, -1, -1), x.mean((1, 2, 3, 4))


class Native(unittest.TestCase):
    def test_geometry(self):
        good = dict(shape=[240, 240, 155], spacing=[1., 1., 1.], unit="mm")
        self.assertEqual(ev.check_geometry(good), (240, 240, 155))
        for changes in (dict(shape=[16]*3), dict(unit="meter"), dict(spacing=[1, 1, 2]),
                        dict(spacing=None), dict(spacing=[1., 1., np.nan])):
            with self.assertRaises(ValueError):
                ev.check_geometry({**good, **changes})

    def test_precision(self):
        with self.assertRaises(ValueError):
            ev.check_precision("cpu", "bf16")
        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
                torch.cuda, "is_bf16_supported", return_value=False) as supported:
            with self.assertRaises(ValueError):
                ev.check_precision("cuda", "bf16")
            supported.assert_called_once_with(including_emulation=False)
        with patch.object(torch, "autocast") as cast:
            ev.model_context("bf16")
            cast.assert_called_once_with("cuda", dtype=torch.bfloat16)
        model = Probe()
        with patch.object(model, "forward", return_value=(
                torch.ones(1, 3, 2, 2, 2, dtype=torch.bfloat16), torch.ones(1, dtype=torch.bfloat16))):
            probs, peaks = ev.infer(model, torch.ones(4, 2, 2, 2), [[1]*4], "cpu", 2, 2, False)
        for result in (probs, peaks):
            self.assertEqual(result.dtype, torch.float32)
            self.assertTrue((result == torch.ones_like(result).sigmoid()).all())

    def test_group_means(self):
        scores = {}
        for m in ev.ALL_SUBSETS:
            row = ev.metrics(torch.zeros(3, 1), 0., torch.zeros(3, 1, dtype=torch.bool))
            row.update(raw_dice_WT=sum(m)/4, raw_dice_TC=m[1], raw_dice_ET=0)
            scores[ev.mask_to_name(m)] = row
        raw = ev.summarize(scores)["raw"]
        self.assertEqual(raw["T1ce_present"]["TC"], 1)
        self.assertEqual(raw["T1ce_absent"]["TC"], 0)
        self.assertEqual(raw["modalities_2"]["WT"], .5)
        self.assertEqual(raw["modalities_3"]["subsets"], 4)
        self.assertAlmostEqual(raw["all_15"]["mean"], 16/45)

    def test_coverage_and_masking(self):
        x = torch.randn(4, 7, 3, 9)
        model = Probe()
        probs, peaks = ev.infer(model, x, ev.ALL_SUBSETS, "cpu", 4, 3, False)
        self.assertEqual(probs.shape, (15, 3, 7, 3, 9))
        for i, mask in enumerate(ev.ALL_SUBSETS):
            present = torch.tensor(mask).bool()
            expected = x[present].sum(0).sigmoid()
            torch.testing.assert_close(probs[i, 0], expected)
            changed = x.clone()
            changed[~present] = float("nan")
            one, peak = ev.infer(model, changed, [mask], "cpu", 4, 3, False)
            torch.testing.assert_close(one[0], probs[i])
            torch.testing.assert_close(peak[0], peaks[i])
        with self.assertRaises(ValueError):
            ev.windows(x.shape[1:], 4, 5)

    def test_empty_and_violations(self):
        pred = torch.tensor([0., 0., 1.]).reshape(3, 1, 1, 1)
        r = ev.metrics(pred, .1, torch.zeros_like(pred, dtype=torch.bool))
        self.assertEqual(r["raw_et_outside_tc_voxels"], 1)
        self.assertEqual(r["raw_dice_WT"], 1)
        self.assertEqual(r["hierarchy_dice_WT"], 0)
        self.assertEqual(r["raw_dice_ET"], 0)
        self.assertEqual(r["et_aux_then_hierarchy_dice_ET"], 1)
        self.assertEqual(pred.sum(), 1)


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.root = self.base / "data"
        self.root.mkdir()
        self.ids = [f"BraTS-GLI-{i:05d}-000" for i in range(3)]
        splits = dict(zip(("train", "val", "test"), [[cid] for cid in self.ids]))
        data = json.dumps(splits).encode()
        (self.root / "splits.json").write_bytes(data)
        pins = patch.multiple(p, COUNTS=dict.fromkeys(splits, 1), SHA256=hashlib.sha256(data).hexdigest())
        pins.start()
        self.addCleanup(pins.stop)
        self.report = dict(protocol=p.PROTOCOL, expected=p.COUNTS, manifest_sha256=p.SHA256,
                           materialized=dict(train=1, val=1, test=0), inventoried=2, status="complete",
                           training_ready=True, pilot_limit=None, failures=[], dry_run=False)
        self.write()
        shape = (16, 16, 16)
        synthetic = patch.object(ev, "NATIVE_SHAPE", shape)
        synthetic.start()
        self.addCleanup(synthetic.stop)
        for part in ("train", "val"):
            meta = dict(protocol=p.PROTOCOL, partition=part, order=p.ORDER, manifest_sha256=p.SHA256,
                        geometry=dict(shape=shape, spacing=[1., 1., 1.], unit="mm"))
            np.savez_compressed(self.root / (splits[part][0] + ".npz"),
                                image=np.random.default_rng(7).normal(size=(4, *shape)).astype(np.float16),
                                label=np.zeros(shape, np.uint8), metadata=json.dumps(meta))
        self.args = ["--dataset", str(self.root), "--device", "cpu", "--epochs", "2", "--steps", "3",
                     "--accum", "2", "--patch", "16", "--stride", "16", "--mask-batch", "5"]

    def write(self, **changes):
        (self.root / "run.json").write_text(json.dumps({**self.report, **changes}))

    def config(self, name="pilot", exp="E00"):
        args = self.args + ["--output", str(self.base / name), "--name", name, "--experiment", exp]
        return tr.configuration(args)[0]

    def test_gate(self):
        for key, bad in dict(status="pilot", training_ready=False, pilot_limit=999,
                             manifest_sha256="changed", failures=["failed"], dry_run=True,
                             protocol="historical", materialized=dict(train=1, val=0, test=0)).items():
            self.write(**{key: bad})
            with self.assertRaisesRegex(ValueError, key):
                ev.Cohort(self.root)
        self.write()
        (self.root / "splits.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            ev.Cohort(self.root)

    def test_files_and_holdout(self):
        with patch.object(ev, "check_archive", wraps=ev.check_archive) as check:
            cohort = ev.Cohort(self.root)
        self.assertEqual([c.args[0].stem for c in check.call_args_list], self.ids[:2])
        with self.assertRaises(KeyError):
            cohort.read("test", 0)
        val = self.root / (self.ids[1]+".npz")
        val.write_bytes((self.root / (self.ids[0]+".npz")).read_bytes())
        with self.assertRaisesRegex(ValueError, "metadata"):
            ev.Cohort(self.root)
        val.unlink()
        with self.assertRaisesRegex(ValueError, "Missing"):
            ev.Cohort(self.root)

    def test_defaults(self):
        args = ["--dataset", str(self.root), "--output", str(self.base / "run"),
                "--name", "run", "--experiment", "E07", "--epochs", "7"]
        cfg, _ = tr.configuration(args)
        self.assertEqual((cfg["patch"], cfg["stride"], cfg["precision"]), (96, 96, "bf16"))
        self.assertEqual((cfg["steps"], cfg["accum"], cfg["val_every"]), (692, 4, 0))
        self.assertEqual(len(ev.windows((240, 240, 155), 96, 96)), 18)
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            tr.configuration(args[:-2])

    def test_checkpoint_before_validation_failure(self):
        cfg = dict(self.config(), val_every=1)
        with patch.object(tr, "MCMamba3D", return_value=Scalar()), patch.object(
                tr, "segmentation", lambda logits, y: logits.mean()), patch.object(
                ev, "evaluate", side_effect=RuntimeError("validation failed")):
            with self.assertRaisesRegex(RuntimeError, "validation failed"):
                tr.run(cfg, "train")
        out = Path(cfg["output"])
        self.assertEqual(tr.load_checkpoint(out / "epoch-1.pt", cfg)["updates"], 2)
        self.assertFalse(list(out.glob("validation-*.json")))

    def test_matched(self):
        a, b = self.config(), self.config("second", "E07")
        self.assertEqual({k for k in a if a[k] != b[k]}, {"name", "output", "experiment", "no_mod_cond"})
        self.assertTrue(a["no_mod_cond"])
        self.assertFalse(a["loss"]["topology"])

    def test_resume_and_rejection(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)
        cfg = self.config("first", "E07")
        cfg["model"].update(base_ch=2, d_state=2)
        out = Path(cfg["output"])
        with patch.object(tr.AnatomyCoupledTopologyLoss, "forward", side_effect=AssertionError):
            tr.run(cfg, "train")
        with self.assertRaises(FileExistsError):
            tr.run(cfg, "train")
        state = tr.load_checkpoint(out / "epoch-2.pt", cfg)
        self.assertEqual(state["updates"], 4)
        self.assertFalse(list(out.glob("validation-*.json")))
        for field in ("train_seconds", "peak_allocated_bytes", "peak_reserved_bytes"):
            self.assertIn(field, state["log"])
        first = tr.run(cfg, "evaluate")
        original_bytes = first.read_bytes()
        report = json.loads(original_bytes)
        self.assertEqual(report["epoch"], 2)
        self.assertEqual(len(report["metrics"]["subsets"]), 15)
        second = tr.run(cfg, "evaluate")
        self.assertNotEqual(first, second)
        self.assertEqual(first.read_bytes(), original_bytes)
        self.assertEqual(second.read_bytes(), original_bytes)
        for changes in (dict(loss={}), dict(preprocessing="old"), dict(no_mod_cond=True), dict(seed=1), dict(precision="bf16")):
            with self.assertRaises(ValueError):
                tr.load_checkpoint(out / "epoch-1.pt", {**cfg, **changes})
        other = dict(cfg, name="second", output=str(self.base / "second"))
        original = tr.train_epoch
        def interrupt(model, loader, optimizer, settings):
            if (self.base / "second" / "epoch-1.pt").exists():
                raise InterruptedError
            return original(model, loader, optimizer, settings)
        with patch.object(tr, "train_epoch", interrupt), self.assertRaises(InterruptedError):
            tr.run(other, "train")
        tr.run(other, "resume")
        resumed = tr.load_checkpoint(self.base / "second" / "epoch-2.pt", other)
        for key, val in state["model"].items():
            self.assertTrue(torch.equal(val, resumed["model"][key]), key)
        self.assertEqual(report["metrics"], json.loads(tr.run(other, "evaluate").read_bytes())["metrics"])


class Scalar(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.))

    def forward(self, x, v, no_mod_cond):
        return x * self.weight, None


class Safeguards(unittest.TestCase):
    def setUp(self):
        self.model = Scalar()
        self.opt = torch.optim.SGD(self.model.parameters(), lr=1.)
        self.cfg = dict(accum=2, device="cpu", precision="fp32", no_mod_cond=True, clip_norm=100.)
        self.loader = [(torch.tensor(x), torch.tensor(0), torch.tensor(0)) for x in (1., 3., 5.)]

    def step(self):
        with patch.object(tr, "segmentation", lambda x, y: x):
            return tr.train_epoch(self.model, self.loader, self.opt, self.cfg)

    def test_progress_and_loss_precision(self):
        self.loader = self.loader * 9
        def loss(x, y):
            self.assertEqual(x.dtype, torch.float32)
            return x
        with patch.object(tr, "segmentation", loss), patch("builtins.print") as log:
            self.model.to(torch.bfloat16)
            self.loader = [(x.bfloat16(), y, v) for x, y, v in self.loader]
            tr.train_epoch(self.model, self.loader, self.opt, self.cfg)
        self.assertIn("Microbatch 25/27", log.call_args.args[0])

    def test_short_group(self):
        self.assertEqual(self.step()[1], 2)
        self.assertEqual(self.model.weight.item(), -7.)

    def test_nonfinite(self):
        with torch.no_grad():
            self.model.weight.fill_(float("nan"))
        with self.assertRaisesRegex(FloatingPointError, "parameter"):
            tr.finite(self.model)
        with self.assertRaisesRegex(FloatingPointError, "loss"):
            self.step()
        with torch.no_grad():
            self.model.weight.zero_()
        self.model.weight.register_hook(lambda g: g * float("inf"))
        with self.assertRaisesRegex(FloatingPointError, "gradient"):
            self.step()

    def test_seeds(self):
        def sample():
            generator = tr.seed_all(7)
            tr.seed_worker(0)
            return random.random(), np.random.rand(), torch.rand(1).item(), torch.rand(1, generator=generator).item()
        self.assertEqual(sample(), sample())

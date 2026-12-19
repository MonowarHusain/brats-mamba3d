"""P02 native-grid validation. Only train and val paths are constructed."""
from contextlib import nullcontext
import itertools
import json
import random
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import preprocess_available_safe as p01
from losses.topology_loss import label_to_regions

PROTOCOL = "native_grid_v1"
THRESHOLD = 0.5
ET_PEAK = 0.35
ET_VOLUME = 50


NATIVE_SHAPE = (240, 240, 155)


def check_geometry(geometry):
    shape = tuple(geometry["shape"])
    spacing = geometry.get("spacing")
    if (shape != NATIVE_SHAPE or any(type(n) is not int for n in shape)
            or geometry.get("unit") != "mm" or not isinstance(spacing, list)
            or len(spacing) != 3 or any(type(n) not in (int, float) for n in spacing)
            or not np.allclose(spacing, 1., atol=1e-4, rtol=0)):
        raise ValueError(f"Expected native shape {NATIVE_SHAPE} and 1 mm isotropic spacing")
    return shape


def check_archive(path, part):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or redirected archive: {path}")
    with zipfile.ZipFile(path) as z:
        if sorted(z.namelist()) != ["image.npy", "label.npy", "metadata.npy"]:
            raise ValueError(f"Invalid NPZ members: {path}")
        with z.open("metadata.npy") as f:
            meta = json.loads(str(np.load(f, allow_pickle=False)))
        shape = check_geometry(meta["geometry"])
        if (meta["protocol"] != p01.PROTOCOL or meta["partition"] != part
                or meta["manifest_sha256"] != p01.SHA256 or meta["order"] != list(p01.ORDER)):
            raise ValueError(f"P01 metadata mismatch: {path}")
        for name, dims, dtype in (("image.npy", (4, *shape), np.float16),
                                  ("label.npy", shape, np.uint8)):
            with z.open(name) as f:
                fmt = np.lib.format
                if fmt.read_magic(f) != (1, 0):
                    raise ValueError(f"Unexpected P01 array format: {path}")
                actual, _, kind = fmt.read_array_header_1_0(f)
                if actual != dims or kind != dtype or z.getinfo(name).file_size != f.tell() + kind.itemsize * np.prod(dims):
                    raise ValueError(f"Invalid array header: {path}")


class Cohort:
    def __init__(self, root):
        root = Path(root).resolve(strict=True)
        report = json.loads((root / "run.json").read_bytes())
        splits = p01.frozen((root / "splits.json").read_bytes())
        counts = dict(p01.COUNTS, test=0)
        expected = dict(protocol=p01.PROTOCOL, manifest_sha256=p01.SHA256,
                        expected=p01.COUNTS, materialized=counts, inventoried=sum(counts.values()),
                        failures=[], dry_run=False, pilot_limit=None, training_ready=True, status="complete")
        for key, value in expected.items():
            if key not in report or type(report[key]) != type(value) or report[key] != value:
                raise ValueError(f"Dataset rejected: run.json {key}")
        self.files = {}
        for part in ("train", "val"):
            paths = [root / f"{cid}.npz" for cid in splits[part]]
            for path in paths:
                check_archive(path, part)
            self.files[part] = paths

    def read(self, part, index):
        path = self.files[part][index]
        with np.load(path, allow_pickle=False) as archive:
            image, label = archive["image"], archive["label"]
        if not np.isfinite(image).all() or label.max() > 3:
            raise ValueError(f"Invalid P01 payload: {path}")
        return image, label


ALL_SUBSETS = [list(m) for m in itertools.product((0, 1), repeat=4) if any(m)]


def mask_to_name(mask):
    return "+".join(name for name, present in zip(p01.ORDER, mask) if present)


class Patches(torch.utils.data.Dataset):
    """Reuse the historical train-only random patch sampler after P01 validation."""
    def __init__(self, cohort, patch):
        self.cohort = cohort
        self.patch_size = (patch,) * 3

    def __len__(self):
        return len(self.cohort.files["train"])

    def __getitem__(self, index):
        x, y = self.cohort.read("train", index)
        if any(n < p for n, p in zip(y.shape, self.patch_size)):
            raise ValueError("Training patch exceeds native grid")
        if random.random() < .75 and y.any():
            fg = np.flatnonzero(y)
            center = np.unravel_index(random.choice(fg), y.shape)
            starts = [max(0, min(n-p, int(c)-p//2+random.randint(-12, 12)))
                      for n, p, c in zip(y.shape, self.patch_size, center)]
        else:
            starts = [random.randint(0, n-p) for n, p in zip(y.shape, self.patch_size)]
        box = tuple(slice(i, i+p) for i, p in zip(starts, self.patch_size))
        x, y = x[(slice(None), *box)], y[box]
        for axis in range(3):
            if random.random() < 0.5:
                x, y = np.flip(x, axis+1), np.flip(y, axis)
        mask = torch.tensor(random.choice(ALL_SUBSETS), dtype=torch.float32)
        image = torch.from_numpy(x.astype(np.float32))
        image.masked_fill_(~mask.bool()[:, None, None, None], 0)
        return image, torch.from_numpy(y.astype(np.int64)), mask


def windows(shape, patch, stride):
    if not 0 < stride <= patch:
        raise ValueError("Require 0 < stride <= patch")
    axes = []
    for n in shape:
        last = max(0, n - patch)
        axes.append([slice(i, i + patch) for i in [*range(0, last, stride), last]])
    return list(itertools.product(*axes))


def check_precision(device, precision):
    if precision == "fp32":
        return
    if (precision != "bf16" or torch.device(device).type != "cuda"
            or not torch.cuda.is_available()
            or not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise ValueError("BF16 requires a CUDA device with native bfloat16 support")


def model_context(precision):
    return torch.autocast("cuda", dtype=torch.bfloat16) if precision == "bf16" else nullcontext()


@torch.no_grad()
def infer(model, image, masks, device, patch, stride, no_mod_cond, precision="fp32"):
    """One mask batch, CPU input and output. No labels or intensity-derived bounds."""
    check_precision(device, precision)
    model.eval()
    v = torch.tensor(masks, dtype=torch.float32, device=device)
    if not len(masks) or any(list(m) not in ALL_SUBSETS for m in masks):
        raise ValueError("Invalid mask batch")
    native = image.shape[1:]
    pads = [p for n in reversed(native) for p in (0, max(0, patch-n))]
    x = F.pad(image, pads) if any(pads) else image
    total = torch.zeros(len(masks), 3, *x.shape[1:])
    count = torch.zeros(x.shape[1:])
    peak = torch.zeros(len(masks))
    for box in windows(native, patch, stride):
        tile = x[(slice(None), *box)].to(device=device, dtype=torch.float32)
        batch = tile.expand(len(masks), -1, -1, -1, -1).masked_fill(
            ~v.bool()[:, :, None, None, None], 0)
        with model_context(precision):
            logits, aux = model(batch, v, no_mod_cond=no_mod_cond)
        if not torch.isfinite(logits).all() or not torch.isfinite(aux).all():
            raise FloatingPointError("Non-finite validation logits")
        total[(..., *box)] += logits.float().sigmoid().cpu()
        count[box] += 1
        peak = torch.maximum(peak, aux.float().sigmoid().reshape(-1).cpu())
    total.div_(count)
    return total[(..., *(slice(n) for n in native))], peak


def hierarchy(raw):
    wt, tc, et = raw
    return torch.stack((wt | tc | et, tc | et, et))


def metrics(prob, peak, target):
    raw = prob > THRESHOLD
    wt, tc, et = raw
    gated = raw.clone()
    if peak < ET_PEAK and et.sum() < ET_VOLUME:
        gated[2].zero_()
    result = {"raw_et_outside_tc_voxels": int((et & ~tc).sum()),
              "raw_tc_outside_wt_voxels": int((tc & ~wt).sum())}
    target_counts = [int(torch.count_nonzero(t)) for t in target]
    for stage, pred in (("raw", raw), ("hierarchy", hierarchy(raw)),
                        ("et_aux", gated), ("et_aux_then_hierarchy", hierarchy(gated))):
        for name, a, b, count in zip(("WT", "TC", "ET"), pred, target, target_counts):
            denom = int(torch.count_nonzero(a)) + count
            result[f"{stage}_dice_{name}"] = 2 * int(torch.count_nonzero(a & b)) / denom if denom else 1.
    return result


def summarize(scores):
    groups = {"all_15": ALL_SUBSETS}
    for count in range(1, 5):
        groups[f"modalities_{count}"] = [m for m in ALL_SUBSETS if sum(m) == count]
    groups["T1ce_present"] = [m for m in ALL_SUBSETS if m[1]]
    groups["T1ce_absent"] = [m for m in ALL_SUBSETS if not m[1]]
    summary = {}
    for stage in ("raw", "hierarchy", "et_aux", "et_aux_then_hierarchy"):
        summary[stage] = {}
        for name, masks in groups.items():
            regions = {}
            for region in ("WT", "TC", "ET"):
                values = [scores[mask_to_name(m)][f"{stage}_dice_{region}"] for m in masks]
                regions[region] = sum(values) / len(values)
            summary[stage][name] = dict(**regions, mean=sum(regions.values()) / 3, subsets=len(masks))
    return summary


def evaluate(model, cohort, cfg):
    n = len(cohort.files["val"])
    size = cfg["mask_batch"]
    if not 1 <= size <= 15:
        raise ValueError("Mask batch must be 1..15")
    scores = {}
    for i in range(n):
        x, y = cohort.read("val", i)
        truth = label_to_regions(torch.from_numpy(y)[None])[0].bool()
        for j in range(0, 15, size):
            masks = ALL_SUBSETS[j:j+size]
            probs, peaks = infer(model, torch.from_numpy(x), masks, cfg["device"],
                                 cfg["patch"], cfg["stride"], cfg["no_mod_cond"], cfg["precision"])
            for k, mask in enumerate(masks):
                row = scores.setdefault(mask_to_name(mask), {})
                for key, value in metrics(probs[k], peaks[k], truth).items():
                    row[key] = row.get(key, 0) + value
            del probs
        print(f"Validation {i+1}/{n}", flush=True)
    for row in scores.values():
        for key in row:
            if "_dice_" in key:
                row[key] /= n
    return dict(protocol=PROTOCOL, cases=n, primary="raw",
                diagnostic=["et_aux", "et_aux_then_hierarchy"],
                summary=summarize(scores), subsets=scores)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate P01 train/val inventory and array headers")
    parser.add_argument("--dataset", required=True)
    checked = Cohort(parser.parse_args().dataset)
    print(json.dumps({part: len(paths) for part, paths in checked.files.items()}))

"""Matched E00/E07 pilots with epoch-boundary resume and P02 validation."""
import argparse
import json
import math
import os
import tempfile
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from checkpoint_protocol import conditioning_metadata, validate_resume
from data import preprocess_available_safe as p01
from losses.topology_loss import AnatomyCoupledTopologyLoss, label_to_regions
from models.mc_mamba3d import MCMamba3D
import native_eval as p02


def configuration(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--experiment", choices=["E00", "E07"], required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--precision", choices=["fp32", "bf16"])
    parser.add_argument("--lr", type=float, default=1e-4)
    for name, default in dict(seed=42, workers=0, steps=692, accum=4,
                              val_every=0, patch=96, stride=96, mask_batch=1).items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--resume", action="store_true")
    actions.add_argument("--evaluate", action="store_true")
    cfg = vars(parser.parse_args(argv))
    if cfg["precision"] is None:
        cfg["precision"] = "bf16" if cfg["device"] == "cuda" else "fp32"
    action = "resume" if cfg.pop("resume") else "train"
    if cfg.pop("evaluate"):
        action = "evaluate"
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", cfg["name"])
            or cfg["name"].endswith(".") or not 0 <= cfg["seed"] < 2**32
            or cfg["val_every"] < 0 or cfg["workers"] < 0 or not math.isfinite(cfg["lr"]) or cfg["lr"] <= 0
            or min(cfg[k] for k in ("epochs", "steps", "accum", "patch", "stride", "mask_batch")) < 1
            or cfg["patch"] % 16 or cfg["stride"] > cfg["patch"] or cfg["mask_batch"] > 15):
        parser.error("Invalid name, budget, seed, learning rate or window settings")
    root = Path(cfg["dataset"]).resolve(strict=True)
    out = Path(cfg["output"]).resolve()
    if out.name != cfg["name"] or root == out or root in out.parents or out in root.parents:
        parser.error("Use a separate output directory named exactly --name")
    cfg.update(dataset=str(root), output=str(out), training="m02.1",
               preprocessing=p01.PROTOCOL, manifest_sha256=p01.SHA256, evaluation=p02.PROTOCOL,
               inference=dict(threshold=p02.THRESHOLD, et_peak=p02.ET_PEAK, et_voxels=p02.ET_VOLUME,
                              overlap="mean_probability", masks=p02.ALL_SUBSETS),
               sampling=dict(foreground_probability=.75, jitter=12, flip_probability=.5),
               model=dict(in_channels=4, base_ch=24, d_state=8),
               loss=dict(dice=1, bce=1, eps=1e-5, topology=False, et_aux=False),
               optimizer="AdamW", weight_decay=1e-4, scheduler="CosineAnnealingLR",
               batch_size=1, clip_norm=1.0,
               **conditioning_metadata(cfg["experiment"] == "E00"))
    return cfg, action


def seed_worker(worker_id):
    seed = torch.initial_seed()
    random.seed(seed)
    np.random.seed(seed % 2**32)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return torch.Generator().manual_seed(seed)


def rng_state(generator):
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(kind, keys.tolist(), pos, has_gauss, cached),
                torch=torch.get_rng_state(), loader=generator.get_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore(state, generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    generator.set_state(state["loader"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def finite(model, gradients=False):
    checks = {}
    for name, param in model.named_parameters():
        value = param.grad if gradients else param
        if value is not None:
            checks[name] = torch.isfinite(value).all()
    if not checks:
        raise RuntimeError("No gradients" if gradients else "No parameters")
    if not torch.stack(list(checks.values())).all():
        kind = "gradient" if gradients else "parameter"
        bad = next(name for name, ok in checks.items() if not ok)
        raise FloatingPointError(f"Non-finite {kind}: {bad}")


def segmentation(logits, labels):
    targets = label_to_regions(labels)
    dice = AnatomyCoupledTopologyLoss().soft_dice_loss(logits.sigmoid(), targets)
    return dice + torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)


def train_epoch(model, loader, optimizer, cfg):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    updates = 0
    total = 0.
    for i, batch in enumerate(loader):
        x, y, mask = (t.to(cfg["device"]) for t in batch)
        with p02.model_context(cfg["precision"]):
            logits, _ = model(x, mask, no_mod_cond=cfg["no_mod_cond"])
        loss = segmentation(logits.float(), y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at microbatch {i+1}")
        total += loss.item()
        accum = cfg["accum"]
        group = min(accum, len(loader) - i // accum * accum)
        (loss / group).backward()
        finite(model, gradients=True)
        if (i+1) % accum == 0 or i+1 == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_norm"], error_if_nonfinite=True)
            optimizer.step()
            finite(model)
            optimizer.zero_grad(set_to_none=True)
            updates += 1
        if (i+1) % 25 == 0:
            print(f"Microbatch {i+1}/{len(loader)} loss={total/(i+1):.6g} "
                  f"epoch_updates={updates}", flush=True)
    return total / len(loader), updates


def load_checkpoint(path, cfg):
    state = torch.load(path, map_location="cpu", weights_only=True)
    validate_resume(state, cfg["no_mod_cond"])
    if state.get("config") != cfg:
        raise ValueError("Incompatible experiment configuration")
    epoch = state["epoch"]
    if not 1 <= epoch <= cfg["epochs"] or state["updates"] != epoch * math.ceil(cfg["steps"]/cfg["accum"]):
        raise ValueError("Invalid checkpoint progress")
    return state


def save_json(path, data):
    p01.atomic(path, lambda f: f.write(json.dumps(data, indent=2, allow_nan=False).encode()))


def validate_epoch(model, cohort, cfg, epoch):
    metrics = p02.evaluate(model, cohort, cfg)
    data = dict(epoch=epoch, checkpoint=f"epoch-{epoch}.pt", config=cfg, metrics=metrics)
    out = Path(cfg["output"])
    # Link a complete file into place exclusively, even for concurrent evaluations.
    with tempfile.TemporaryDirectory(dir=out) as folder:
        tmp = Path(folder) / "metrics.json"
        save_json(tmp, data)
        for index in range(1, 1000000):
            path = out / f"validation-epoch-{epoch}-{index}.json"
            try:
                os.link(tmp, path)
            except FileExistsError:
                continue
            print(f"Validation saved to {path}", flush=True)
            print(json.dumps(metrics["summary"]["raw"], indent=2))
            return path
        raise FileExistsError("Exhausted validation filenames")


def run(cfg, action):
    p02.check_precision(cfg["device"], cfg["precision"])
    out = Path(cfg["output"])
    if action == "train" and out.exists():
        raise FileExistsError(f"Experiment exists: {out}")
    cohort = p02.Cohort(cfg["dataset"])
    generator = seed_all(cfg["seed"])
    device = cfg["device"]
    model = MCMamba3D(**cfg["model"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    epoch = updates = 0
    if action == "train":
        out.mkdir(parents=True)
        save_json(out / "config.json", cfg)
    else:
        if json.loads((out / "config.json").read_bytes()) != cfg:
            raise ValueError("Experiment config mismatch")
        paths = list(out.glob("epoch-*.pt"))
        if not paths:
            raise ValueError("No completed checkpoint")
        path = max(paths, key=lambda p: int(p.stem.split("-")[1]))
        state = load_checkpoint(path, cfg)
        model.load_state_dict(state["model"])
        if action == "resume":
            opt.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
        epoch, updates = state["epoch"], state["updates"]
        if path.name != f"epoch-{epoch}.pt":
            raise ValueError("Checkpoint filename mismatch")
        restore(state["rng"], generator)
        del state
    finite(model)
    if action == "evaluate":
        return validate_epoch(model, cohort, cfg, epoch)
    dataset = p02.Patches(cohort, cfg["patch"])
    sampler = RandomSampler(dataset, num_samples=cfg["steps"], generator=generator)
    loader = DataLoader(dataset, sampler=sampler, generator=generator, worker_init_fn=seed_worker,
                        num_workers=cfg["workers"], batch_size=1)
    lock = out / ".running"
    lock.touch(exist_ok=False)
    try:
        for current in range(epoch+1, cfg["epochs"]+1):
            dest = out / f"epoch-{current}.pt"
            if dest.exists() or dest.is_symlink():
                raise FileExistsError(dest)
            print(f"Training epoch {current}/{cfg['epochs']}", flush=True)
            start = time.monotonic()
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            lr = opt.param_groups[0]["lr"]
            loss, steps = train_epoch(model, loader, opt, cfg)
            updates += steps
            scheduler.step()
            if device == "cuda":
                torch.cuda.synchronize()
            log = dict(epoch=current, updates=updates, epoch_updates=steps, loss=loss, lr=lr,
                       train_seconds=time.monotonic()-start,
                       peak_allocated_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
                       peak_reserved_bytes=torch.cuda.max_memory_reserved() if device == "cuda" else 0)
            print(json.dumps(log), flush=True)
            state = dict(**conditioning_metadata(cfg["no_mod_cond"]), config=cfg, epoch=current,
                         updates=updates, model=model.state_dict(), optimizer=opt.state_dict(),
                         scheduler=scheduler.state_dict(), rng=rng_state(generator), log=log)
            p01.atomic(dest, lambda f: torch.save(state, f))
            save_json(out / f"epoch-{current}.json", log)
            every = cfg["val_every"]
            if every and (current % every == 0 or current == cfg["epochs"]):
                validate_epoch(model, cohort, cfg, current)
    finally:
        lock.unlink()


if __name__ == "__main__":
    run(*configuration())

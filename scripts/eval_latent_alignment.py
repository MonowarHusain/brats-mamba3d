import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import csv
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import BraTS23MissingModalityDataset, mask_to_name
from checkpoint_protocol import evaluation_mode
from models.mc_mamba3d import MCMamba3D

ALL_15_MASKS = [
    [0, 0, 0, 1], [0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0],
    [0, 0, 1, 1], [1, 0, 0, 1], [0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 1, 0], [1, 1, 0, 0],
    [1, 0, 1, 1], [0, 1, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0],
    [1, 1, 1, 1],
]


@torch.no_grad()
def run_alignment(ckpt_path: str, proc_dir: str, out_dir: str, max_vols: int = 25):
    device = torch.device("cuda")
    val_ds = BraTS23MissingModalityDataset(proc_dir, split="val", fixed_mask=[1, 1, 1, 1])
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    model = MCMamba3D(in_channels=4, base_ch=24, d_state=8).to(device).eval()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    no_mod_cond = evaluation_mode(ckpt)
    model.load_state_dict(ckpt["model"])

    # Hook all Mamba / S6 blocks (fallback to top-level submodules)
    target_modules = [
        (name, m) for name, m in model.named_modules()
        if any(k in m.__class__.__name__.lower() for k in ("mamba", "s6"))
        and len(list(m.children())) > 0
    ]
    if not target_modules:
        target_modules = [(name, m) for name, m in model.named_children()]

    feats = {}
    hooks = []
    for name, mod in target_modules:
        def make_hook(layer_name):
            def hook_fn(_, __, output):
                out = output[0] if isinstance(output, tuple) else output
                if torch.is_tensor(out) and out.ndim >= 3:
                    feats[layer_name] = out.detach().float().flatten(1)
            return hook_fn
        hooks.append(mod.register_forward_hook(make_hook(name)))

    layer_names = [n for n, _ in target_modules]
    all_v = torch.tensor(ALL_15_MASKS, dtype=torch.float32, device=device)
    sim_accum = {n: torch.zeros(15, device=device) for n in layer_names}
    count = 0

    for vol_idx, batch in enumerate(tqdm(val_loader, total=min(max_vols, len(val_loader)), desc="Latent Alignment")):
        if vol_idx >= max_vols:
            break
        img = batch["image"].to(device, non_blocking=True)
        _, _, D, H, W = img.shape
        cz, cy, cx = D // 2, H // 2, W // 2
        crop = img[:, :, cz - 48 : cz + 48, cy - 48 : cy + 48, cx - 48 : cx + 48]

        patches = crop.expand(15, -1, -1, -1, -1)
        feats.clear()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(patches, all_v, no_mod_cond=no_mod_cond)

        for n in layer_names:
            if n in feats and feats[n].shape[0] == 15:
                full_vec = feats[n][14:15].expand_as(feats[n])
                sim_accum[n] += F.cosine_similarity(feats[n], full_vec, dim=1)
        count += 1

    for h in hooks:
        h.remove()

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "latent_alignment.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Subset", "Num_Mods"] + layer_names + ["Mean_Cosine_Sim"])
        for idx, mask in enumerate(ALL_15_MASKS):
            vals = [(sim_accum[n][idx] / max(1, count)).item() for n in layer_names]
            w.writerow([mask_to_name(mask), sum(mask)] + [f"{v:.4f}" for v in vals] + [f"{sum(vals)/len(vals):.4f}"])

    print(f"\nSaved latent alignment matrix ({len(layer_names)} blocks x 15 subsets) -> {csv_path}")


if __name__ == "__main__":
    t0 = time.time()
    run_alignment(
        ckpt_path=r"D:\USER2\backups\mcmamba3d_base\final_ep33\best_model.pt",
        proc_dir=r"C:\USER2\datasets\BraTS2023_proc",
        out_dir="results/mcmamba3d_base",
    )
    print(f"Completed in {time.time() - t0:.1f}s")

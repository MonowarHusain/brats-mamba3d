import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import csv
import time
import argparse
import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import BraTS23MissingModalityDataset, mask_to_name
from checkpoint_protocol import evaluation_mode
from models.mc_mamba3d import MCMamba3D
from losses.topology_loss import label_to_regions
from train import compute_brats_dice

CLINICAL_MASKS = [
    [1, 1, 1, 1],  # Full (4 modalities)
    [1, 1, 0, 1],  # T1 + T1ce + FLAIR (Best 3-mod)
    [0, 1, 0, 1],  # T1ce + FLAIR (Minimal 2-mod)
    [1, 0, 1, 1],  # T1 + T2 + FLAIR (Contrast-free)
    [0, 0, 0, 1],  # FLAIR only
    [0, 1, 0, 0],  # T1ce only
]


def pad_bounds(lo: int, hi: int, min_len: int, max_dim: int) -> tuple[int, int]:
    span = hi - lo
    if span < min_len:
        deficit = min_len - span
        lo = max(0, lo - deficit // 2)
        hi = min(max_dim, lo + min_len)
        if hi - lo < min_len:
            lo = max(0, hi - min_len)
    return lo, hi


def compute_brats_hd95(pred_bin: torch.Tensor, target_bin: torch.Tensor) -> list[float]:
    """Computes [WT, TC, ET] 95% Hausdorff Distance (mm) at 1mm isotropic spacing."""
    hd95_vals = []
    for c in range(3):
        p = pred_bin[0, c].cpu().numpy().astype(bool)
        t = target_bin[0, c].cpu().numpy().astype(bool)
        p_any = p.any()
        t_any = t.any()

        if not p_any and not t_any:
            hd95_vals.append(0.0)
            continue
        if p_any != t_any:
            hd95_vals.append(373.13)  # Standard BraTS 240x240x155 diagonal penalty
            continue

        union = p | t
        nz = np.argwhere(union)
        lo = np.maximum(0, nz.min(axis=0) - 2)
        hi = np.minimum(p.shape, nz.max(axis=0) + 3)

        p_c = p[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        t_c = t[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]

        p_surf = p_c ^ binary_erosion(p_c)
        t_surf = t_c ^ binary_erosion(t_c)

        d_p2t = distance_transform_edt(~t_surf)[p_surf]
        d_t2p = distance_transform_edt(~p_surf)[t_surf]
        hd95_vals.append(float(np.percentile(np.concatenate([d_p2t, d_t2p]), 95)))
    return hd95_vals


def regions_to_vis_mask(reg: np.ndarray) -> np.ndarray:
    """Converts [3, D, H, W] binary (WT, TC, ET) into 0=BG, 1=TC, 2=ED, 3=ET."""
    vis = np.zeros(reg.shape[1:], dtype=np.uint8)
    vis[reg[0] > 0.5] = 2
    vis[reg[1] > 0.5] = 1
    vis[reg[2] > 0.5] = 3
    return vis


@torch.no_grad()
def run_eval(model, val_loader, device, out_dir, ckpt_epoch, mask_chunk=3, *, no_mod_cond=False):
    model.eval()
    os.makedirs(out_dir, exist_ok=True)
    num_m = len(CLINICAL_MASKS)
    all_v = torch.tensor(CLINICAL_MASKS, dtype=torch.float32, device=device)

    dice_store = {i: {"WT": [], "TC": [], "ET": []} for i in range(num_m)}
    hd95_store = {i: {"WT": [], "TC": [], "ET": []} for i in range(num_m)}
    qual_cases = {}
    target_indices = {5, 25, 55}
    pd, ph, pw = 96, 96, 96

    for vol_idx, batch in enumerate(tqdm(val_loader, desc="HD95 + Qualitative Eval")):
        img = batch["image"].to(device, non_blocking=True)
        lbl = batch["label"].to(device, non_blocking=True)
        targets = label_to_regions(lbl)
        _, _, D, H, W = img.shape

        nz = (img[0].abs().sum(dim=0) > 0).nonzero(as_tuple=False)
        if nz.numel() > 0:
            z0_b, y0_b, x0_b = nz.min(dim=0).values.tolist()
            z1_b, y1_b, x1_b = (nz.max(dim=0).values + 1).tolist()
            z0_b, z1_b = pad_bounds(z0_b, z1_b, pd, D)
            y0_b, y1_b = pad_bounds(y0_b, y1_b, ph, H)
            x0_b, x1_b = pad_bounds(x0_b, x1_b, pw, W)
        else:
            z0_b, z1_b, y0_b, y1_b, x0_b, x1_b = 0, D, 0, H, 0, W

        img_crop = img[:, :, z0_b:z1_b, y0_b:y1_b, x0_b:x1_b]
        _, _, Dc, Hc, Wc = img_crop.shape

        z_starts = list(range(0, max(1, Dc - pd + 1), pd))
        if z_starts[-1] + pd < Dc:
            z_starts.append(Dc - pd)
        y_starts = list(range(0, max(1, Hc - ph + 1), ph))
        if y_starts[-1] + ph < Hc:
            y_starts.append(Hc - ph)
        x_starts = list(range(0, max(1, Wc - pw + 1), pw))
        if x_starts[-1] + pw < Wc:
            x_starts.append(Wc - pw)

        vol_preds = []
        for m_start in range(0, num_m, mask_chunk):
            v_chunk = all_v[m_start : m_start + mask_chunk]
            B_m = v_chunk.shape[0]
            prob_sum = torch.zeros((B_m, 3, Dc, Hc, Wc), device=device, dtype=torch.float32)
            count_map = torch.zeros((1, 1, Dc, Hc, Wc), device=device, dtype=torch.float32)
            max_et = torch.zeros((B_m,), device=device, dtype=torch.float32)

            for z0 in z_starts:
                for y0 in y_starts:
                    for x0 in x_starts:
                        patch = img_crop[:, :, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw].expand(B_m, -1, -1, -1, -1)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            logits, et_logit = model(patch, v_chunk, no_mod_cond=no_mod_cond)
                            probs = torch.sigmoid(logits)
                            et_p = torch.sigmoid(et_logit).view(B_m)
                        prob_sum[:, :, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += probs.float()
                        count_map[:, :, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += 1.0
                        max_et = torch.maximum(max_et, et_p.float())

            probs_full = torch.zeros((B_m, 3, D, H, W), device=device, dtype=torch.float32)
            probs_full[:, :, z0_b:z1_b, y0_b:y1_b, x0_b:x1_b] = prob_sum / count_map.clamp(min=1.0)
            pred_bin = (probs_full > 0.5).float()

            for i in range(B_m):
                idx = m_start + i
                pb = pred_bin[i : i + 1]
                if max_et[i].item() < 0.35 and pb[0, 2].sum() < 50:
                    pb[0, 2] = 0.0
                pb[0, 1] = torch.maximum(pb[0, 1], pb[0, 2])
                pb[0, 0] = torch.maximum(pb[0, 0], pb[0, 1])

                d_wt, d_tc, d_et = compute_brats_dice(pb, targets)
                h_wt, h_tc, h_et = compute_brats_hd95(pb, targets)

                dice_store[idx]["WT"].append(d_wt * 100.0)
                dice_store[idx]["TC"].append(d_tc * 100.0)
                dice_store[idx]["ET"].append(d_et * 100.0)
                hd95_store[idx]["WT"].append(h_wt)
                hd95_store[idx]["TC"].append(h_tc)
                hd95_store[idx]["ET"].append(h_et)

                if vol_idx in target_indices:
                    vol_preds.append(regions_to_vis_mask(pb[0].cpu().numpy()))

        if vol_idx in target_indices:
            gt_np = targets[0].cpu().numpy()
            et_areas = gt_np[2].sum(axis=(1, 2))
            wt_areas = gt_np[0].sum(axis=(1, 2))
            z_slice = int(np.argmax(et_areas if et_areas.max() > 0 else wt_areas))
            gt_vis = regions_to_vis_mask(gt_np)

            qual_cases[f"case_{vol_idx}_mri"] = img[0, :, z_slice].cpu().numpy()
            qual_cases[f"case_{vol_idx}_gt"] = gt_vis[z_slice]
            for m_i, vp in enumerate(vol_preds):
                qual_cases[f"case_{vol_idx}_pred_{m_i}"] = vp[z_slice]

    np.savez_compressed(os.path.join(out_dir, "qualitative_slices.npz"), **qual_cases)

    csv_path = os.path.join(out_dir, "results_hd95.csv")
    tex_path = os.path.join(out_dir, "results_hd95.tex")
    rows = []
    for i, mask in enumerate(CLINICAL_MASKS):
        name = mask_to_name(mask)
        d_wt = np.mean(dice_store[i]["WT"])
        d_tc = np.mean(dice_store[i]["TC"])
        d_et = np.mean(dice_store[i]["ET"])
        h_wt = np.mean(hd95_store[i]["WT"])
        h_tc = np.mean(hd95_store[i]["TC"])
        h_et = np.mean(hd95_store[i]["ET"])
        rows.append((name, d_wt, d_tc, d_et, (d_wt + d_tc + d_et) / 3.0, h_wt, h_tc, h_et, (h_wt + h_tc + h_et) / 3.0))

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Subset", "WT_Dice", "TC_Dice", "ET_Dice", "Mean_Dice", "WT_HD95", "TC_HD95", "ET_HD95", "Mean_HD95"])
        for r in rows:
            w.writerow([r[0]] + [f"{val:.2f}" for val in r[1:]])

    with open(tex_path, "w") as f:
        f.write("\\begin{table}[htbp]\n\\centering\n")
        f.write(f"\\caption{{Dice (\\%) and 95\\% Hausdorff Distance (HD95, mm) across representative clinical modality subsets (Epoch {ckpt_epoch}).}}\n")
        f.write("\\label{tab:brats23_hd95}\n")
        f.write("\\begin{tabular}{l|cccc|cccc}\n\\toprule\n")
        f.write("\\textbf{Available Modalities} & \\textbf{WT} & \\textbf{TC} & \\textbf{ET} & \\textbf{Mean} & \\textbf{WT} & \\textbf{TC} & \\textbf{ET} & \\textbf{Mean} \\\\\n")
        f.write(" & \\multicolumn{4}{c|}{Dice (\\%) $\\uparrow$} & \\multicolumn{4}{c}{HD95 (mm) $\\downarrow$} \\\\\n\\midrule\n")
        for r in rows:
            f.write(f"{r[0]} & {r[1]:.2f} & {r[2]:.2f} & {r[3]:.2f} & {r[4]:.2f} & {r[5]:.2f} & {r[6]:.2f} & {r[7]:.2f} & {r[8]:.2f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    print("\n" + "=" * 86)
    print(f"{'Subset':<20} | {'WT Dice':>7} {'TC Dice':>7} {'ET Dice':>7} {'Mean':>7} | {'WT HD95':>7} {'TC HD95':>7} {'ET HD95':>7} {'Mean':>7}")
    print("-" * 86)
    for r in rows:
        print(f"{r[0]:<20} | {r[1]:>6.2f}% {r[2]:>6.2f}% {r[3]:>6.2f}% {r[4]:>6.2f}% | {r[5]:>6.2f}  {r[6]:>6.2f}  {r[7]:>6.2f}  {r[8]:>6.2f}")
    print("=" * 86)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--proc_dir", type=str, default=r"C:\USER2\datasets\BraTS2023_proc")
    parser.add_argument("--ckpt", type=str, default=r"D:\USER2\backups\mcmamba3d_base\final_ep33\best_model.pt")
    parser.add_argument("--out_dir", type=str, default="results/mcmamba3d_base")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_ds = BraTS23MissingModalityDataset(args.proc_dir, split="val", fixed_mask=[1, 1, 1, 1])
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    model = MCMamba3D(in_channels=4, base_ch=24, d_state=8).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    no_mod_cond = evaluation_mode(ckpt)
    model.load_state_dict(ckpt["model"])
    t0 = time.time()
    run_eval(model, val_loader, device, args.out_dir, ckpt.get("epoch", 33),
             no_mod_cond=no_mod_cond)
    print(f"Completed HD95 + qualitative extraction in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

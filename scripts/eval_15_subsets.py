import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import csv
import time
import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import BraTS23MissingModalityDataset, mask_to_name
from checkpoint_protocol import evaluation_mode
from models.mc_mamba3d import MCMamba3D
from losses.topology_loss import label_to_regions
from train import compute_brats_dice


ALL_15_MASKS = [
    [0, 0, 0, 1],  # FLAIR
    [0, 0, 1, 0],  # T2
    [1, 0, 0, 0],  # T1
    [0, 1, 0, 0],  # T1ce
    [0, 0, 1, 1],  # T2 + FLAIR
    [1, 0, 0, 1],  # T1 + FLAIR
    [0, 1, 0, 1],  # T1ce + FLAIR
    [1, 0, 1, 0],  # T1 + T2
    [0, 1, 1, 0],  # T1ce + T2
    [1, 1, 0, 0],  # T1 + T1ce
    [1, 0, 1, 1],  # T1 + T2 + FLAIR
    [0, 1, 1, 1],  # T1ce + T2 + FLAIR
    [1, 1, 0, 1],  # T1 + T1ce + FLAIR
    [1, 1, 1, 0],  # T1 + T1ce + T2
    [1, 1, 1, 1],  # Full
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


def build_rows(wt_lists, tc_lists, et_lists):
    rows = []
    for idx, mask in enumerate(ALL_15_MASKS):
        n = max(1, len(wt_lists[idx]))
        wt_avg = sum(wt_lists[idx]) / n
        tc_avg = sum(tc_lists[idx]) / n
        et_avg = sum(et_lists[idx]) / n
        rows.append(
            {
                "mask": mask,
                "name": mask_to_name(mask),
                "WT": wt_avg,
                "TC": tc_avg,
                "ET": et_avg,
                "Mean": (wt_avg + tc_avg + et_avg) / 3.0,
            }
        )
    return rows


def save_outputs(rows, out_dir, ckpt_epoch, print_table=True):
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "results_15_subsets.csv")
    tex_path = os.path.join(out_dir, "results_15_subsets.tex")

    avg_wt = sum(r["WT"] for r in rows) / len(rows)
    avg_tc = sum(r["TC"] for r in rows) / len(rows)
    avg_et = sum(r["ET"] for r in rows) / len(rows)
    avg_mean = sum(r["Mean"] for r in rows) / len(rows)

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["T1", "T1ce", "T2", "FLAIR", "Subset", "WT_Dice", "TC_Dice", "ET_Dice", "Mean_Dice"])
        for r in rows:
            m = r["mask"]
            writer.writerow([m[0], m[1], m[2], m[3], r["name"], f"{r['WT']:.2f}", f"{r['TC']:.2f}", f"{r['ET']:.2f}", f"{r['Mean']:.2f}"])
        writer.writerow(["-", "-", "-", "-", "Average (15 Subsets)", f"{avg_wt:.2f}", f"{avg_tc:.2f}", f"{avg_et:.2f}", f"{avg_mean:.2f}"])

    with open(tex_path, "w") as f:
        f.write("% Requires \\usepackage{booktabs, amssymb}\n")
        f.write("\\begin{table}[htbp]\n\\centering\n")
        f.write(f"\\caption{{BraTS 2023 Validation Dice Scores (\\%) Across All 15 Modality Combinations (Epoch {ckpt_epoch}).}}\n")
        f.write("\\label{tab:brats23_15_subsets}\n")
        f.write("\\begin{tabular}{cccc|cccc}\n\\toprule\n")
        f.write("T1 & T1ce & T2 & FLAIR & WT & TC & ET & Mean \\\\\n\\midrule\n")
        for idx, r in enumerate(rows):
            marks = ["\\checkmark" if bit == 1 else "--" for bit in r["mask"]]
            f.write(f"{marks[0]} & {marks[1]} & {marks[2]} & {marks[3]} & {r['WT']:.2f} & {r['TC']:.2f} & {r['ET']:.2f} & {r['Mean']:.2f} \\\\\n")
            if idx in (3, 9, 13):
                f.write("\\midrule\n")
        f.write("\\midrule\n")
        f.write(f"\\multicolumn{{4}}{{c|}}{{\\textbf{{Average (15 Subsets)}}}} & \\textbf{{{avg_wt:.2f}}} & \\textbf{{{avg_tc:.2f}}} & \\textbf{{{avg_et:.2f}}} & \\textbf{{{avg_mean:.2f}}} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    if print_table:
        print("\n" + "=" * 68)
        print(f"{'Modality Subset':<22} | {'WT':>7} | {'TC':>7} | {'ET':>7} | {'Mean':>7}")
        print("-" * 68)
        for idx, r in enumerate(rows):
            print(f"{r['name']:<22} | {r['WT']:>6.2f}% | {r['TC']:>6.2f}% | {r['ET']:>6.2f}% | {r['Mean']:>6.2f}%")
            if idx in (3, 9, 13):
                print("-" * 68)
        print("=" * 68)
        print(f"{'Average (All 15)':<22} | {avg_wt:>6.2f}% | {avg_tc:>6.2f}% | {avg_et:>6.2f}% | {avg_mean:>6.2f}%")
        print("=" * 68)
        print(f"Saved CSV -> {csv_path}\nSaved TeX -> {tex_path}")


@torch.no_grad()
def evaluate_all_15_fast(model, val_loader, device, out_dir, ckpt_epoch, overlap=0.0, mask_chunk=5, *, no_mod_cond=False):
    model.eval()
    all_v = torch.tensor(ALL_15_MASKS, dtype=torch.float32, device=device)
    wt_lists = [[] for _ in range(15)]
    tc_lists = [[] for _ in range(15)]
    et_lists = [[] for _ in range(15)]
    pd, ph, pw = 96, 96, 96

    for vol_idx, batch in enumerate(tqdm(val_loader, desc="BBox 15-Subset Eval"), start=1):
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

        sd = max(1, int(pd * (1.0 - overlap)))
        sh = max(1, int(ph * (1.0 - overlap)))
        sw = max(1, int(pw * (1.0 - overlap)))

        z_starts = list(range(0, max(1, Dc - pd + 1), sd))
        if z_starts[-1] + pd < Dc:
            z_starts.append(Dc - pd)
        y_starts = list(range(0, max(1, Hc - ph + 1), sh))
        if y_starts[-1] + ph < Hc:
            y_starts.append(Hc - ph)
        x_starts = list(range(0, max(1, Wc - pw + 1), sw))
        if x_starts[-1] + pw < Wc:
            x_starts.append(Wc - pw)

        for m_start in range(0, 15, mask_chunk):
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
                wt_lists[idx].append(d_wt * 100.0)
                tc_lists[idx].append(d_tc * 100.0)
                et_lists[idx].append(d_et * 100.0)

        if vol_idx % 25 == 0:
            save_outputs(build_rows(wt_lists, tc_lists, et_lists), out_dir, ckpt_epoch, print_table=False)

    return build_rows(wt_lists, tc_lists, et_lists)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--proc_dir", type=str, default=r"C:\USER2\datasets\BraTS2023_proc")
    parser.add_argument("--ckpt", type=str, default=r"D:\USER2\backups\mcmamba3d_base\final_ep33\best_model.pt")
    parser.add_argument("--out_dir", type=str, default="results/mcmamba3d_base")
    parser.add_argument("--overlap", type=float, default=0.0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_ds = BraTS23MissingModalityDataset(args.proc_dir, split="val", fixed_mask=[1, 1, 1, 1])
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    model = MCMamba3D(in_channels=4, base_ch=24, d_state=8).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    no_mod_cond = evaluation_mode(ckpt)
    model.load_state_dict(ckpt["model"])
    ckpt_epoch = ckpt.get("epoch", -1)
    print(f"Loaded {args.ckpt} (Epoch {ckpt_epoch}, Combo Score: {ckpt.get('best_score', 0.0)*100:.2f}%)")

    t0 = time.time()
    rows = evaluate_all_15_fast(model, val_loader, device, args.out_dir, ckpt_epoch, overlap=args.overlap,
                                no_mod_cond=no_mod_cond)
    save_outputs(rows, args.out_dir, ckpt_epoch, print_table=True)
    print(f"Completed 15-subset evaluation in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

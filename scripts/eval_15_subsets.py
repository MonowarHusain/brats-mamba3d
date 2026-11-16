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
from models.mc_mamba3d import MCMamba3D
from losses.topology_loss import label_to_regions
from train import sliding_window_predict, compute_brats_dice


# All 15 non-empty modality combinations ordered by modality count: [T1, T1ce, T2, FLAIR]
ALL_15_MASKS = [
    # 1 Modality (4)
    [0, 0, 0, 1],  # FLAIR
    [0, 0, 1, 0],  # T2
    [1, 0, 0, 0],  # T1
    [0, 1, 0, 0],  # T1ce
    # 2 Modalities (6)
    [0, 0, 1, 1],  # T2 + FLAIR
    [1, 0, 0, 1],  # T1 + FLAIR
    [0, 1, 0, 1],  # T1ce + FLAIR
    [1, 0, 1, 0],  # T1 + T2
    [0, 1, 1, 0],  # T1ce + T2
    [1, 1, 0, 0],  # T1 + T1ce
    # 3 Modalities (4)
    [1, 0, 1, 1],  # T1 + T2 + FLAIR
    [0, 1, 1, 1],  # T1ce + T2 + FLAIR
    [1, 1, 0, 1],  # T1 + T1ce + FLAIR
    [1, 1, 1, 0],  # T1 + T1ce + T2
    # 4 Modalities (1)
    [1, 1, 1, 1],  # Full
]


@torch.no_grad()
def evaluate_all_15(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    overlap: float = 0.25,
) -> list[dict]:
    model.eval()
    rows = []

    for mask in tqdm(ALL_15_MASKS, desc="Evaluating 15 Modality Subsets"):
        name = mask_to_name(mask)
        v = torch.tensor([mask], dtype=torch.float32, device=device)
        wt_list, tc_list, et_list = [], [], []

        for batch in val_loader:
            img = batch["image"].to(device, non_blocking=True) * v[:, :, None, None, None]
            lbl = batch["label"].to(device, non_blocking=True)
            targets = label_to_regions(lbl)

            probs, max_et_prob = sliding_window_predict(
                model, img, v, patch_size=(96, 96, 96), overlap=overlap
            )
            pred_bin = (probs > 0.5).float()

            if max_et_prob < 0.35 and pred_bin[0, 2].sum() < 50:
                pred_bin[0, 2] = 0.0

            # Enforce nested anatomical hierarchy: ET <= TC <= WT
            pred_bin[0, 1] = torch.maximum(pred_bin[0, 1], pred_bin[0, 2])
            pred_bin[0, 0] = torch.maximum(pred_bin[0, 0], pred_bin[0, 1])

            d_wt, d_tc, d_et = compute_brats_dice(pred_bin, targets)
            wt_list.append(d_wt * 100.0)
            tc_list.append(d_tc * 100.0)
            et_list.append(d_et * 100.0)

        wt_avg = sum(wt_list) / len(wt_list)
        tc_avg = sum(tc_list) / len(tc_list)
        et_avg = sum(et_list) / len(et_list)
        mean_avg = (wt_avg + tc_avg + et_avg) / 3.0

        rows.append(
            {
                "mask": mask,
                "num_mods": sum(mask),
                "name": name,
                "WT": wt_avg,
                "TC": tc_avg,
                "ET": et_avg,
                "Mean": mean_avg,
            }
        )
    return rows


def save_outputs(rows: list[dict], out_dir: str, ckpt_epoch: int) -> None:
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "results_15_subsets.csv")
    tex_path = os.path.join(out_dir, "results_15_subsets.tex")

    avg_wt = sum(r["WT"] for r in rows) / len(rows)
    avg_tc = sum(r["TC"] for r in rows) / len(rows)
    avg_et = sum(r["ET"] for r in rows) / len(rows)
    avg_mean = sum(r["Mean"] for r in rows) / len(rows)

    # 1. Save CSV
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["T1", "T1ce", "T2", "FLAIR", "Subset", "WT_Dice", "TC_Dice", "ET_Dice", "Mean_Dice"]
        )
        for r in rows:
            m = r["mask"]
            writer.writerow(
                [
                    m[0],
                    m[1],
                    m[2],
                    m[3],
                    r["name"],
                    f"{r['WT']:.2f}",
                    f"{r['TC']:.2f}",
                    f"{r['ET']:.2f}",
                    f"{r['Mean']:.2f}",
                ]
            )
        writer.writerow(
            [
                "-",
                "-",
                "-",
                "-",
                "Average (15 Subsets)",
                f"{avg_wt:.2f}",
                f"{avg_tc:.2f}",
                f"{avg_et:.2f}",
                f"{avg_mean:.2f}",
            ]
        )

    # 2. Save Thesis-Ready LaTeX Table
    with open(tex_path, "w") as f:
        f.write("% Requires \\usepackage{booktabs, amssymb}\n")
        f.write("\\begin{table}[htbp]\n\\centering\n")
        f.write(
            f"\\caption{{BraTS 2023 Validation Dice Scores (\\%) Across All 15 Modality Combinations (Epoch {ckpt_epoch}).}}\n"
        )
        f.write("\\label{tab:brats23_15_subsets}\n")
        f.write("\\begin{tabular}{cccc|cccc}\n\\toprule\n")
        f.write("T1 & T1ce & T2 & FLAIR & WT & TC & ET & Mean \\\\\n\\midrule\n")
        for idx, r in enumerate(rows):
            marks = ["\\checkmark" if bit == 1 else "--" for bit in r["mask"]]
            f.write(
                f"{marks[0]} & {marks[1]} & {marks[2]} & {marks[3]} & "
                f"{r['WT']:.2f} & {r['TC']:.2f} & {r['ET']:.2f} & {r['Mean']:.2f} \\\\\n"
            )
            if idx in (3, 9, 13):
                f.write("\\midrule\n")
        f.write("\\midrule\n")
        f.write(
            f"\\multicolumn{{4}}{{c|}}{{\\textbf{{Average (15 Subsets)}}}} & "
            f"\\textbf{{{avg_wt:.2f}}} & \\textbf{{{avg_tc:.2f}}} & "
            f"\\textbf{{{avg_et:.2f}}} & \\textbf{{{avg_mean:.2f}}} \\\\\n"
        )
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    # 3. Print Summary Table
    print("\n" + "=" * 68)
    print(f"{'Modality Subset':<22} | {'WT':>7} | {'TC':>7} | {'ET':>7} | {'Mean':>7}")
    print("-" * 68)
    for idx, r in enumerate(rows):
        print(
            f"{r['name']:<22} | {r['WT']:>6.2f}% | {r['TC']:>6.2f}% | "
            f"{r['ET']:>6.2f}% | {r['Mean']:>6.2f}%"
        )
        if idx in (3, 9, 13):
            print("-" * 68)
    print("=" * 68)
    print(
        f"{'Average (All 15)':<22} | {avg_wt:>6.2f}% | {avg_tc:>6.2f}% | "
        f"{avg_et:>6.2f}% | {avg_mean:>6.2f}%"
    )
    print("=" * 68)
    print(f"Saved CSV  -> {csv_path}")
    print(f"Saved TeX  -> {tex_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--proc_dir", type=str, default=r"C:\USER2\datasets\BraTS2023_proc")
    parser.add_argument("--ckpt", type=str, default="checkpoints/mcmamba3d_base/best_model.pt")
    parser.add_argument("--out_dir", type=str, default="results/mcmamba3d_base")
    parser.add_argument("--overlap", type=float, default=0.25)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_ds = BraTS23MissingModalityDataset(args.proc_dir, split="val", fixed_mask=[1, 1, 1, 1])
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    model = MCMamba3D(in_channels=4, base_ch=24, d_state=8).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    ckpt_epoch = ckpt.get("epoch", -1)
    print(
        f"Loaded {args.ckpt} (Epoch {ckpt_epoch}, Combo Score: {ckpt.get('best_score', 0.0)*100:.2f}%)"
    )

    t0 = time.time()
    rows = evaluate_all_15(model, val_loader, device, overlap=args.overlap)
    save_outputs(rows, args.out_dir, ckpt_epoch)
    print(f"Completed 15-subset evaluation in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
import os
import csv
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches

os.makedirs("results/mcmamba3d_base/figures", exist_ok=True)
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def plot_modality_tiers():
    tiers = [
        "1 Modality\n(Avg of 4)",
        "FLAIR\nOnly",
        "T1ce\nOnly",
        "2 Modalities\n(Avg of 6)",
        "T1ce+FLAIR\n(Minimal)",
        "3 Modalities\n(Avg of 4)",
        "T1+T2+FLAIR\n(Contrast-Free)",
        "Full\n(4 Modalities)",
    ]
    wt = [72.22, 86.75, 62.39, 80.21, 88.63, 88.14, 90.02, 90.34]
    tc = [60.09, 60.42, 76.41, 74.26, 85.41, 81.09, 68.21, 85.88]
    et = [47.46, 44.69, 72.83, 63.80, 80.60, 74.07, 51.85, 81.60]
    mean = [59.92, 63.96, 70.54, 72.76, 84.88, 81.10, 70.03, 85.94]

    x = np.arange(len(tiers))
    width = 0.20

    fig, ax = plt.subplots(figsize=(11, 4.5), dpi=300)
    ax.bar(x - 1.5 * width, wt, width, label="Whole Tumor (WT)", color="#2b5c8f")
    ax.bar(x - 0.5 * width, tc, width, label="Tumor Core (TC)", color="#d95f02")
    ax.bar(x + 0.5 * width, et, width, label="Enhancing Tumor (ET)", color="#1b9e77")
    ax.bar(x + 1.5 * width, mean, width, label="Mean Dice", color="#7570b3")

    for idx, m_val in enumerate(mean):
        ax.text(
            x[idx] + 1.5 * width,
            m_val + 1.0,
            f"{m_val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
        )

    ax.set_ylabel("Validation Dice Score (%)")
    ax.set_title("MCMamba3D Performance Across Missing-Modality Regimes (BraTS 2023, Epoch 33)")
    ax.set_xticks(x)
    ax.set_xticklabels(tiers, fontsize=8.5)
    ax.set_ylim(0, 102)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, ncol=4, loc="upper left")

    plt.tight_layout()
    plt.savefig("results/mcmamba3d_base/figures/fig_modality_tiers.pdf")
    plt.savefig("results/mcmamba3d_base/figures/fig_modality_tiers.png")
    plt.close()
    print("Saved fig_modality_tiers.pdf and .png")


def plot_convergence():
    val_epochs = [5, 10, 15, 20, 25, 30, 33]
    full_mean = [71.48, 79.51, 78.04, 81.90, 83.34, 85.32, 85.52]
    no_t1ce_mean = [51.76, 58.67, 61.21, 65.88, 66.66, 69.68, 70.01]
    combo = [61.62, 69.09, 69.62, 73.89, 75.00, 77.50, 77.77]

    loss_epochs = list(range(16, 34))
    train_loss = [
        0.4369, 0.4345, 0.4363, 0.4874, 0.4217, 0.4340,
        0.4084, 0.4048, 0.3979, 0.3924, 0.3886, 0.3916,
        0.3784, 0.3842, 0.3759, 0.3752, 0.3704, 0.3735,
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)

    ax1.plot(loss_epochs, train_loss, marker="o", markersize=4, color="#2b5c8f", linewidth=1.8)
    ax1.set_title("Stabilized bfloat16 Training Loss (Epochs 16–33)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Anatomy-Coupled Topology Loss")
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2.plot(val_epochs, full_mean, marker="s", linewidth=2, label="Full Modalities (T1+T1ce+T2+FLAIR)", color="#1b9e77")
    ax2.plot(val_epochs, combo, marker="^", linewidth=2, label="Combo Validation Score", color="#7570b3")
    ax2.plot(val_epochs, no_t1ce_mean, marker="o", linewidth=2, label="Missing T1ce (T1+T2+FLAIR)", color="#d95f02")
    ax2.axvline(15.5, color="gray", linestyle=":", linewidth=1.2, label="fp16 -> bfloat16 Resume")
    ax2.set_title("Validation Mean Dice Progression")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Mean Dice (%)")
    ax2.set_ylim(45, 92)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=8, loc="lower right")

    plt.tight_layout()
    plt.savefig("results/mcmamba3d_base/figures/fig_training_curves.pdf")
    plt.savefig("results/mcmamba3d_base/figures/fig_training_curves.png")
    plt.close()
    print("Saved fig_training_curves.pdf and .png")


def plot_qualitative_if_available():
    npz_path = "results/mcmamba3d_base/qualitative_slices.npz"
    if not os.path.exists(npz_path):
        print("qualitative_slices.npz not found; skipping qualitative plot.")
        return

    data = np.load(npz_path)
    cases = [5, 25, 55]
    col_titles = [
        "FLAIR",
        "T1ce",
        "Ground Truth",
        "Full (4 Mod)",
        "T1+T1ce+FLAIR",
        "T1ce+FLAIR",
        "T1+T2+FLAIR",
        "FLAIR Only",
    ]
    pred_order = [0, 1, 2, 3, 4]
    # 0=Background (transparent), 1=TC (Red), 2=ED (Green), 3=ET (Yellow)
    cmap_seg = ListedColormap(["#00000000", "#e41a1c", "#4daf4a", "#ffdf00"])

    fig, axes = plt.subplots(len(cases), len(col_titles), figsize=(14, 5.8), dpi=300)
    for r, cid in enumerate(cases):
        mri = data[f"case_{cid}_mri"]
        flair = np.rot90(mri[3])
        t1ce = np.rot90(mri[1])
        gt = np.rot90(data[f"case_{cid}_gt"])

        axes[r, 0].imshow(flair, cmap="gray")
        axes[r, 1].imshow(t1ce, cmap="gray")

        axes[r, 2].imshow(flair, cmap="gray")
        axes[r, 2].imshow(np.ma.masked_equal(gt, 0), cmap=cmap_seg, vmin=0, vmax=3, alpha=0.75, interpolation="nearest")

        for c_i, p_idx in enumerate(pred_order):
            pred = np.rot90(data[f"case_{cid}_pred_{p_idx}"])
            axes[r, 3 + c_i].imshow(flair, cmap="gray")
            axes[r, 3 + c_i].imshow(np.ma.masked_equal(pred, 0), cmap=cmap_seg, vmin=0, vmax=3, alpha=0.75, interpolation="nearest")

        for c in range(len(col_titles)):
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=9, fontweight="bold")

        # Label case on the left
        axes[r, 0].text(
            -0.12, 0.5, f"Case {cid}",
            transform=axes[r, 0].transAxes,
            rotation=90,
            va="center", ha="right",
            fontsize=9.5, fontweight="bold",
        )

    # Add shared color legend for tumor subregions
    legend_patches = [
        mpatches.Patch(color="#e41a1c", label="TC: Necrotic/Non-Enhancing Core (1)"),
        mpatches.Patch(color="#4daf4a", label="ED: Peritumoral Edema (2)"),
        mpatches.Patch(color="#ffdf00", label="ET: Enhancing Tumor (3)"),
    ]
    fig.legend(
        handles=legend_patches,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.01),
    )

    plt.tight_layout(rect=[0.02, 0.05, 1.0, 0.98], pad=0.3)
    plt.savefig("results/mcmamba3d_base/figures/fig_qualitative_overlays.pdf")
    plt.savefig("results/mcmamba3d_base/figures/fig_qualitative_overlays.png")
    plt.close()
    print("Saved fig_qualitative_overlays.pdf and .png")


def plot_latent_alignment_if_available():
    csv_path = "results/mcmamba3d_base/latent_alignment.csv"
    if not os.path.exists(csv_path):
        print("latent_alignment.csv not found; skipping latent alignment plot.")
        return

    subsets = []
    num_mods = []
    matrix = []

    stage_labels = [
        "Stem / Enc 0",
        "Enc 1",
        "Enc 2",
        "Enc 3",
        "Bottleneck",
        "Dec 3 (S6)",
        "Dec 2 (S6)",
        "Dec 1 (S6)",
        "Mean Sim",
    ]

    with open(csv_path, "r") as f:
        reader = csv.reader(f)
        _ = next(reader)  # Header
        for row in reader:
            if not row:
                continue
            subsets.append(row[0])
            num_mods.append(int(row[1]))
            # Columns 2 through 10 are the 8 stage features + mean similarity
            vals = [float(x) for x in row[2:]]
            matrix.append(vals)

    matrix = np.array(matrix)  # shape (15, 9)

    # Format y-axis labels with modality group counts
    y_labels = [f"[{num_mods[i]} Mod] {subsets[i]}" for i in range(len(subsets))]

    fig, ax = plt.subplots(figsize=(10.5, 6.5), dpi=300)
    im = ax.imshow(matrix, cmap="YlGnBu", aspect="auto", vmin=0.25, vmax=1.00)

    # Show all ticks and label them
    ax.set_xticks(np.arange(len(stage_labels)))
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_xticklabels(stage_labels, fontsize=9, fontweight="bold")
    ax.set_yticklabels(y_labels, fontsize=8.5)

    # Rotate the tick labels and set their alignment.
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    # Add vertical divider before the Mean column
    ax.axvline(7.5, color="black", linestyle="--", linewidth=1.2, alpha=0.7)

    # Horizontal separators between modality tiers
    # 1 Modality: 0..3 (cut after 3)
    # 2 Modalities: 4..9 (cut after 9)
    # 3 Modalities: 10..13 (cut after 13)
    # 4 Modalities: 14
    for tier_cut in [3.5, 9.5, 13.5]:
        ax.axhline(tier_cut, color="gray", linestyle="-", linewidth=0.8, alpha=0.5)

    # Annotate numbers in cells
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            # Use white text for dark cells (high similarity) and black for lighter cells
            text_color = "white" if val > 0.72 else "black"
            font_weight = "bold" if j == 8 or i == 14 else "normal"
            ax.text(
                j, i, f"{val:.2f}",
                ha="center", va="center",
                color=text_color,
                fontsize=7.5,
                fontweight=font_weight,
            )

    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.ax.set_ylabel("Cosine Similarity to Full 4-Modality Reference", rotation=-90, va="bottom", fontsize=9)

    ax.set_title("Stage-Wise Latent Feature Alignment Across Missing-Modality Subsets (BraTS 2023, Epoch 33)", fontsize=10.5, pad=12)
    plt.tight_layout()

    plt.savefig("results/mcmamba3d_base/figures/fig_latent_alignment.pdf")
    plt.savefig("results/mcmamba3d_base/figures/fig_latent_alignment.png")
    plt.close()
    print("Saved fig_latent_alignment.pdf and .png")


if __name__ == "__main__":
    plot_modality_tiers()
    plot_convergence()
    plot_qualitative_if_available()
    plot_latent_alignment_if_available()

import os
import csv
import math
import time
import argparse
import torch
from torch.utils.data import DataLoader

from checkpoint_protocol import conditioning_metadata, validate_resume
from models.mc_mamba3d import MCMamba3D
from losses.topology_loss import AnatomyCoupledTopologyLoss, label_to_regions


@torch.no_grad()
def sliding_window_predict(
    model: torch.nn.Module,
    image: torch.Tensor,
    v: torch.Tensor,
    patch_size: tuple[int, int, int] = (96, 96, 96),
    overlap: float = 0.25,
    no_mod_cond: bool = False,
) -> tuple[torch.Tensor, float]:
    """8GB-VRAM-safe 3D sliding-window inference over full-brain volumes."""
    _, _, D, H, W = image.shape
    pd, ph, pw = patch_size
    sd = max(1, int(pd * (1.0 - overlap)))
    sh = max(1, int(ph * (1.0 - overlap)))
    sw = max(1, int(pw * (1.0 - overlap)))

    prob_sum = torch.zeros((1, 3, D, H, W), device=image.device, dtype=torch.float32)
    count_map = torch.zeros((1, 1, D, H, W), device=image.device, dtype=torch.float32)
    et_probs = []

    z_starts = list(range(0, max(1, D - pd + 1), sd))
    if z_starts[-1] + pd < D:
        z_starts.append(D - pd)
    y_starts = list(range(0, max(1, H - ph + 1), sh))
    if y_starts[-1] + ph < H:
        y_starts.append(H - ph)
    x_starts = list(range(0, max(1, W - pw + 1), sw))
    if x_starts[-1] + pw < W:
        x_starts.append(W - pw)

    for z0 in z_starts:
        for y0 in y_starts:
            for x0 in x_starts:
                patch = image[:, :, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, et_logit = model(patch, v, no_mod_cond=no_mod_cond)
                    probs = torch.sigmoid(logits)
                    et_p = torch.sigmoid(et_logit).item()
                prob_sum[:, :, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += probs.float()
                count_map[:, :, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += 1.0
                et_probs.append(et_p)

    return prob_sum / count_map.clamp(min=1.0), max(et_probs)


def compute_brats_dice(pred_bin: torch.Tensor, target_bin: torch.Tensor) -> list[float]:
    """Computes [WT, TC, ET] Dice scores handling empty ground-truth ET."""
    dices = []
    for c in range(3):
        p = pred_bin[0, c]
        t = target_bin[0, c]
        p_sum = p.sum().item()
        t_sum = t.sum().item()
        if t_sum == 0 and p_sum == 0:
            dices.append(1.0)
        elif t_sum == 0 and p_sum > 0:
            dices.append(0.0)
        else:
            inter = (p * t).sum().item()
            dices.append((2.0 * inter) / (p_sum + t_sum + 1e-8))
    return dices


@torch.no_grad()
def evaluate_subsets(model, val_loader, device, eval_masks, no_mod_cond: bool = False):
    from data.dataset import mask_to_name

    model.eval()
    results = {}
    for mask in eval_masks:
        name = mask_to_name(mask)
        v = torch.tensor([mask], dtype=torch.float32, device=device)
        wt_list, tc_list, et_list = [], [], []

        for batch in val_loader:
            img = batch["image"].to(device, non_blocking=True)
            lbl = batch["label"].to(device, non_blocking=True)
            targets = label_to_regions(lbl)

            probs, max_et_prob = sliding_window_predict(model, img, v, no_mod_cond=no_mod_cond)
            pred_bin = (probs > 0.5).float()

            if max_et_prob < 0.35 and pred_bin[0, 2].sum() < 50:
                pred_bin[0, 2] = 0.0

            # Enforce nested hierarchy at inference: ET <= TC <= WT
            pred_bin[0, 1] = torch.maximum(pred_bin[0, 1], pred_bin[0, 2])
            pred_bin[0, 0] = torch.maximum(pred_bin[0, 0], pred_bin[0, 1])

            d_wt, d_tc, d_et = compute_brats_dice(pred_bin, targets)
            wt_list.append(d_wt)
            tc_list.append(d_tc)
            et_list.append(d_et)

        results[name] = (
            sum(wt_list) / len(wt_list),
            sum(tc_list) / len(tc_list),
            sum(et_list) / len(et_list),
        )
    return results


def main():
    from tqdm import tqdm
    from data.dataset import BraTS23MissingModalityDataset

    parser = argparse.ArgumentParser(description="Train MCMamba3D on BraTS 2023 with missing modalities")
    parser.add_argument("--exp_name", type=str, default="mcmamba3d_base", help="Experiment name defining checkpoint and results directories")
    parser.add_argument("--proc_dir", type=str, default=r"C:\USER2\datasets\BraTS2023_proc")
    parser.add_argument("--save_dir", type=str, default=None, help="Directory to save checkpoints (defaults to checkpoints/<exp_name>)")
    parser.add_argument("--results_dir", type=str, default=None, help="Directory to save results (defaults to results/<exp_name>)")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--accum_steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--val_every", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume_best", action="store_true")
    parser.add_argument("--no_topo", action="store_true", help="Ablation: Disable anatomy-coupled topology loss (sets w_inc=0, w_grad=0, w_et_aux=0)")
    parser.add_argument("--no_mod_cond", action="store_true", help="Ablation: Disable SSM context modulation while retaining physical availability")
    args = parser.parse_args()

    if args.save_dir is None:
        args.save_dir = os.path.join("checkpoints", args.exp_name)
    if args.results_dir is None:
        args.results_dir = os.path.join("results", args.exp_name)

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"=== Experiment: {args.exp_name} ===")
    print(f"Checkpoints: {args.save_dir} | Results: {args.results_dir}")

    train_ds = BraTS23MissingModalityDataset(args.proc_dir, split="train", patch_size=(96, 96, 96))
    val_ds = BraTS23MissingModalityDataset(args.proc_dir, split="val", fixed_mask=[1, 1, 1, 1])

    train_loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    model = MCMamba3D(in_channels=4, base_ch=24, d_state=8).to(device)

    # Topology Loss vs. Baseline Pure Dice+BCE ablation
    if args.no_topo:
        criterion = AnatomyCoupledTopologyLoss(w_inc=0.0, w_grad=0.0, w_et_aux=0.0)
        print("Ablation [--no_topo]: Topology loss weights set to 0.0 (Baseline Dice + BCE)")
    else:
        criterion = AnatomyCoupledTopologyLoss(w_inc=0.25, w_grad=0.15, w_et_aux=0.10)

    if args.no_mod_cond:
        print("Ablation [--no_mod_cond]: SSM context modulation disabled, physical availability retained")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    start_epoch = 1
    best_score = 0.0
    metadata = conditioning_metadata(args.no_mod_cond)
    last_ckpt = os.path.join(args.save_dir, "last_model.pt")
    best_ckpt = os.path.join(args.save_dir, "best_model.pt")

    if args.resume_best and os.path.exists(best_ckpt):
        ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
        validate_resume(ckpt, args.no_mod_cond)
        model.load_state_dict(ckpt["model"])
        start_epoch = ckpt["epoch"] + 1
        best_score = ckpt.get("best_score", 0.0)
        print(f"Resumed weights from best_model.pt at epoch {ckpt['epoch']} (Best Combo Score: {best_score*100:.2f}%)")
    elif args.resume and os.path.exists(last_ckpt):
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        validate_resume(ckpt, args.no_mod_cond)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_score = ckpt.get("best_score", 0.0)
        print(f"Resumed from last_model.pt at epoch {ckpt['epoch']} (Best Combo Score: {best_score*100:.2f}%)")

    total_rem = max(1, args.epochs - start_epoch + 1)

    def lr_lambda(step_idx: int):
        warmup = 2 if start_epoch > 1 else 5
        if step_idx < warmup:
            return float(step_idx + 1) / warmup
        progress = (step_idx - warmup) / max(1, total_rem - warmup)
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    eval_masks = [
        [1, 1, 1, 1],  # Full 4 modalities
        [1, 0, 1, 1],  # Missing T1ce
    ]

    log_path = os.path.join(args.save_dir, "train_log.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "full_mean_dice", "no_t1ce_mean_dice"])

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running_loss = 0.0
        valid_steps = 0
        micro_accum = 0
        optimizer.zero_grad(set_to_none=True)
        t0 = time.time()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for step, batch in enumerate(pbar, start=1):
            img = batch["image"].to(device, non_blocking=True)
            lbl = batch["label"].to(device, non_blocking=True)
            v = batch["v"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                seg_logits, et_logit = model(img, v, no_mod_cond=args.no_mod_cond)
                loss, _ = criterion(seg_logits.float(), et_logit.float(), lbl, img, v)

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                micro_accum = 0
                continue

            loss_scaled = loss / args.accum_steps
            loss_scaled.backward()
            running_loss += loss.item()
            valid_steps += 1
            micro_accum += 1

            if micro_accum == args.accum_steps or step == len(train_loader):
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if torch.isfinite(grad_norm):
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                micro_accum = 0

            if step % 25 == 0 and valid_steps > 0:
                pbar.set_postfix(loss=f"{running_loss / valid_steps:.4f}")

        scheduler.step()
        avg_loss = running_loss / max(1, valid_steps)
        elapsed = time.time() - t0
        print(f"Epoch {epoch:03d}/{args.epochs:03d} | Train Loss: {avg_loss:.4f} | Time: {elapsed:.1f}s")

        torch.save(
            {"epoch": epoch, **metadata, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "best_score": best_score},
            last_ckpt,
        )

        if epoch % args.val_every == 0 or epoch == args.epochs:
            val_res = evaluate_subsets(model, val_loader, device, eval_masks, no_mod_cond=args.no_mod_cond)
            summary_means = {}
            for m_name, (wt, tc, et) in val_res.items():
                mean_d = (wt + tc + et) / 3.0
                summary_means[m_name] = mean_d
                print(f"   [{m_name:16s}] WT={wt*100:.2f} | TC={tc*100:.2f} | ET={et*100:.2f} | Mean={mean_d*100:.2f}")

            combo_score = 0.5 * summary_means["T1+T1ce+T2+FLAIR"] + 0.5 * summary_means["T1+T2+FLAIR"]
            with open(log_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch,
                    f"{avg_loss:.4f}",
                    f"{summary_means['T1+T1ce+T2+FLAIR']:.4f}",
                    f"{summary_means['T1+T2+FLAIR']:.4f}",
                ])

            if combo_score > best_score:
                best_score = combo_score
                torch.save(
                    {"epoch": epoch, **metadata, "model": model.state_dict(), "best_score": best_score, "val_res": val_res},
                    best_ckpt,
                )
                print(f"   -> Saved new best_model.pt (Combo Score: {best_score*100:.2f}%)")


if __name__ == "__main__":
    main()

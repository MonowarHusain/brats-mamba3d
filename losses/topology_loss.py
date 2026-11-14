import torch
import torch.nn as nn
import torch.nn.functional as F


def label_to_regions(label: torch.Tensor) -> torch.Tensor:
    """
    Converts BraTS label map {0: BG, 1: NCR, 2: SNFH, 3: ET}
    into nested binary regions [WT, TC, ET] of shape (B, 3, D, H, W).
    """
    wt = (label > 0).float()
    tc = ((label == 1) | (label == 3)).float()
    et = (label == 3).float()
    return torch.stack([wt, tc, et], dim=1)


def spatial_grad_mag(vol: torch.Tensor) -> torch.Tensor:
    """Computes L1 3D finite-difference gradient magnitude for (B, 1, D, H, W)."""
    dz = torch.abs(vol[:, :, 1:, :-1, :-1] - vol[:, :, :-1, :-1, :-1])
    dy = torch.abs(vol[:, :, :-1, 1:, :-1] - vol[:, :, :-1, :-1, :-1])
    dx = torch.abs(vol[:, :, :-1, :-1, 1:] - vol[:, :, :-1, :-1, :-1])
    return dz + dy + dx


class AnatomyCoupledTopologyLoss(nn.Module):
    def __init__(self, w_inc: float = 0.25, w_grad: float = 0.15, w_et_aux: float = 0.10):
        super().__init__()
        self.w_inc = w_inc
        self.w_grad = w_grad
        self.w_et_aux = w_et_aux

    def soft_dice_loss(self, probs: torch.Tensor, targets: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        dims = (2, 3, 4)
        inter = (probs * targets).sum(dim=dims)
        denom = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice = (2.0 * inter + eps) / (denom + eps)
        return 1.0 - dice.mean()

    def forward(
        self,
        seg_logits: torch.Tensor,
        et_presence_logit: torch.Tensor,
        label: torch.Tensor,
        image: torch.Tensor,
        v: torch.Tensor,
    ):
        targets = label_to_regions(label)                  # (B, 3, D, H, W)
        probs = torch.sigmoid(seg_logits)

        # 1. Multi-region Dice + BCE
        l_dice = self.soft_dice_loss(probs, targets)
        l_bce = F.binary_cross_entropy_with_logits(seg_logits, targets)
        l_seg = l_dice + l_bce

        # 2. Hierarchical Inclusion Penalty: ET <= TC <= WT
        l_inc = (
            F.relu(probs[:, 2] - probs[:, 1]).mean()
            + F.relu(probs[:, 1] - probs[:, 0]).mean()
        )

        # 3. Internal-TC Structural Gradient Alignment
        # Priority structural reference: T1 (idx 0) -> T2 (idx 2) -> FLAIR (idx 3) -> T1ce (idx 1)
        B = image.shape[0]
        struct_refs = []
        for b in range(B):
            if v[b, 0] > 0.5:
                struct_refs.append(image[b, 0:1])
            elif v[b, 2] > 0.5:
                struct_refs.append(image[b, 2:3])
            elif v[b, 3] > 0.5:
                struct_refs.append(image[b, 3:4])
            else:
                struct_refs.append(image[b, 1:2])
        struct_vol = torch.stack(struct_refs, dim=0)

        grad_img = spatial_grad_mag(struct_vol)
        grad_et = spatial_grad_mag(probs[:, 2:3])
        tc_mask = targets[:, 1:2, :-1, :-1, :-1]

        g_img_norm = grad_img / (grad_img.amax(dim=(2, 3, 4), keepdim=True) + 1e-5)
        g_et_norm = grad_et / (grad_et.amax(dim=(2, 3, 4), keepdim=True) + 1e-5)
        l_grad = (torch.abs(g_et_norm - g_img_norm) * tc_mask).sum() / (tc_mask.sum() + 1.0)

        # 4. Auxiliary ET-Presence BCE
        gt_et_present = (targets[:, 2].sum(dim=(1, 2, 3)) > 0).float().unsqueeze(1)
        l_et_aux = F.binary_cross_entropy_with_logits(et_presence_logit, gt_et_present)

        total = l_seg + self.w_inc * l_inc + self.w_grad * l_grad + self.w_et_aux * l_et_aux
        return total, {
            "seg": l_seg.item(),
            "inc": l_inc.item(),
            "grad": l_grad.item(),
            "et_aux": l_et_aux.item(),
        }
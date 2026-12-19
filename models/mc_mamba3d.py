import torch
import torch.nn as nn
import torch.nn.functional as F
from models.s6_modulated import ModalityConditionedS6Block3D, compute_modality_context


class ResConvBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        g = min(8, out_ch)
        while out_ch % g != 0:
            g -= 1
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.SiLU(),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
        )
        self.skip = (
            nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False)
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.skip(x))


class MCMamba3D(nn.Module):
    """
    Modality-Conditioned 3D Vision Mamba for Missing-Modality Brain Tumor Segmentation.
    Outputs:
      - seg_logits: (B, 3, D, H, W) corresponding to nested regions [WT, TC, ET]
      - et_presence_logit: (B, 1) auxiliary probability that ET != empty
    """

    def __init__(self, in_channels: int = 4, base_ch: int = 24, d_state: int = 8):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8  # [24, 48, 96, 192]

        self.stem = ResConvBlock3D(in_channels, c1, stride=2)
        self.enc1 = ModalityConditionedS6Block3D(c1, d_state=d_state)

        self.down2 = ResConvBlock3D(c1, c2, stride=2)
        self.enc2 = ModalityConditionedS6Block3D(c2, d_state=d_state)

        self.down3 = ResConvBlock3D(c2, c3, stride=2)
        self.enc3 = ModalityConditionedS6Block3D(c3, d_state=d_state)

        self.down4 = ResConvBlock3D(c3, c4, stride=2)
        self.bottleneck = ModalityConditionedS6Block3D(c4, d_state=d_state)

        self.et_head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(c4, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

        self.up3 = nn.ConvTranspose3d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ResConvBlock3D(c3 * 2, c3)
        self.dec3_s6 = ModalityConditionedS6Block3D(c3, d_state=d_state)

        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ResConvBlock3D(c2 * 2, c2)
        self.dec2_s6 = ModalityConditionedS6Block3D(c2, d_state=d_state)

        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ResConvBlock3D(c1 * 2, c1)
        self.dec1_s6 = ModalityConditionedS6Block3D(c1, d_state=d_state)

        self.final_up = nn.ConvTranspose3d(c1, c1, kernel_size=2, stride=2)
        self.out_head = nn.Sequential(
            ResConvBlock3D(c1 + in_channels, c1),
            nn.Conv3d(c1, 3, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, v: torch.Tensor, *, no_mod_cond: bool = False):
        if x.ndim != 5 or x.size(1) != 4 or v.shape != x.shape[:2]:
            raise ValueError("Expected image [B, 4, D, H, W] and availability [B, 4]")
        if not (((v == 0) | (v == 1)).all() & (v == 1).any(dim=1).all()):
            raise ValueError("Availability must be binary with at least one modality per sample")
        v = v.to(device=x.device)
        x = x.masked_fill((v == 0)[:, :, None, None, None], 0.0)

        _, _, D, H, W = x.shape
        pad_d = (16 - D % 16) % 16
        pad_h = (16 - H % 16) % 16
        pad_w = (16 - W % 16) % 16
        if pad_d or pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h, 0, pad_d))

        mod0 = None if no_mod_cond else compute_modality_context(x, v)

        e1 = self.stem(x)
        mod1 = None if mod0 is None else F.avg_pool3d(mod0, kernel_size=2, stride=2)
        e1 = self.enc1(e1, mod1)

        e2 = self.down2(e1)
        mod2 = None if mod1 is None else F.avg_pool3d(mod1, kernel_size=2, stride=2)
        e2 = self.enc2(e2, mod2)

        e3 = self.down3(e2)
        mod3 = None if mod2 is None else F.avg_pool3d(mod2, kernel_size=2, stride=2)
        e3 = self.enc3(e3, mod3)

        b = self.down4(e3)
        mod4 = None if mod3 is None else F.avg_pool3d(mod3, kernel_size=2, stride=2)
        b = self.bottleneck(b, mod4)

        et_presence_logit = self.et_head(b)

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d3 = self.dec3_s6(d3, mod3)

        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d2 = self.dec2_s6(d2, mod2)

        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        d1 = self.dec1_s6(d1, mod1)

        up0 = self.final_up(d1)
        seg_logits = self.out_head(torch.cat([up0, x], dim=1))

        if pad_d or pad_h or pad_w:
            seg_logits = seg_logits[:, :, :D, :H, :W]
        return seg_logits, et_presence_logit
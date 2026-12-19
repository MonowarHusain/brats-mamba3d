from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def compute_modality_context(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    orig_dtype = x.dtype
    x_f = x.float()
    v_f = v.float()
    B, _, D, H, W = x_f.shape
    v_exp = v_f[:, :, None, None, None]
    missing = v_exp == 0
    x_masked = x_f.masked_fill(missing, 0.0)
    avail_count = v_f.sum(dim=1, keepdim=True)[:, :, None, None, None].clamp(min=1.0)

    mean_avail = x_masked.sum(dim=1, keepdim=True) / avail_count
    var_avail = (x_masked - mean_avail).masked_fill(missing, 0.0).square().sum(dim=1, keepdim=True) / avail_count
    var_avail = var_avail.clamp(max=100.0)
    v_spatial = v_exp.expand(B, 4, D, H, W)
    return torch.cat([var_avail, v_spatial], dim=1).to(orig_dtype)


class ModalityConditionedS6Block3D(nn.Module):
    def __init__(self, dim: int, d_state: int = 8, expand: int = 1):
        super().__init__()
        self.dim = dim
        self.d_state = d_state
        self.d_inner = dim * expand

        num_groups = min(8, dim)
        while dim % num_groups != 0:
            num_groups -= 1
        self.norm = nn.GroupNorm(num_groups, dim)

        self.in_proj = nn.Conv3d(dim, self.d_inner * 2, kernel_size=1, bias=False)
        self.dw_conv = nn.Conv3d(
            self.d_inner, self.d_inner, kernel_size=3, padding=1, groups=self.d_inner
        )
        self.act = nn.SiLU()

        hidden_mod = max(16, self.d_inner // 2)
        self.mod_net = nn.Sequential(
            nn.Conv3d(5, hidden_mod, kernel_size=1),
            nn.SiLU(),
            nn.Conv3d(hidden_mod, self.d_inner * 2, kernel_size=1),
        )
        nn.init.zeros_(self.mod_net[-1].weight)
        nn.init.zeros_(self.mod_net[-1].bias)

        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)
        self.B_proj = nn.Linear(self.d_inner, d_state, bias=False)
        self.C_proj = nn.Linear(self.d_inner, d_state, bias=False)
        self.D_skip = nn.Parameter(torch.ones(self.d_inner))

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))

        dt_init = torch.exp(
            torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        )
        inv_softplus = dt_init + torch.log(-torch.expm1(-dt_init))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_softplus)

        self.out_proj = nn.Conv3d(self.d_inner, dim, kernel_size=1, bias=False)

    def _scan_1d_parallel(
        self, seq: torch.Tensor, d_mod: torch.Tensor, b_mod: torch.Tensor
    ) -> torch.Tensor:
        M, L, C = seq.shape
        dt = F.softplus(self.dt_proj(seq) + d_mod).clamp(1e-4, 1.0)
        B_base = self.B_proj(seq)
        C_base = self.C_proj(seq)
        b_gate = 1.0 + torch.tanh(b_mod)

        A = -torch.exp(self.A_log.float())
        dt_f = dt.float().unsqueeze(-1)
        u_f = (seq * b_gate).float().unsqueeze(-1)

        a = torch.exp(dt_f * A.view(1, 1, C, self.d_state))
        b = dt_f * B_base.float().unsqueeze(2) * u_f

        step = 1
        while step < L:
            b_next = a[:, step:] * b[:, :-step] + b[:, step:]
            b = torch.cat([b[:, :step], b_next], dim=1)
            if step * 2 < L:
                a_next = a[:, step:] * a[:, :-step]
                a = torch.cat([a[:, :step], a_next], dim=1)
            step *= 2

        y = (b * C_base.float().unsqueeze(2)).sum(dim=-1).to(seq.dtype)
        return y + seq * self.D_skip.view(1, 1, C)

    def _scan_axis_bidirectional(
        self, u: torch.Tensor, d_mod: torch.Tensor, b_mod: torch.Tensor, axis: int
    ) -> torch.Tensor:
        B, C, D, H, W = u.shape
        other_axes = [ax for ax in (2, 3, 4) if ax != axis]
        perm = (0, other_axes[0], other_axes[1], axis, 1)
        inv_perm = [0] * 5
        for i, p in enumerate(perm):
            inv_perm[p] = i

        u_p = u.permute(*perm).contiguous()
        d_p = d_mod.permute(*perm).contiguous()
        b_p = b_mod.permute(*perm).contiguous()

        s0, s1, s2, L, _ = u_p.shape
        M = s0 * s1 * s2

        u_flat = u_p.view(M, L, C)
        d_flat = d_p.view(M, L, C)
        b_flat = b_p.view(M, L, C)

        u_both = torch.cat([u_flat, torch.flip(u_flat, dims=[1])], dim=0)
        d_both = torch.cat([d_flat, torch.flip(d_flat, dims=[1])], dim=0)
        b_both = torch.cat([b_flat, torch.flip(b_flat, dims=[1])], dim=0)

        high_res = (D * H * W) >= (32 ** 3)
        use_ckpt = torch.is_grad_enabled() and u_both.requires_grad and high_res
        chunk_size = 1024 if high_res else 2048

        if u_both.shape[0] <= chunk_size:
            if use_ckpt:
                y_both = checkpoint(
                    self._scan_1d_parallel, u_both, d_both, b_both, use_reentrant=False
                )
            else:
                y_both = self._scan_1d_parallel(u_both, d_both, b_both)
        else:
            chunks = []
            for i in range(0, u_both.shape[0], chunk_size):
                uc = u_both[i : i + chunk_size]
                dc = d_both[i : i + chunk_size]
                bc = b_both[i : i + chunk_size]
                if use_ckpt:
                    yc = checkpoint(
                        self._scan_1d_parallel, uc, dc, bc, use_reentrant=False
                    )
                else:
                    yc = self._scan_1d_parallel(uc, dc, bc)
                chunks.append(yc)
            y_both = torch.cat(chunks, dim=0)

        y_fwd, y_bwd_rev = y_both.chunk(2, dim=0)
        y_bwd = torch.flip(y_bwd_rev, dims=[1])

        return (y_fwd + y_bwd).view(s0, s1, s2, L, C).permute(*inv_perm).contiguous()

    def forward(self, x: torch.Tensor, mod_ctx: torch.Tensor | None) -> torch.Tensor:
        residual = x
        h = self.norm(x)
        u, z = self.in_proj(h).chunk(2, dim=1)
        u = self.act(self.dw_conv(u))

        if mod_ctx is None:
            # Preserve dt_proj(u) and use a unit write gate (1 + tanh(0)).
            d_mod = b_mod = torch.zeros_like(u)
        else:
            d_mod, b_mod = self.mod_net(mod_ctx).chunk(2, dim=1)

        y_d = self._scan_axis_bidirectional(u, d_mod, b_mod, axis=2)
        y_h = self._scan_axis_bidirectional(u, d_mod, b_mod, axis=3)
        y_w = self._scan_axis_bidirectional(u, d_mod, b_mod, axis=4)

        y_mean = (y_d.float() + y_h.float() + y_w.float()) / 3.0
        y = (y_mean * F.silu(z.float())).to(x.dtype)
        return residual + self.out_proj(y)
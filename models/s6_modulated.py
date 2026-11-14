import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_modality_context(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Builds a 5-channel spatial modality context map:
    [cross-modality variance across surviving MRI sequences, v_t1, v_t1c, v_t2, v_flair].
    """
    B, _, D, H, W = x.shape
    v_exp = v[:, :, None, None, None]  # (B, 4, 1, 1, 1)
    x_masked = x * v_exp
    avail_count = v.sum(dim=1, keepdim=True)[:, :, None, None, None].clamp(min=1.0)

    mean_avail = x_masked.sum(dim=1, keepdim=True) / avail_count
    var_avail = (((x - mean_avail) ** 2) * v_exp).sum(dim=1, keepdim=True) / avail_count
    v_spatial = v_exp.expand(B, 4, D, H, W)
    return torch.cat([var_avail, v_spatial], dim=1)  # (B, 5, D, H, W)


class ModalityConditionedS6Block3D(nn.Module):
    """
    Spatially-Adaptive Modality-Conditioned 3D Selective State Space Block.
    Scans bidirectionally across Depth, Height, and Width axes in pure PyTorch
    while modulating discretization step Delta_t and input matrix B_t token-wise.
    """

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

        # Token-wise spatial modality modulation -> (delta_mod, b_mod)
        hidden_mod = max(16, self.d_inner // 2)
        self.mod_net = nn.Sequential(
            nn.Conv3d(5, hidden_mod, kernel_size=1),
            nn.SiLU(),
            nn.Conv3d(hidden_mod, self.d_inner * 2, kernel_size=1),
        )
        nn.init.zeros_(self.mod_net[-1].weight)
        nn.init.zeros_(self.mod_net[-1].bias)

        # S6 state-space projections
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

    def _scan_1d(self, seq: torch.Tensor, d_mod: torch.Tensor, b_mod: torch.Tensor) -> torch.Tensor:
        M, L, C = seq.shape
        dt = F.softplus(self.dt_proj(seq) + d_mod).clamp(1e-4, 1.0)
        B_base = self.B_proj(seq)
        C_base = self.C_proj(seq)
        b_gate = 1.0 + torch.tanh(b_mod)

        A = -torch.exp(self.A_log.float())
        h = torch.zeros((M, C, self.d_state), device=seq.device, dtype=torch.float32)

        ys = []
        for t in range(L):
            dt_t = dt[:, t, :].float().unsqueeze(-1)
            dA = torch.exp(dt_t * A.unsqueeze(0))
            u_t = (seq[:, t, :] * b_gate[:, t, :]).float().unsqueeze(-1)
            dB_u = dt_t * B_base[:, t, :].float().unsqueeze(1) * u_t
            h = dA * h + dB_u
            y_t = (h * C_base[:, t, :].float().unsqueeze(1)).sum(dim=-1)
            ys.append(y_t)

        y = torch.stack(ys, dim=1).to(seq.dtype)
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

        y_fwd = self._scan_1d(u_flat, d_flat, b_flat)
        y_bwd = torch.flip(
            self._scan_1d(
                torch.flip(u_flat, dims=[1]),
                torch.flip(d_flat, dims=[1]),
                torch.flip(b_flat, dims=[1]),
            ),
            dims=[1],
        )

        return (y_fwd + y_bwd).view(s0, s1, s2, L, C).permute(*inv_perm).contiguous()

    def forward(self, x: torch.Tensor, mod_ctx: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.norm(x)
        u, z = self.in_proj(h).chunk(2, dim=1)
        u = self.act(self.dw_conv(u))

        d_mod, b_mod = self.mod_net(mod_ctx).chunk(2, dim=1)

        y_d = self._scan_axis_bidirectional(u, d_mod, b_mod, axis=2)
        y_h = self._scan_axis_bidirectional(u, d_mod, b_mod, axis=3)
        y_w = self._scan_axis_bidirectional(u, d_mod, b_mod, axis=4)

        y = ((y_d + y_h + y_w) / 3.0) * self.act(z)
        return residual + self.out_proj(y)
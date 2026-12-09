# MCMamba3D v1.0 — Architecture Specification

> [!NOTE]
> Derived directly from [models/mc_mamba3d.py](../models/mc_mamba3d.py) and [models/s6_modulated.py](../models/s6_modulated.py). No architectural modifications were made on Day 01.

---

## 1. Tensor Dimensions & Modality Availability Representation

- **Input MRI volume:** $X \in \mathbb{R}^{B \times 4 \times D \times H \times W}$, ordered `[T1, T1ce, T2, FLAIR]`.
  - Training patch size: $(D, H, W) = (96, 96, 96)$, $B = 1$ ([train.py#L145-L150](../train.py#L145-L150)).
  - Arbitrary evaluation dimensions are padded symmetrically on the trailing side to multiples of $16$ via `F.pad` ([mc_mamba3d.py#L82-L87](../models/mc_mamba3d.py#L82-L87)) and cropped back to $(D, H, W)$ at output ([mc_mamba3d.py#L121-L122](../models/mc_mamba3d.py#L121-L122)).
- **Modality availability vector:** $v \in \{0, 1\}^{B \times 4}$.
  - Note: `MCMamba3D.forward(x, v)` does **not** internally multiply `x` by `v`; masking is currently performed by callers (`dataset.py#L79`, `train.py#L90`, `eval_15_subsets.py#L169`).
- **Outputs:**
  - `seg_logits` $\in \mathbb{R}^{B \times 3 \times D \times H \times W}$ representing nested regions `[WT, TC, ET]`.
  - `et_presence_logit` $\in \mathbb{R}^{B \times 1}$ representing auxiliary logit for $P(\text{ET} \neq \emptyset)$.

---

## 2. Architecture Diagram

```mermaid
flowchart TD
    X["Input Volume x: (B, 4, D, H, W)"] --> PAD["Pad to mult of 16"]
    V["Availability v: (B, 4)"] --> CTX["compute_modality_context(x, v) -> mod0: (B, 5, D, H, W)"]
    PAD --> CTX
    PAD --> STEM["stem: ResConvBlock3D(4->24, s=2)"]

    CTX --> P1["avg_pool3d(s=2) -> mod1"]
    STEM --> E1["enc1: ModCondS6(24, d_state=8)"]
    P1 --> E1

    E1 --> D2["down2: ResConvBlock3D(24->48, s=2)"]
    P1 --> P2["avg_pool3d(s=2) -> mod2"]
    D2 --> E2["enc2: ModCondS6(48, d_state=8)"]
    P2 --> E2

    E2 --> D3["down3: ResConvBlock3D(48->96, s=2)"]
    P2 --> P3["avg_pool3d(s=2) -> mod3"]
    D3 --> E3["enc3: ModCondS6(96, d_state=8)"]
    P3 --> E3

    E3 --> D4["down4: ResConvBlock3D(96->192, s=2)"]
    P3 --> P4["avg_pool3d(s=2) -> mod4"]
    D4 --> BN["bottleneck: ModCondS6(192, d_state=8)"]
    P4 --> BN

    BN --> ETH["et_head: GAP -> Linear(192->64) -> SiLU -> Linear(64->1)"]
    ETH --> ETLOG["et_presence_logit: (B, 1)"]

    BN --> UP3["up3: ConvT3d(192->96, s=2)"]
    UP3 --> CAT3["Concat(up3, e3) -> dec3(192->96) -> dec3_s6"]
    E3 --> CAT3
    P3 --> CAT3

    CAT3 --> UP2["up2: ConvT3d(96->48, s=2)"]
    UP2 --> CAT2["Concat(up2, e2) -> dec2(96->48) -> dec2_s6"]
    E2 --> CAT2
    P2 --> CAT2

    CAT2 --> UP1["up1: ConvT3d(48->24, s=2)"]
    UP1 --> CAT1["Concat(up1, e1) -> dec1(48->24) -> dec1_s6"]
    E1 --> CAT1
    P1 --> CAT1

    CAT1 --> FUP["final_up: ConvT3d(24->24, s=2)"]
    FUP --> CAT0["Concat(up0, x) -> out_head(28->24->3)"]
    PAD --> CAT0
    CAT0 --> OUT["seg_logits: (B, 3, D, H, W)"]
```

---

## 3. Statistical Modality Context Generation

Implemented in `compute_modality_context(x, v)` ([s6_modulated.py#L8-L21](../models/s6_modulated.py#L8-L21)) in `float32`:

$$
|V|_b = \max\!\left(1,\; \sum_{m=1}^{4} v_{b,m}\right), \qquad
\mu_{b, d, h, w} = \frac{1}{|V|_b} \sum_{m=1}^{4} v_{b,m} x_{b, m, d, h, w}
$$

$$
\sigma^2_{b, d, h, w} = \min\!\left(100.0,\; \frac{1}{|V|_b} \sum_{m=1}^{4} v_{b,m} \big(x_{b, m, d, h, w} - \mu_{b, d, h, w}\big)^2\right)
$$

$$
\text{mod}_0 = \mathrm{Concat}\big(\sigma^2,\; \mathrm{Broadcast}_{D,H,W}(v)\big) \in \mathbb{R}^{B \times 5 \times D \times H \times W}
$$

Stage contexts $\text{mod}_k$ ($k \in \{1, 2, 3, 4\}$) are generated via hierarchical $2 \times 2 \times 2$ average pooling (`F.avg_pool3d`, [mc_mamba3d.py#L92-L104](../models/mc_mamba3d.py#L92-L104)).

> [!WARNING]
> **Critical Mathematical Clarifications on `var_avail`:**
> 1. **Not calibrated uncertainty:** $\sigma^2_{b,d,h,w}$ is purely the empirical voxel-wise intensity variance across available MRI channels after Z-score normalization, not calibrated epistemic or aleatoric predictive uncertainty.
> 2. **Single-modality variance collapse:** Whenever $\sum_{m=1}^4 v_{b,m} = 1$ (all 4 single-modality subsets), $|V|_b = 1$ and $\mu_{b,d,h,w} = x_{b,k,d,h,w}$, so $\sigma^2_{b,d,h,w} \equiv 0$ identically at every voxel. Thus channel 0 of $\text{mod}_k$ carries zero spatial signal in all single-modality regimes.

---

## 4. Shared CNN Encoder, Decoder, and Auxiliary Head

- **`ResConvBlock3D(in_ch, out_ch, stride)`** ([mc_mamba3d.py#L7-L28](../models/mc_mamba3d.py#L7-L28)):
  - Main path: `Conv3d(3x3x3, stride, bias=False) -> GroupNorm(g) -> SiLU -> Conv3d(3x3x3, bias=False) -> GroupNorm(g)`, where $g = \max\{k \le \min(8, \text{out\_ch}) : \text{out\_ch} \bmod k = 0\}$.
  - Skip path: `Conv3d(1x1x1, stride, bias=False)` if `in_ch != out_ch or stride != 1`, else `Identity`.
  - Residual activation: `SiLU(conv(x) + skip(x))`.
- **Encoder (`base_ch=24` -> `[24, 48, 96, 192]`):**
  - `stem` ($4 \to 24, s=2$) $\to$ `enc1` (S6, $48^3$ for $96^3$ input)
  - `down2` ($24 \to 48, s=2$) $\to$ `enc2` (S6, $24^3$)
  - `down3` ($48 \to 96, s=2$) $\to$ `enc3` (S6, $12^3$)
  - `down4` ($96 \to 192, s=2$) $\to$ `bottleneck` (S6, $6^3$)
- **Auxiliary Head (`et_head`):** `AdaptiveAvgPool3d(1) -> Flatten -> Linear(192, 64) -> SiLU -> Linear(64, 1)` ([mc_mamba3d.py#L55-L61](../models/mc_mamba3d.py#L55-L61)).
- **Decoder:**
  - Three `ConvTranspose3d(k=2, s=2)` stages with encoder skip concatenation, each followed by `ResConvBlock3D` and `ModalityConditionedS6Block3D` (`dec3_s6`, `dec2_s6`, `dec1_s6`).
  - `final_up` (`ConvTranspose3d(24->24, k=2, s=2)`) concatenated with padded input `x` (`24 + 4 = 28` channels) into `out_head`: `ResConvBlock3D(28->24) -> Conv3d(24->3, k=1)` ([mc_mamba3d.py#L75-L79,L118-L119](../models/mc_mamba3d.py#L75-L79)).

---

## 5. Modality-Conditioned 3D Selective State-Space Block (`ModalityConditionedS6Block3D`)

Implemented in [models/s6_modulated.py#L24-L166](../models/s6_modulated.py#L24-L166) with `expand=1` ($d_{\text{inner}} = \text{dim}$) and $d_{\text{state}} = 8$:

1. **Pre-norm and Branch Split:**
   $$h = \mathrm{GroupNorm}(g, x), \qquad [u_0, z] = \mathrm{Conv3d}_{1\times 1\times 1}(\text{dim} \to 2C)(h), \qquad u = \mathrm{SiLU}(\mathrm{DWConv3d}_{3\times 3\times 3}(u_0))$$
2. **Modality Context MLP (`mod_net`):**
   `Conv3d(5 -> hidden_mod, 1x1x1) -> SiLU -> Conv3d(hidden_mod -> 2C, 1x1x1)`, where `hidden_mod = max(16, C // 2)`. The final `Conv3d` weights and biases are **zero-initialized** ([s6_modulated.py#L48-L49](../models/s6_modulated.py#L48-L49)), yielding:
   $$[d^{\text{mod}}, b^{\text{mod}}] = \mathrm{mod\_net}(\text{mod\_ctx}) \in \mathbb{R}^{B \times 2C \times D' \times H' \times W'}$$
   At initialization, $d^{\text{mod}} = 0$ and $b^{\text{mod}} = 0$.

### 5.1 Discretization and Recurrence (`_scan_1d_parallel`)

For a flattened 1D sequence $u \in \mathbb{R}^{M \times L \times C}$ with aligned $d^{\text{mod}}, b^{\text{mod}} \in \mathbb{R}^{M \times L \times C}$ ([s6_modulated.py#L68-L95](../models/s6_modulated.py#L68-L95)):

1. **Delta modulation:**
   $$\Delta_t = \mathrm{clamp}\big(\mathrm{softplus}(W_\Delta u_t + b_\Delta + d^{\text{mod}}_t),\; 10^{-4},\; 1.0\big) \in \mathbb{R}^C$$
2. **State-writing / input gate:**
   $$g_t = 1 + \tanh(b^{\text{mod}}_t) \in (0, 2)^C, \qquad \tilde{u}_t = u_t \odot g_t$$
3. **Input/output projections & decay matrix:**
   $$B_t = W_B u_t \in \mathbb{R}^{d_{\text{state}}}, \qquad C_t = W_C u_t \in \mathbb{R}^{d_{\text{state}}}, \qquad A = -\exp(A_{\log}) \in \mathbb{R}^{C \times d_{\text{state}}}_{<0}$$
   Note: $A_{\log}$ is initialized to $\log([1, 2, \dots, d_{\text{state}}])$ repeated across $C$; $b_\Delta$ is initialized via inverse softplus of log-uniform samples in $[0.001, 0.1]$.
4. **Discretization:**
   $$a_{t, c, n} = \exp(\Delta_{t, c} A_{c, n}), \qquad b_{t, c, n} = \Delta_{t, c} \, B_{t, n} \, \tilde{u}_{t, c} = \Delta_{t, c} \, B_{t, n} \, (u_{t, c} \cdot g_{t, c})$$
5. **State-space recurrence & readout:**
   $$h_{t, c, n} = a_{t, c, n} h_{t-1, c, n} + b_{t, c, n}, \qquad h_{-1} = 0$$
   $$y_{t, c} = \sum_{n=1}^{d_{\text{state}}} h_{t, c, n} C_{t, n} + D_c u_{t, c}$$

> [!IMPORTANT]
> **Critical Mathematical Distinctions (v1.0 Code Verification):**
> 1. **Coupled effect of $\Delta_t$:** Because $\Delta_{t,c}$ appears in **both** $a_{t,c,n} = \exp(\Delta_{t,c} A_{c,n})$ and $b_{t,c,n} = \Delta_{t,c} B_{t,n} \tilde{u}_{t,c}$, additive delta modulation $d^{\text{mod}}_t$ affects **both** discretized state retention ($a_t$) and state writing ($b_t$).
> 2. **Exact ZOH vs. approximate input discretization:** $a_t = \exp(\Delta_t A)$ uses exact Zero-Order Hold (ZOH) transition discretization, whereas $b_t = \Delta_t B_t \tilde{u}_t$ uses first-order Euler approximation rather than exact ZOH $(A^{-1}(\exp(\Delta_t A) - I) B_t \tilde{u}_t)$.
> 3. **State-writing gate $g_t$ vs. direct $B$ projection modulation:** `b_gate` ($g_t \in \mathbb{R}^{M \times L \times C}$) multiplies `seq` ($u_t$) **channel-wise**, whereas $B_t \in \mathbb{R}^{M \times L \times d_{\text{state}}}$ is projected to $d_{\text{state}}$ and broadcast across $C$. Algebraically, $B_{t,n} (u_{t,c} g_{t,c}) = (g_{t,c} B_{t,n}) u_{t,c}$, so under the implemented broadcasting $g_t$ is equivalent to a **rank-1 channel-wise rescaling** of the outer product $B_t \otimes u_t$ (constant across all $d_{\text{state}}$ state dimensions $n$), **not** a state-dimension-specific modulation of $W_B u_t$. It should be described precisely as a **state-writing / input gate**, not direct $B$-projection modulation.

### 5.2 Parallel Prefix-Scan Algorithm & Complexity

Lines 84–91 implement a Hillis–Steele inclusive parallel prefix scan over the affine operator $(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1,\; a_2 b_1 + b_2)$ with doubling stride `step = 1, 2, 4, ... < L`:
- **Parallel step depth:** $\lceil \log_2 L \rceil$ iterations.
- **Total computational work:** At each iteration, $L - \text{step}$ elements are updated across $(M, C, d_{\text{state}})$, giving total work $\Theta(M \cdot C \cdot d_{\text{state}} \cdot L \log_2 L)$ per directional scan — **not** $O(L)$ linear work. Autograd retains intermediate `torch.cat` tensors across $\lceil \log_2 L \rceil$ steps unless activation checkpointing is active (`D*H*W >= 32^3`, [s6_modulated.py#L121-L145](../models/s6_modulated.py#L121-L145)).

### 5.3 Spatial Scanning Directions & Output Gating

Each `ModalityConditionedS6Block3D` executes **3 bidirectional scans** (6 directional passes total) along depth (`axis=2`), height (`axis=3`), and width (`axis=4`), using chunking (`chunk_size = 1024` if $D'H'W' \ge 32^3$ else `2048`) over forward+reversed batch `2M`:

$$y_{\text{mean}} = \frac{1}{3}\big(y_D + y_H + y_W\big), \qquad y = y_{\text{mean}} \odot \mathrm{SiLU}(z), \qquad \text{out} = x + W_{\text{out}}(y)$$

---

## 6. Parameter Distribution (Verified via `.venv/bin/python`)

| Block / Module | Channels | `hidden_mod` | Total Params | `mod_net` Params | Non-Mod Params |
|---|---:|---:|---:|---:|---:|
| `stem` | 4 → 24 | — | 18,336 | — | 18,336 |
| `enc1` | 24 | 16 | 4,560 | 912 | 3,648 |
| `down2` | 24 → 48 | — | 94,656 | — | 94,656 |
| `enc2` | 48 | 24 | 14,448 | 2,544 | 11,904 |
| `down3` | 48 → 96 | — | 378,240 | — | 378,240 |
| `enc3` | 96 | 48 | 51,936 | 9,696 | 42,240 |
| `down4` | 96 → 192 | — | 1,512,192 | — | 1,512,192 |
| `bottleneck` | 192 | 96 | 196,032 | 37,824 | 158,208 |
| `et_head` | 192 → 64 → 1 | — | 12,417 | — | 12,417 |
| `up3` + `dec3` | 192 → 96 | — | 912,864 | — | 912,864 |
| `dec3_s6` | 96 | 48 | 51,936 | 9,696 | 42,240 |
| `up2` + `dec2` | 96 → 48 | — | 228,336 | — | 228,336 |
| `dec2_s6` | 48 | 24 | 14,448 | 2,544 | 11,904 |
| `up1` + `dec1` | 48 → 24 | — | 57,144 | — | 57,144 |
| `dec1_s6` | 24 | 16 | 4,560 | 912 | 3,648 |
| `final_up` + `out_head` | 24 + 4 → 3 | — | 39,171 | — | 39,171 |
| **Total** | — | — | **3,591,276** | **64,128** | **3,527,148** |

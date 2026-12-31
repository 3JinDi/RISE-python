# -*- coding: utf-8 -*-
"""
RISE model definition
=====================

Architecture overview (one sample pair):
    Per chromosome (x22, weights shared):
        6-channel IBS -> Linear(6->256) -> SE -> Cross-Attention pooling into
        adaptive ~1cM bins (adjacent bins overlap by 1 site, exp/n without softmax)
        -> U-Net: E0(1cM) -> E1(2cM) -> E2(4cM) -> bottleneck(8cM) =
          CLS + positional embedding + Transformer x2
          -> D2 -> D1 -> D0 (skip fusion, D0 strictly aligned to the 1cM grid)
    Four native CRF scales: D0/D1/D2/bottleneck each with its own 3-state
        IBD emission head and independent linear-chain CRF (transition = global
        trans_logits + conditional offset, conditional head zero-initialized)
        -> four native posterior tracks at 1/2/4/8 cM
    Track grading head:
        Each track: Linear(3->64) -> Mamba x1 -> last real token
        -> 4-scale tokens + CLS fusion (single-layer Transformer)
        -> cross-22-chromosome Transformer x2 (no positional embedding)
        -> mean -> MLP(64->32->9)

Interface (RISE.pth is a bare state_dict; see inference/predict.py for a complete runner):
    model = create_ibs_mamba_model()
    state_dict = torch.load('weights/RISE.pth', map_location='cpu', weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    logits, tg_emb = model(data)                        # logits = [B,9] grade logits;
                                                        # tg_emb = [B,64] grade head embedding
    logits, tg_emb, dense = model(data, return_dense=True)  # requires 'ibd_seg' key in data
        dense['ibd_prob'][c]  # per-bin 3-state IBD posterior [B, N_c, 3] for chromosome c (1 cM)
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    MAMBA_AVAILABLE = True
except ImportError:
    MAMBA_AVAILABLE = False
    selective_scan_fn = None


# ==========================================
# 1. Basic components
# ==========================================

class IBSProjection(nn.Module):
    """Projects 6-channel IBS raw joint probabilities site by site to d_model dims.
    Input [B, 6, L] -> output [B, d_model, L] (length unchanged)."""

    def __init__(self, in_channels=6, d_model=256):
        super().__init__()
        self.proj = nn.Linear(in_channels, d_model)

    def forward(self, ibs_probs):
        x = self.proj(ibs_probs.transpose(1, 2))
        return x.transpose(1, 2)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention. Input/output [B, C, L]."""

    def __init__(self, channels=256, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        s = self.global_pool(x).squeeze(-1)     # [B, C]
        w = self.fc(s).unsqueeze(-1)            # [B, C, 1]
        return x * w


class FixedBinCrossAttention(nn.Module):
    """Cross-Attention pooling with fixed bins (adjacent bins overlap by 1 site,
    stride = bin_size - 1): each bin uses one shared learnable query for cross
    attention and outputs one d_model-dimensional feature. No softmax is used:
    a fixed denominator bin_size replaces sum(exp(s)), so the pooled output is
    (1/n) * sum(exp(s_i) * v_i), eliminating distribution shift across bin widths.
    The last bin is corrected by its real site count (padded sites have
    V = W_v(0) = 0 and contribute nothing naturally).

    Input: x [B, d_model, L]; output: [B, num_bins, d_model],
    num_bins = ceil((L-1)/(bin_size-1)).
    """

    def __init__(self, d_model=256, bin_size=128):
        super().__init__()
        self.d_model = d_model
        self.bin_size = bin_size
        self.query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.scale = d_model ** 0.5

    def forward(self, x, bin_size=None):
        B, C, L = x.shape
        bin_size = self.bin_size if bin_size is None else bin_size
        step = bin_size - 1

        num_bins = max(1, (L - 1 + step - 1) // step)
        L_needed = (num_bins - 1) * step + bin_size
        pad_size = L_needed - L
        if pad_size > 0:
            x = F.pad(x, (0, pad_size), value=0)

        x = x.unfold(dimension=2, size=bin_size, step=step)
        x = x.permute(0, 2, 3, 1).contiguous()      # [B, num_bins, bin_size, d_model]

        K = self.W_k(x)
        V = self.W_v(x)
        attn = torch.matmul(self.query, K.transpose(-1, -2)) / self.scale
        attn = torch.exp(attn)                      # no softmax, fixed denominator

        out = torch.matmul(attn, V).squeeze(2)      # [B, num_bins, d_model]
        out = out / bin_size
        if pad_size > 0:
            out[:, -1] *= bin_size / (bin_size - pad_size)
        return out


def adaptive_bin_size(genetic_dist, target_cM=1.0, min_size=4, max_size=None,
                      bin_mode='exact'):
    """Adaptively choose bin width (in number of sites) by marker density so that
    each bin spans ~target_cM:
        sites_per_cM = L / total chromosome cM
        bin_mode='exact': bin_size = round(target_cM * sites_per_cM)
        bin_mode='pow2' : bin_size = nearest power of 2
    Returns (bin_size:int, sites_per_cM:float); bin_size is None if data degenerate.
    """
    B, L = genetic_dist.shape
    if L < 2:
        return None, float('nan')
    total_cM = (genetic_dist[:, -1] * 100.0).clamp_min(1e-6)
    spc = L / total_cM
    spc_med = float(spc.median().item())
    raw = spc_med * float(target_cM)
    if not math.isfinite(raw) or raw <= 0:
        return None, spc_med
    cap = None if (max_size is None or int(max_size) <= 0) else int(max_size)
    if str(bin_mode).lower() == 'pow2':
        bs = int(2 ** max(0, int(round(math.log2(raw)))))
        bs = max(int(min_size), bs)
        if cap is not None:
            bs = min(cap, bs)
        while bs > L:
            bs //= 2
    else:
        bs = int(raw + 0.5)
        bs = max(int(min_size), bs)
        if cap is not None:
            bs = min(cap, bs)
        bs = min(bs, L)
    if bs < 2:
        return None, spc_med
    return bs, spc_med


class StdMambaBlock(nn.Module):
    """Standard Mamba block (dt/B/C/z all projected from content, no genetic-distance clock)."""

    def __init__(self, d_model=256, d_state=16, d_conv=4, expand=2, dt_rank=None):
        super().__init__()
        self.d_inner = int(expand * d_model)
        self.d_state = d_state
        self.dt_rank = int(dt_rank) if dt_rank else max(1, d_model // 16)

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, kernel_size=d_conv,
            padding=d_conv - 1, groups=self.d_inner, bias=True,
        )
        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        dt_init_std = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt0 = torch.exp(
            torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001))
            + math.log(0.001))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt0 + torch.log(-torch.expm1(-dt0)))

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        # x: [B, L, d_model]
        B, L, _ = x.shape

        x_and_z = self.in_proj(x)
        x_ssm, z = x_and_z.chunk(2, dim=-1)

        x_ssm = x_ssm.transpose(1, 2)
        x_ssm = self.conv1d(x_ssm)[..., :L]
        x_ssm = F.silu(x_ssm)

        proj = self.x_proj(x_ssm.transpose(1, 2))
        dt_low, Bmat, Cmat = torch.split(
            proj, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt_low))
        A = -torch.exp(self.A_log.float())

        if MAMBA_AVAILABLE and x_ssm.is_cuda:
            # selective_scan_fn is a CUDA kernel; on CPU (even when mamba_ssm is
            # installed) fall through to the pure PyTorch recurrence below.
            y = selective_scan_fn(
                x_ssm, delta.transpose(1, 2), A,
                Bmat.transpose(1, 2), Cmat.transpose(1, 2),
                self.D.float(), z=None, delta_bias=None, delta_softplus=False,
            )
            y = y.transpose(1, 2)
        else:
            # Fallback: pure PyTorch step-by-step recurrence (for environments without mamba_ssm)
            dt32 = delta.float().transpose(1, 2)
            u32 = x_ssm.float()
            B32 = Bmat.float().transpose(1, 2)
            C32 = Cmat.float().transpose(1, 2)
            h = torch.zeros(B, self.d_inner, self.d_state,
                            device=x.device, dtype=torch.float32)
            ys = []
            for t in range(L):
                h = torch.exp(dt32[:, :, t:t + 1] * A.unsqueeze(0)) * h \
                    + dt32[:, :, t:t + 1] * B32[:, :, t].unsqueeze(1) \
                    * u32[:, :, t].unsqueeze(-1)
                ys.append(torch.einsum('bdn,bn->bd', h, C32[:, :, t]))
            y = torch.stack(ys, dim=1) + u32.transpose(1, 2) * self.D.float()

        out = F.silu(z) * y
        return self.out_proj(out)


class UNetConvBlock(nn.Module):
    """U-Net convolution block: [LayerNorm -> Conv1d(k=3) -> GELU] x 2 + residual.
    Input/output [B, L, d_model], length unchanged."""

    def __init__(self, d_model=256):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.norm2 = nn.LayerNorm(d_model)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)

    def forward(self, x):
        h = self.conv1(self.norm1(x).transpose(1, 2)).transpose(1, 2)
        h = F.gelu(h)
        h = self.conv2(self.norm2(h).transpose(1, 2)).transpose(1, 2)
        h = F.gelu(h)
        return x + h


class LinearChainCRF(nn.Module):
    """Linear-chain CRF (3-state IBD sequence smoothing) with log-space forward-backward,
    returning per-bin marginal probabilities.
    Initial transition log-potentials: diagonal +1.5 (segment persistence), off-diagonal -1.5,
    (0,2)/(2,0) = -3.0 (direct IBD0<->IBD2 jumps disallowed; must pass through IBD1).
    trans_offsets (neural CRF, optional) [S,N,3,3]: per-position transition offsets;
    transition entering position t = trans_logits + trans_offsets[:,t] (t>=1).
    lengths [S] (optional): exact mask for right-padded batched mode — emissions at
    padded positions are set to 0 and transitions replaced with log-identity, strictly
    equivalent to per-sequence calls.
    """

    def __init__(self, num_states=3):
        super().__init__()
        t = torch.full((num_states, num_states), -1.5)
        t.fill_diagonal_(1.5)
        t[0, 2] = -3.0
        t[2, 0] = -3.0
        self.trans_logits = nn.Parameter(t)

    def forward(self, emissions, lengths=None, trans_offsets=None):
        # emissions: [S, N, K]
        log_e = F.log_softmax(emissions.float(), dim=-1)
        T = self.trans_logits.float()
        S_, N, K = log_e.shape

        T_steps = None
        if trans_offsets is not None:
            T_steps = (T.unsqueeze(0).unsqueeze(0) + trans_offsets.float())[:, 1:]
        if lengths is not None:
            real = torch.arange(N, device=log_e.device).unsqueeze(0) \
                < lengths.to(log_e.device).unsqueeze(1)          # [S, N]
            log_e = torch.where(real.unsqueeze(-1), log_e, torch.zeros_like(log_e))
            logI = torch.full((K, K), float('-inf'),
                              device=log_e.device, dtype=log_e.dtype)
            logI.fill_diagonal_(0.0)
            T_base = T.unsqueeze(0).unsqueeze(0) if T_steps is None else T_steps
            T_steps = torch.where(real[:, 1:].unsqueeze(-1).unsqueeze(-1),
                                  T_base, logI)                  # [S, N-1, K, K]

        alpha = log_e[:, 0]
        alphas = [alpha]
        for t in range(1, N):
            Tt = T_steps[:, t - 1] if T_steps is not None else T
            alpha = torch.logsumexp(alpha.unsqueeze(-1) + Tt, dim=1) + log_e[:, t]
            alphas.append(alpha)
        alphas = torch.stack(alphas, dim=1)

        beta = torch.zeros(S_, K, device=log_e.device, dtype=log_e.dtype)
        betas = [beta]
        for t in range(N - 2, -1, -1):
            Tt = T_steps[:, t] if T_steps is not None else T
            beta = torch.logsumexp(
                Tt + (log_e[:, t + 1] + beta).unsqueeze(1), dim=2)
            betas.append(beta)
        betas = torch.stack(betas[::-1], dim=1)

        return F.softmax(alphas + betas, dim=-1)                # [S, N, K]


# ==========================================
# 2. Per-bin label utilities (used when return_dense=True and interval labels
#    are provided in the input; _bin_edge_indices is also imported directly
#    by downstream analysis scripts)
# ==========================================

def _bin_edge_indices(L, bin_size, num_bins=None):
    """Unified bin boundary indices: bin i covers sites [i*(bs-1), min(i*(bs-1)+bs-1, L-1)]
    (adjacent bins overlap by 1 site)."""
    step = bin_size - 1
    N = num_bins if num_bins is not None else max(1, (L - 1 + step - 1) // step)
    starts_idx = np.arange(N) * step
    ends_idx = np.minimum(starts_idx + bin_size - 1, L - 1)
    return starts_idx, ends_idx, N


def compute_bin_spans(dist, bin_size, num_bins=None):
    """Per-bin span in cM [B, N] (using the same bin boundaries as the soft labels)."""
    B, L = dist.shape
    starts_idx, ends_idx, N = _bin_edge_indices(L, bin_size, num_bins)
    starts_t = torch.from_numpy(starts_idx).to(dist.device)
    ends_t = torch.from_numpy(ends_idx).to(dist.device)
    span = (dist[:, ends_t] - dist[:, starts_t]).clamp_min(1e-9)
    return span * 100.0


def _bin_overlap_m(bin_lo, bin_hi, seg_lo, seg_hi):
    """Overlap length (in Morgans) of each bin with a set of non-overlapping sorted intervals."""
    ov = np.zeros(len(bin_lo), dtype=np.float64)
    for s, e in zip(seg_lo, seg_hi):
        ov += np.clip(np.minimum(bin_hi, e) - np.maximum(bin_lo, s), 0.0, None)
    return ov


def compute_bin_soft_labels(dist, bin_size, ibd_seg, chrom_idx, num_bins=None):
    """Per-bin IBD soft labels: [B, N, 3] = [1-f1-f2, f1, f2],
    where f1/f2 = fraction of the bin's genetic span covered by IBD1/IBD2 intervals.
    ibd_seg[b][chrom_idx] = [n,3] (start_m, end_m, state; 1=IBD1, 2=IBD2).
    """
    B, L = dist.shape
    starts_idx, ends_idx, N = _bin_edge_indices(L, bin_size, num_bins)

    ibd_soft = np.zeros((B, N, 3), dtype=np.float64)
    dist_np = dist.detach().cpu().numpy().astype(np.float64)

    for b in range(B):
        d = dist_np[b]
        bin_lo = d[starts_idx]
        bin_hi = d[ends_idx]
        span = np.maximum(bin_hi - bin_lo, 1e-9)

        segs = ibd_seg[b][chrom_idx]                            # [n,3]
        f1 = np.zeros(N, dtype=np.float64)
        f2 = np.zeros(N, dtype=np.float64)
        if len(segs) > 0:
            m1 = segs[:, 2] == 1
            m2 = segs[:, 2] == 2
            if m1.any():
                f1 = _bin_overlap_m(bin_lo, bin_hi, segs[m1, 0], segs[m1, 1]) / span
            if m2.any():
                f2 = _bin_overlap_m(bin_lo, bin_hi, segs[m2, 0], segs[m2, 1]) / span
        f1 = np.clip(f1, 0.0, 1.0)
        f2 = np.clip(f2, 0.0, 1.0)
        f0 = np.clip(1.0 - f1 - f2, 0.0, 1.0)
        tot = f0 + f1 + f2
        ibd_soft[b, :, 0] = f0 / tot
        ibd_soft[b, :, 1] = f1 / tot
        ibd_soft[b, :, 2] = f2 / tot

    return torch.from_numpy(ibd_soft.astype(np.float32)).to(dist.device)


# ==========================================
# 3. Single-chromosome encoder (U-Net + bottleneck Transformer)
# ==========================================

class MambaChromosomeEncoder(nn.Module):
    """Single-chromosome encoder (one instance shared across all 22 chromosomes):
        IBS probabilities (6->256) -> SE -> adaptive ~target_cM bin Cross-Attention pooling
        -> U-Net: E0(1cM) -> E1(2cM) -> E2(4cM) -> bottleneck(8cM)
        Bottleneck = CLS + learned positional embedding + TransformerEncoder x2;
        chromosome feature = final CLS state; decoder D2/D1/D0 fuses skips back to 1cM.
    With return_sequence=True, returns (feat, {'D0','D1','D2','B'} multi-scale feature dict).
    """

    def __init__(self, d_model=256, bin_size=128, target_cM=1.0, bin_mode='exact'):
        super().__init__()
        self.d_model = d_model
        self.bin_size = bin_size                # fallback value if adaptive sizing fails
        self.target_cM = float(target_cM)
        self.bin_mode = str(bin_mode)
        self.last_bin_size = None               # diagnostic: actual bin width from last call
        self.last_sites_per_cM = None           # diagnostic: marker density from last call

        self.ibs_projection = IBSProjection(in_channels=6, d_model=d_model)
        self.se = SEBlock(channels=d_model)
        self.cross_attn_pool = FixedBinCrossAttention(d_model=d_model, bin_size=bin_size)

        # U-Net encoder/decoder (256 channels throughout)
        self.unet_e0 = UNetConvBlock(d_model)
        self.unet_down1 = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1)
        self.unet_e1 = UNetConvBlock(d_model)
        self.unet_down2 = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1)
        self.unet_e2 = UNetConvBlock(d_model)
        self.unet_down3 = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1)

        # Bottleneck (8cM) = CLS + positional embedding + TransformerEncoder x2
        # (pos_emb length 513: N/8 is at most ~40 in practice; index 0 is for CLS)
        self.bottleneck_cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.bottleneck_pos_emb = nn.Parameter(torch.randn(1, 513, d_model) * 0.02)
        _bt_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=512, dropout=0.1,
            activation='gelu', batch_first=True, norm_first=True)
        self.bottleneck_transformer = nn.TransformerEncoder(
            _bt_layer, num_layers=2, enable_nested_tensor=False)

        self.unet_fuse2 = nn.Conv1d(d_model * 2, d_model, kernel_size=1)
        self.unet_d2 = UNetConvBlock(d_model)
        self.unet_fuse1 = nn.Conv1d(d_model * 2, d_model, kernel_size=1)
        self.unet_d1 = UNetConvBlock(d_model)
        self.unet_fuse0 = nn.Conv1d(d_model * 2, d_model, kernel_size=1)
        self.unet_d0 = UNetConvBlock(d_model)

    def forward(self, ibs_probs, genetic_dist, return_sequence=False):
        # ibs_probs: [B, 6, L]; genetic_dist: [B, L] (cumulative Morgans)
        x = self.ibs_projection(ibs_probs)              # [B, 256, L]
        x = self.se(x)                                  # [B, 256, L]

        bs, spc = adaptive_bin_size(genetic_dist, target_cM=self.target_cM,
                                    bin_mode=self.bin_mode)
        if bs is None:
            bs = self.bin_size
        self.last_bin_size = bs
        self.last_sites_per_cM = spc

        x = self.cross_attn_pool(x, bin_size=bs)        # [B, N, 256] (~1cM grid)

        def down(x, conv):
            return conv(x.transpose(1, 2)).transpose(1, 2)      # stride-2: ceil(L/2)

        def up(x, ref_len):
            x = F.interpolate(x.transpose(1, 2), scale_factor=2,
                              mode='linear', align_corners=False).transpose(1, 2)
            return x[:, :ref_len]

        def fuse(cat_feat, conv):
            return conv(cat_feat.transpose(1, 2)).transpose(1, 2)

        E0 = self.unet_e0(x)                                    # [B, N, 256]
        E1 = self.unet_e1(down(E0, self.unet_down1))            # [B, ceil(N/2), 256]
        E2 = self.unet_e2(down(E1, self.unet_down2))            # [B, ceil(N/4), 256]
        Bd = down(E2, self.unet_down3)                          # [B, ceil(N/8), 256]

        # Bottleneck Transformer + CLS (chromosome feature = final CLS state)
        Bb, Nb = Bd.shape[0], Bd.shape[1]
        cls = self.bottleneck_cls.expand(Bb, -1, -1)
        seq = torch.cat([cls, Bd], dim=1)                       # [B, N8+1, 256]
        seq = seq + self.bottleneck_pos_emb[:, :Nb + 1]
        seq = self.bottleneck_transformer(seq)
        feat = seq[:, 0, :]                                     # CLS readout
        Bd = seq[:, 1:, :]                                      # sequence part (CLS removed)

        D2 = self.unet_d2(fuse(torch.cat([up(Bd, E2.shape[1]), E2], dim=-1),
                               self.unet_fuse2))
        D1 = self.unet_d1(fuse(torch.cat([up(D2, E1.shape[1]), E1], dim=-1),
                               self.unet_fuse1))
        D0 = self.unet_d0(fuse(torch.cat([up(D1, E0.shape[1]), E0], dim=-1),
                               self.unet_fuse0))                # [B, N, 256] strictly aligned

        if return_sequence:
            return feat, {'D0': D0, 'D1': D1, 'D2': D2, 'B': Bd}
        return feat


# ==========================================
# 5. Four-scale native CRF grading head (track_grade_arch='msn')
# ==========================================

class NativeScaleGradeHead(nn.Module):
    """Four-scale native CRF grading head: directly consumes the four 3-state posterior
    tracks at native resolutions (1/2/4/8 cM, outputs of their own emission heads + CRFs).
    At each scale: Linear(3->d) -> Mamba x1 (pre-norm residual) -> last real token readout;
    the 4 scale tokens + a learnable CLS token are fused by single-layer self-attention
    (read out at CLS); cross-chromosome [B,22,d] without positional embedding
    -> Transformer x2 -> mean -> MLP(d->32->9).

    Interface: forward(prob_tracks, lengths_list, return_emb=False)
      prob_tracks:  4 tensors [S=22B, N_s, 3] (each padded to the max length in its scale batch)
      lengths_list: 4 tensors [S] (real bin counts at each scale)
    """

    def __init__(self, d=64, num_classes=9, nhead=4):
        super().__init__()
        self.d = d
        n_scales = 4
        self.in_projs = nn.ModuleList([nn.Linear(3, d) for _ in range(n_scales)])
        self.norms = nn.ModuleList(
            [nn.ModuleList([nn.LayerNorm(d)]) for _ in range(n_scales)])
        self.mambas = nn.ModuleList(
            [nn.ModuleList([StdMambaBlock(d, 16, 4, 2)]) for _ in range(n_scales)])
        self.final_norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_scales)])
        # CLS token for cross-scale fusion readout (content-adaptive weighting of scale branches)
        self.scale_cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        f_layer = nn.TransformerEncoderLayer(d, nhead, 128, dropout=0.1,
                                             activation='gelu', batch_first=True,
                                             norm_first=True)
        self.scale_fuse = nn.TransformerEncoder(f_layer, num_layers=1,
                                                enable_nested_tensor=False)
        c_layer = nn.TransformerEncoderLayer(d, nhead, 128, dropout=0.1,
                                             activation='gelu', batch_first=True,
                                             norm_first=True)
        self.cross_tf = nn.TransformerEncoder(c_layer, num_layers=2,
                                              enable_nested_tensor=False)
        self.classifier = nn.Sequential(
            nn.Linear(d, 32), nn.GELU(), nn.Dropout(0.1), nn.Linear(32, num_classes))

    def forward(self, prob_tracks, lengths_list, return_emb=False,
                num_chromosomes=22):
        """Forward pass over four native probability tracks.

        num_chromosomes defaults to 22 so existing callers and weight shapes are unchanged;
        no learned parameter depends on the chromosome count (cross-chromosome Transformer
        has no positional embedding).
        """
        reads = []
        for prob, ln, proj, norms, mambas, fnorm in zip(
                prob_tracks, lengths_list, self.in_projs, self.norms,
                self.mambas, self.final_norms):
            S = prob.shape[0]
            h = proj(prob)                                        # [S, N_s, d]
            for norm, layer in zip(norms, mambas):
                h = h + layer(norm(h))
            h = fnorm(h)
            last = h[torch.arange(S, device=h.device),
                     (ln.to(h.device) - 1).clamp_min(0)]          # [S, d]
            reads.append(last)
        toks = torch.stack(reads, dim=1)                          # [S, 4, d]
        cls = self.scale_cls.expand(prob_tracks[0].shape[0], -1, -1)
        fused = self.scale_fuse(torch.cat([cls, toks], dim=1))[:, 0]   # [S, d]
        B = prob_tracks[0].shape[0] // num_chromosomes
        x = fused.view(num_chromosomes, B, -1).transpose(0, 1)    # [B, num_chromosomes, d]
        x = self.cross_tf(x)
        pooled = x.mean(dim=1)                                    # [B, d]
        logits = self.classifier(pooled)                          # [B, 9]
        if return_emb:
            return logits, pooled
        return logits


# ==========================================
# 6. Full model
# ==========================================

class IBSMambaNet(nn.Module):
    """RISE: U-Net multi-scale single-chromosome encoding + four-scale
    native CRFs + track grading head."""

    def __init__(self, d_model=256, num_classes=9, bin_size=128,
                 target_cM=1.0, bin_mode='exact'):
        super().__init__()
        self.chrom_encoder = MambaChromosomeEncoder(
            d_model=d_model, bin_size=bin_size, target_cM=target_cM,
            bin_mode=bin_mode)

        # 1cM (D0) dense IBD head + global CRF (neurally conditioned)
        self.dense_ibd_head = nn.Linear(d_model, 3)
        self.crf = LinearChainCRF(num_states=3)
        self.crf_cond_head = nn.Linear(d_model, 3 * 3)
        # Four native CRF scales (msn): separate emission heads + independent CRFs + conditional heads at 2/4/8cM
        self.scale_ibd_heads = nn.ModuleDict(
            {'2': nn.Linear(d_model, 3), '4': nn.Linear(d_model, 3),
             '8': nn.Linear(d_model, 3)})
        self.scale_crfs = nn.ModuleDict(
            {'2': LinearChainCRF(3), '4': LinearChainCRF(3), '8': LinearChainCRF(3)})
        self.scale_cond_heads = nn.ModuleDict({
            k: nn.Linear(d_model, 3 * 3) for k in ('2', '4', '8')})
        # Grading head (classification output)
        self.track_grade_head = NativeScaleGradeHead(d=64, num_classes=num_classes)

        self._init_custom_weights()
        # msn initialization: copy emission heads from the 1cM main head and transition matrices from the main CRF
        with torch.no_grad():
            for h in self.scale_ibd_heads.values():
                h.weight.copy_(self.dense_ibd_head.weight)
                h.bias.copy_(self.dense_ibd_head.bias)
            for c in self.scale_crfs.values():
                c.trans_logits.copy_(self.crf.trans_logits)
            # Zero-initialize conditional heads: exact starting point equivalent to fixed-transition CRF
            self.crf_cond_head.weight.zero_()
            self.crf_cond_head.bias.zero_()
            for _h in self.scale_cond_heads.values():
                _h.weight.zero_()
                _h.bias.zero_()

    def _init_custom_weights(self):
        """Custom initialization that skips parameters internal to Mamba blocks"""
        for name, m in self.named_modules():
            if "mamba" in name.lower() and "norm" not in name.lower():
                continue
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, chromosomes_data, return_dense=False):
        ibs_list = chromosomes_data['ibs']              # n_chr x [B, 6, L_c]
        dist_list = chromosomes_data['genetic_dist']    # n_chr x [B, L_c]
        n_chr = len(ibs_list)
        if n_chr == 0 or len(dist_list) != n_chr:
            raise ValueError('ibs and genetic_dist must be non-empty lists of equal length')

        # Return per-bin posteriors and soft labels when return_dense=True and IBD interval labels are provided
        want_dense = bool(return_dense) and 'ibd_seg' in chromosomes_data

        # 1. Encode each chromosome (U-Net multi-scale features; bottleneck CLS chromosome feature is no longer
        #    used — the old cross-chromosome main classifier was removed; encoder still returns it for interface completeness)
        dense_H = []          # per-chromosome D0 [B, N_c, 256]
        dense_aux_feats = []  # per-chromosome (D1, D2, B)
        dense_dict = {'ibd_prob': [], 'ibd_soft': [],
                      'ibd_aux': [], 'ibd_emit': [], 'ibd_span': []} if want_dense else None
        for i in range(n_chr):
            _, H = self.chrom_encoder(ibs_list[i], dist_list[i],
                                      return_sequence=True)
            dense_H.append(H['D0'])
            dense_aux_feats.append((H['D1'], H['D2'], H['B']))
            if want_dense:
                bs_i = self.chrom_encoder.last_bin_size
                dense_dict['ibd_soft'].append(compute_bin_soft_labels(
                    dist_list[i], bs_i, chromosomes_data['ibd_seg'],
                    chrom_idx=i, num_bins=H['D0'].shape[1]))
                dense_dict['ibd_span'].append(
                    compute_bin_spans(dist_list[i], bs_i, H['D0'].shape[1]))

        # 2. Batched dense head computation: right-pad n_chr chromosomes x B into [n_chr*B, N_max, C],
        #    run emission head and CRF once (masking guarantees exact equivalence to per-sequence calls)
        B = dense_H[0].shape[0]
        C = dense_H[0].shape[2]
        Ns = [f.shape[1] for f in dense_H]
        N_max = max(Ns)
        H_pad = dense_H[0].new_zeros(n_chr * B, N_max, C)
        for c, f in enumerate(dense_H):
            H_pad[c * B:(c + 1) * B, :f.shape[1]] = f
        lengths = torch.tensor([n for n in Ns for _ in range(B)],
                               device=H_pad.device, dtype=torch.long)

        emissions_all = self.dense_ibd_head(H_pad)              # [n_chr*B, N_max, 3]
        offsets = self.crf_cond_head(H_pad).view(H_pad.shape[0], N_max, 3, 3)
        prob_all = self.crf(emissions_all, lengths, trans_offsets=offsets)

        if want_dense:
            ibd_probs = [prob_all[c * B:(c + 1) * B, :Ns[c]] for c in range(n_chr)]
            for c in range(n_chr):
                dense_dict['ibd_prob'].append(ibd_probs[c])
                # Emission logits before CRF (for Viterbi decoding)
                dense_dict['ibd_emit'].append(
                    emissions_all[c * B:(c + 1) * B, :Ns[c]])

        # 3. Four native CRF scales (msn): D1(2cM)/D2(4cM)/bottleneck(8cM) each with its own
        #    emission head + independent CRF; the 1cM scale is prob_all above
        native_probs = [(prob_all, lengths)]
        for s_i, key in enumerate(('2', '4', '8')):
            feats_s = [dense_aux_feats[c][s_i] for c in range(n_chr)]
            Ns_s = [f.shape[1] for f in feats_s]
            N_max_s = max(Ns_s)
            pad_s = H_pad.new_zeros(n_chr * B, N_max_s, C)
            for c, f in enumerate(feats_s):
                pad_s[c * B:(c + 1) * B, :f.shape[1]] = f
            len_s = torch.tensor([n for n in Ns_s for _ in range(B)],
                                 device=H_pad.device, dtype=torch.long)
            em_s = self.scale_ibd_heads[key](pad_s)
            off_s = self.scale_cond_heads[key](pad_s).view(
                pad_s.shape[0], N_max_s, 3, 3)
            prob_s = self.scale_crfs[key](em_s, len_s, trans_offsets=off_s)
            native_probs.append((prob_s, len_s))

        # 4. Track grading head: consumes the four native posterior tracks (classification output)
        tg_logits, self.last_tg_emb = self.track_grade_head(
            [p for p, _ in native_probs], [l for _, l in native_probs],
            return_emb=True, num_chromosomes=n_chr)

        # 5. Deep supervision targets (assembled only when want_dense): native posteriors at 2/4/8cM
        #    paired with soft labels obtained by average-pooling the 1cM ibd_soft labels
        if want_dense:
            dense_dict['track_grade_logits'] = tg_logits
            for s_i, (prob_s, len_s) in enumerate(native_probs[1:]):
                Ns_s = [dense_aux_feats[c][s_i].shape[1] for c in range(n_chr)]
                factor = 2 ** (s_i + 1)                     # 2cM=2, 4cM=4, 8cM=8
                for c in range(n_chr):
                    soft = dense_dict['ibd_soft'][c]
                    sp = F.avg_pool1d(soft.transpose(1, 2), kernel_size=factor,
                                      stride=factor, ceil_mode=True
                                      ).transpose(1, 2)
                    n_t = Ns_s[c]
                    aux = prob_s[c * B:(c + 1) * B, :n_t]
                    if s_i == 0:
                        dense_dict['ibd_aux'].append([])
                    dense_dict['ibd_aux'][c].append((aux, sp[:, :n_t].contiguous()))

        if want_dense:
            return tg_logits, self.last_tg_emb, dense_dict
        return tg_logits, self.last_tg_emb


def create_ibs_mamba_model(config: dict = None):
    """Factory function that builds the RISE model.
    Uses default architecture dimensions (optionally overridden via the config dict).
    """
    if config is None:
        config = {}
    return IBSMambaNet(
        d_model=config.get('cnn_output_channels', 256),
        num_classes=config.get('num_classes', 9),
        bin_size=config.get('bin_size', 128),
        target_cM=config.get('target_cM', 1.0),
        bin_mode=config.get('bin_mode', 'exact'),
    )


# ==========================================
# 7. Smoke test
# ==========================================
if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = IBSMambaNet().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model created successfully, total parameters: {n_params:,}")

    batch_size = 2
    mock_data = {
        'ibs': [torch.randn(batch_size, 6, 400, device=device).softmax(dim=1) for _ in range(22)],
        'genetic_dist': [torch.sort(torch.rand(batch_size, 400, device=device) * 1.5)[0]
                         for _ in range(22)],
    }
    model.eval()
    with torch.no_grad():
        logits, tg_emb = model(mock_data)
    print(f"Output logits shape: {logits.shape}")     # [2, 9]
    print(f"Grade head embedding shape: {tg_emb.shape}")  # [2, 64]

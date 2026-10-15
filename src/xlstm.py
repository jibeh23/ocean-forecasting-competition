"""xLSTM building blocks 

The forecaster treats each of the 14 daily SST maps as one token, runs a residual stack of
mLSTM / sLSTM blocks over the 14 tokens, and predicts per-cell corrections to persistence.
"""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class CausalConv1d(nn.Module):
    """Dimension-wise (depthwise) causal convolution over time: (batch, time, dim) -> (batch, time, dim)."""
    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__(); self.kernel_size = kernel_size
        # weight[j] multiplies x_{t-j}; implemented as shifted sums.
        self.weight = nn.Parameter(torch.randn(kernel_size, dim) / max(kernel_size, 1) ** 0.5) if kernel_size > 0 else None
        self.bias = nn.Parameter(torch.zeros(dim)) if kernel_size > 0 else None
    def forward(self, x):
        if self.weight is None: return x
        T = x.shape[1]; padded = F.pad(x, (0, 0, self.kernel_size - 1, 0))
        out = self.bias
        for j in range(self.kernel_size):
            start = self.kernel_size - 1 - j
            out = out + padded[:, start:start + T] * self.weight[j]
        return out


class BlockDiagonal(nn.Module):
    """Linear layer whose weight matrix is block-diagonal (num_blocks independent square blocks)."""
    def __init__(self, dim: int, num_blocks: int, bias: bool = True):
        super().__init__()
        if dim % num_blocks: raise ValueError(f"dim {dim} must be divisible by num_blocks {num_blocks}")
        self.num_blocks, self.block_size = num_blocks, dim // num_blocks
        self.weight = nn.Parameter(torch.empty(num_blocks, self.block_size, self.block_size))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None
        nn.init.normal_(self.weight, std=(2.0 / (5 * self.block_size)) ** 0.5)  # small_init from the xLSTM code base
    def forward(self, x):
        y = torch.einsum("...nh,noh->...no", x.reshape(*x.shape[:-1], self.num_blocks, self.block_size), self.weight)
        y = y.reshape(*x.shape)
        return y if self.bias is None else y + self.bias


class MultiHeadNorm(nn.Module):
    """Head-wise GroupNorm: normalizes each head's features separately. Input (..., heads, head_dim)."""
    def __init__(self, num_heads: int, head_dim: int, eps: float = 1e-5):
        super().__init__(); self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_heads, head_dim))
    def forward(self, x):
        x = (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, keepdim=True, unbiased=False) + self.eps)
        return x * self.weight


def mlstm_parallel(q, k, v, i_pre, f_pre, eps: float = 1e-6):
    """Stabilized parallel mLSTM 

    q, k, v: (batch, heads, time, head_dim); i_pre, f_pre: (batch, heads, time) gate pre-activations.
    Equivalent to the recurrence C_t = f_t C_{t-1} + i_t v_t k_t^T, n_t = f_t n_{t-1} + i_t k_t,
    h_t = C_t q_t / max(|n_t^T q_t|, 1) with exponential input gate and sigmoid forget gate.
    """
    T = q.shape[-2]
    cum_log_f = torch.cumsum(F.logsigmoid(f_pre), dim=-1)                                   # (B, NH, T)
    log_d = cum_log_f.unsqueeze(-1) - cum_log_f.unsqueeze(-2) + i_pre.unsqueeze(-2)          # log F_ij + i_j
    causal = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
    log_d = log_d.masked_fill(~causal, float("-inf"))
    row_max = log_d.amax(dim=-1, keepdim=True)                                               # stabilizer m_i
    d = torch.exp(log_d - row_max)
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1]) * d
    normalizer = torch.maximum(scores.sum(-1, keepdim=True).abs(), torch.exp(-row_max))
    return (scores / (normalizer + eps)) @ v


class MLSTMBlock(nn.Module):
    """Pre up-projection residual block around an mLSTM layer."""
    def __init__(self, dim, num_heads=4, proj_factor=2.0, conv_kernel=4, qkv_block_size=4, dropout=0.0):
        super().__init__()
        inner = int(round(proj_factor * dim / (num_heads * qkv_block_size))) * num_heads * qkv_block_size
        inner = max(inner, num_heads * qkv_block_size)
        self.num_heads, self.inner = num_heads, inner
        self.norm = nn.LayerNorm(dim)
        self.up = nn.Linear(dim, 2 * inner)
        self.conv = CausalConv1d(inner, conv_kernel)
        nblocks = inner // qkv_block_size
        self.q, self.k, self.v = BlockDiagonal(inner, nblocks), BlockDiagonal(inner, nblocks), BlockDiagonal(inner, nblocks)
        self.i_gate, self.f_gate = nn.Linear(3 * inner, num_heads), nn.Linear(3 * inner, num_heads)
        self.out_norm = MultiHeadNorm(num_heads, inner // num_heads)
        self.learnable_skip = nn.Parameter(torch.ones(inner))
        self.down = nn.Linear(inner, dim)
        self.dropout = nn.Dropout(dropout)
        # Gate initialization from the paper: forget-gate bias equidistant in [3, 6], input gate near zero.
        nn.init.zeros_(self.f_gate.weight); nn.init.zeros_(self.i_gate.weight)
        with torch.no_grad():
            self.f_gate.bias.copy_(torch.linspace(3.0, 6.0, num_heads)); nn.init.normal_(self.i_gate.bias, std=0.1)

    def forward(self, x):
        B, T, _ = x.shape; NH = self.num_heads; DH = self.inner // NH
        x_m, z = self.up(self.norm(x)).chunk(2, dim=-1)
        x_c = F.silu(self.conv(x_m))
        q, k, v = self.q(x_c), self.k(x_c), self.v(x_m)   # value path bypasses the convolution
        gate_in = torch.cat([q, k, v], dim=-1)
        i_pre, f_pre = self.i_gate(gate_in).transpose(1, 2), self.f_gate(gate_in).transpose(1, 2)
        heads = lambda t: t.view(B, T, NH, DH).transpose(1, 2)
        h = mlstm_parallel(heads(q), heads(k), heads(v), i_pre, f_pre).transpose(1, 2)    # (B, T, NH, DH)
        h = self.out_norm(h).reshape(B, T, self.inner)
        h = (h + self.learnable_skip * x_c) * F.silu(z)                                   # LSkip + Swish output gate
        return x + self.dropout(self.down(h))


class SLSTMBlock(nn.Module):
    """Post up-projection residual block: sLSTM layer with memory mixing, then a gated GeLU MLP."""
    def __init__(self, dim, num_heads=4, proj_factor=4 / 3, conv_kernel=4, dropout=0.0, forget_gate="sigmoid"):
        super().__init__()
        if dim % num_heads: raise ValueError("dim must be divisible by num_heads")
        if forget_gate not in ("sigmoid", "exp"): raise ValueError("forget_gate must be 'sigmoid' or 'exp'")
        self.num_heads, self.head_dim, self.forget_gate = num_heads, dim // num_heads, forget_gate
        self.norm = nn.LayerNorm(dim)
        self.conv = CausalConv1d(dim, conv_kernel)
        self.w_i, self.w_f, self.w_z, self.w_o = (BlockDiagonal(dim, num_heads) for _ in range(4))
        # Block-diagonal recurrent matrices R_z, R_i, R_f, R_o: memory mixing within each head only.
        self.recurrent = nn.Parameter(torch.randn(4, num_heads, self.head_dim, self.head_dim) * 0.02)
        self.out_norm = MultiHeadNorm(num_heads, self.head_dim)
        ff = int(round(proj_factor * dim))
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn_up, self.ffn_down = nn.Linear(dim, 2 * ff), nn.Linear(ff, dim)
        self.dropout = nn.Dropout(dropout)
        with torch.no_grad():
            self.w_f.bias.copy_(torch.linspace(3.0, 6.0, num_heads).repeat_interleave(self.head_dim))
            nn.init.zeros_(self.w_i.bias)

    def forward(self, x):
        B, T, D = x.shape; NH, DH = self.num_heads, self.head_dim
        h_in = self.norm(x); x_c = F.silu(self.conv(h_in))
        pre = torch.stack([self.w_z(h_in), self.w_i(x_c), self.w_f(x_c), self.w_o(h_in)], 0).view(4, B, T, NH, DH)
        c = x.new_zeros(B, NH, DH); n = x.new_zeros(B, NH, DH); m = x.new_zeros(B, NH, DH); h = x.new_zeros(B, NH, DH)
        outputs = []
        for t in range(T):
            rec = torch.einsum("bnh,gnho->gbno", h, self.recurrent)
            z_t, i_t, f_t, o_t = (pre[:, :, t] + rec).unbind(0)
            log_f = F.logsigmoid(f_t) if self.forget_gate == "sigmoid" else f_t
            m_new = torch.maximum(log_f + m, i_t)                       # stabilizer state (Eq. 15)
            i_s, f_s = torch.exp(i_t - m_new), torch.exp(log_f + m - m_new)  # Eqs. 16-17
            c = f_s * c + i_s * torch.tanh(z_t)
            n = f_s * n + i_s
            h = torch.sigmoid(o_t) * c / n.clamp_min(1e-6)
            m = m_new; outputs.append(h)
        y = self.out_norm(torch.stack(outputs, 1)).reshape(B, T, D)
        x = x + self.dropout(y)
        a, b = self.ffn_up(self.ffn_norm(x)).chunk(2, dim=-1)
        return x + self.dropout(self.ffn_down(F.gelu(a) * b))


SLSTM_LAYOUTS = ("none", "first", "middle", "alternate", "all")


def slstm_positions(layout: str, num_blocks: int) -> set[int]:
    """Block indices that use sLSTM; the rest use mLSTM. 'none' = xLSTM[1:0], 'all' = xLSTM[0:1]."""
    if layout == "none": return set()
    if layout == "first": return {0}
    if layout == "middle": return {num_blocks // 2}
    if layout == "alternate": return set(range(1, num_blocks, 2))
    if layout == "all": return set(range(num_blocks))
    raise ValueError(f"Unknown sLSTM layout {layout!r}; choose from {SLSTM_LAYOUTS}")


def day_of_year(dates) -> torch.Tensor:
    """Zero-based day of year for an array of numpy datetime64 dates."""
    dates = np.asarray(dates).astype("datetime64[D]")
    return torch.from_numpy((dates - dates.astype("datetime64[Y]")).astype(np.int64).astype(np.float32))


def harmonics(doy: torch.Tensor, order: int) -> torch.Tensor:
    """Annual Fourier features [1, sin(k a), cos(k a), ...] for k = 1..order: (..., 2 * order + 1)."""
    angle = 2 * math.pi * doy.unsqueeze(-1) / 365.25
    k = torch.arange(1, order + 1, dtype=doy.dtype, device=doy.device)
    return torch.cat([torch.ones_like(angle), torch.sin(k * angle), torch.cos(k * angle)], dim=-1)


def build_stack(dim, num_blocks, layout, num_heads, mlstm_proj_factor, slstm_proj_factor, conv_kernel, qkv_block_size, dropout, forget_gate):
    s_pos = slstm_positions(layout, num_blocks)
    return nn.ModuleList(
        SLSTMBlock(dim, num_heads, slstm_proj_factor, conv_kernel, dropout, forget_gate) if i in s_pos
        else MLSTMBlock(dim, num_heads, mlstm_proj_factor, conv_kernel, qkv_block_size, dropout)
        for i in range(num_blocks))


class XLSTM(nn.Module):
    """xLSTM SST forecaster: 14 daily maps (+ dates) -> residual xLSTM stack -> 3 days of corrections to persistence.

    token_mode="map":  one token per day (the whole map is embedded), temporal xLSTM over the 14 tokens.
    token_mode="cell": each grid cell is its own 14-day sequence (local 3x3 conv features + learned cell
                       embedding) through a temporal xLSTM shared by all cells, followed by Vision-LSTM style
                       spatial mLSTM blocks that scan the cell tokens in alternating directions.
    Both modes add an optional linear skip over the whole window (ridge-initializable) and, when
    climatology_order > 0, seasonal-climatology features whose harmonics are fitted on training data.
    """
    uses_dates = True  # forward takes (x, day_of_year)

    def __init__(self, grid_shape=(12, 14), forecast_days=3, input_mean=0.0, input_std=1.0, mask=None,
                 token_mode="map", embedding_dim=128, num_blocks=4, slstm_layout="middle", num_heads=4,
                 mlstm_proj_factor=2.0, slstm_proj_factor=4 / 3, conv_kernel=4, qkv_block_size=4, dropout=0.1,
                 input_dropout=0.0, forget_gate="sigmoid", encoder="linear", encoder_channels=16,
                 spatial_blocks=2, linear_skip=True, readout="last", climatology_order=0, input_days=14):
        super().__init__()
        if input_std <= 0: raise ValueError("input_std must be positive")
        if token_mode not in ("map", "cell"): raise ValueError("token_mode must be 'map' or 'cell'")
        if encoder not in ("linear", "conv"): raise ValueError("encoder must be 'linear' or 'conv'")
        if readout not in ("last", "last_mean"): raise ValueError("readout must be 'last' or 'last_mean'")
        H, W = grid_shape; cells = H * W
        self.grid_shape, self.forecast_days, self.readout, self.token_mode = tuple(grid_shape), forecast_days, readout, token_mode
        self.climatology_order, self.input_days = int(climatology_order), int(input_days)
        self.channels = 3 if self.climatology_order else 2
        self.register_buffer("input_mean", torch.tensor(float(input_mean)))
        self.register_buffer("input_std", torch.tensor(float(input_std)))
        self.register_buffer("mask", torch.ones(H, W) if mask is None else torch.as_tensor(mask, dtype=torch.float32))
        # Per-cell harmonic climatology coefficients (filled from training data by fit_climatology).
        self.register_buffer("climatology", torch.zeros(2 * self.climatology_order + 1, H, W))
        stack = dict(num_heads=num_heads, mlstm_proj_factor=mlstm_proj_factor, slstm_proj_factor=slstm_proj_factor,
                     conv_kernel=conv_kernel, qkv_block_size=qkv_block_size, dropout=dropout, forget_gate=forget_gate)
        d = embedding_dim
        if token_mode == "map":
            if encoder == "conv":
                self.encoder = nn.Sequential(
                    nn.Conv2d(self.channels, encoder_channels, 3, padding=1), nn.GELU(),
                    nn.Conv2d(encoder_channels, encoder_channels, 3, padding=1), nn.GELU(),
                    nn.Flatten(), nn.Linear(encoder_channels * cells, d))
            else:
                self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(self.channels * cells, d))
            self.spatial = nn.ModuleList()
        else:
            self.encoder = nn.Conv2d(self.channels, d, 3, padding=1)
            self.cell_embedding = nn.Parameter(torch.randn(cells, d) * 0.02)
            self.spatial = build_stack(d, spatial_blocks, "none", **stack)
            self.spatial_norm = nn.LayerNorm(d)
        self.season = nn.Linear(2 * self.climatology_order, d) if self.climatology_order else None
        self.input_dropout = nn.Dropout(input_dropout)
        self.blocks = build_stack(d, num_blocks, slstm_layout, **stack)
        self.post_norm = nn.LayerNorm(d)
        readout_dim = d * (2 if readout == "last_mean" else 1)
        self.head = nn.Linear(readout_dim, forecast_days * (cells if token_mode == "map" else 1))
        skip_in = self.channels * input_days * cells + (forecast_days * cells + 2 * self.climatology_order if self.climatology_order else 0)
        self.skip = nn.Linear(skip_in, forecast_days * cells) if linear_skip else None
        # Start exactly at persistence: all correction paths are zero at initialization.
        for layer in [self.head] + ([self.skip] if self.skip is not None else []):
            nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)

    # ----- seasonal climatology ----------------------------------------------------------------
    def _climatology_at(self, doy):
        """Climatological SST (deg C) for each day-of-year in doy (...): returns (..., H, W)."""
        return torch.einsum("...k,khw->...hw", harmonics(doy, self.climatology_order), self.climatology)

    @torch.no_grad()
    def fit_climatology(self, X, doy):
        """Least-squares harmonic climatology per cell from training inputs (preprocessing on train only)."""
        if not self.climatology_order: return self
        days = doy.unsqueeze(1) - self.input_days + torch.arange(self.input_days, dtype=doy.dtype)  # date of every input day
        A = harmonics(days.reshape(-1).double(), self.climatology_order)
        target = X.reshape(-1, X.shape[-2] * X.shape[-1]).double()
        coef = torch.linalg.lstsq(A, target).solution
        self.climatology.copy_(coef.reshape(-1, *X.shape[-2:]).float())
        return self

    # ----- inputs ------------------------------------------------------------------------------
    def features(self, x, doy=None):
        """Per-day standardized anomaly, change relative to the last day and (optionally) climatology anomaly."""
        last = x[:, -1:]
        channels = [(x - self.input_mean) / self.input_std * self.mask, (x - last) / self.input_std * self.mask]
        if self.climatology_order:
            if doy is None: raise ValueError("This model uses climatology features: pass day_of_year")
            days = doy.unsqueeze(1) - x.shape[1] + torch.arange(x.shape[1], dtype=doy.dtype, device=doy.device)
            channels.append((x - self._climatology_at(days)) / self.input_std * self.mask)
        return torch.stack(channels, dim=2)                                                 # (B, T, C, H, W)

    def skip_inputs(self, x, doy=None, features=None):
        features = self.features(x, doy) if features is None else features
        parts = [features.reshape(len(x), -1)]
        if self.climatology_order:
            leads = doy.unsqueeze(1) + torch.arange(-1, self.forecast_days, dtype=doy.dtype, device=doy.device)
            clim = self._climatology_at(leads)                                              # (B, 1 + leads, H, W)
            parts += [((clim[:, 1:] - clim[:, :-1]) / self.input_std * self.mask).reshape(len(x), -1),
                      harmonics(doy, self.climatology_order)[:, 1:]]
        return torch.cat(parts, dim=1)

    @torch.no_grad()
    def fit_linear_skip(self, X, y, ridge_lambda, doy=None, weights=None, freeze=False, batch_size=512):
        """Closed-form ridge solution for the linear skip on training data (the xLSTM then learns the residual).

        The skip predicts daily increments in standardized units, matching the cumulative-sum output.
        """
        if self.skip is None: raise ValueError("Model was built with linear_skip=False")
        dims = self.skip.in_features + 1
        gram = torch.zeros(dims, dims, dtype=torch.float64); cross = torch.zeros(dims, self.skip.out_features, dtype=torch.float64)
        for start in range(0, len(X), batch_size):
            xb, yb = X[start:start + batch_size], y[start:start + batch_size]
            db = None if doy is None else doy[start:start + batch_size]
            a = torch.cat([self.skip_inputs(xb, db), torch.ones(len(xb), 1)], 1).double()
            previous = torch.cat([xb[:, -1:], yb[:, :-1]], 1)
            target = ((yb - previous) / self.input_std * self.mask).reshape(len(xb), -1).double()
            if weights is not None:
                w = weights[start:start + batch_size].double().sqrt().unsqueeze(1); a, target = a * w, target * w
            gram += a.T @ a; cross += a.T @ target
        penalty = torch.full((dims,), float(ridge_lambda) * len(X) / 1000.0, dtype=torch.float64); penalty[-1] = 0.0
        solution = torch.linalg.solve(gram + torch.diag(penalty), cross)
        self.skip.weight.copy_(solution[:-1].T.float()); self.skip.bias.copy_(solution[-1].float())
        self.skip.weight.requires_grad_(not freeze); self.skip.bias.requires_grad_(not freeze)
        return self

    # ----- forward -----------------------------------------------------------------------------
    def _summarize(self, h):
        h = self.post_norm(h)
        return h[:, -1] if self.readout == "last" else torch.cat([h[:, -1], h.mean(1)], dim=-1)

    def forward(self, x, day_of_year=None):
        if x.ndim != 4: raise ValueError("Expected x with shape (batch, time, latitude, longitude)")
        B, T, H, W = x.shape; cells = H * W
        last = x[:, -1]
        features = self.features(x, day_of_year)                                           # (B, T, C, H, W)
        season = None
        if self.season is not None:
            days = day_of_year.unsqueeze(1) - T + torch.arange(T, dtype=day_of_year.dtype, device=x.device)
            season = self.season(harmonics(days, self.climatology_order)[..., 1:])         # (B, T, d)
        if self.token_mode == "map":
            h = self.encoder(features.reshape(B * T, self.channels, H, W)).view(B, T, -1)
            if season is not None: h = h + season
            h = self.input_dropout(h)
            for block in self.blocks: h = block(h)
            changes = self.head(self._summarize(h)).view(B, self.forecast_days, H, W)
        else:
            local = self.encoder(features.reshape(B * T, self.channels, H, W))             # (B*T, d, H, W)
            h = local.view(B, T, -1, cells).permute(0, 3, 1, 2) + self.cell_embedding[None, :, None]  # (B, cells, T, d)
            if season is not None: h = h + season.unsqueeze(1)
            h = self.input_dropout(h.reshape(B * cells, T, -1))
            for block in self.blocks: h = block(h)                                         # temporal xLSTM per cell
            h = self._summarize(h).view(B, cells, -1)
            for i, block in enumerate(self.spatial):                                       # ViL: alternate scan direction
                h = block(h) if i % 2 == 0 else block(h.flip(1)).flip(1)
            changes = self.head(self.spatial_norm(h)).view(B, H, W, self.forecast_days).permute(0, 3, 1, 2)
        if self.skip is not None:
            changes = changes + self.skip(self.skip_inputs(x, day_of_year, features)).view(B, self.forecast_days, H, W)
        changes = torch.cumsum(changes, dim=1)
        return last.unsqueeze(1) + changes * self.input_std

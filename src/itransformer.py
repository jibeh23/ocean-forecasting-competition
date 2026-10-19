"""iTransformer SST forecaster (https://arxiv.org/abs/2310.06625), adapted to the competition grid.

The original iTransformer inverts the usual Transformer: every variate's whole look-back window is
embedded as one token, and attention runs across variates instead of across time. Here each ocean grid
cell is a variate, so the encoder sees ~one token per cell (14 days -> d_model) and attention learns
which cells inform each other. Changes from the reference implementation:

- (B, 14, H, W) maps are flattened to (B, 14, N) and, with ocean_only, land cells are dropped as tokens
  (they are not scored and only carry fill values); land cells are returned as persistence.
- Day-of-year sin/cos of each input day are embedded as extra covariate tokens, the role x_mark_enc
  plays in DataEmbedding_inverted; they are filtered out before the projector, as in the paper.
- A learned per-cell embedding is added to each token, because the inverted embedding alone does not
  tell the encoder which cell a token came from.
- The projector predicts daily changes from the last observed day (summed over the 3 lead days) in the
  per-token units of the Non-stationary normalization (use_norm), instead of the raw normalized forecast.
  It is zero-initialized so training starts exactly at persistence, which is hard to beat at 1-3 days.
"""
from __future__ import annotations
import math
import torch
from torch import nn


def input_day_features(doy: torch.Tensor, input_days: int) -> torch.Tensor:
    """sin/cos of the day of year of each input day: doy (B,) of lead day 1 -> (B, input_days, 2)."""
    days = doy.unsqueeze(1) - input_days + torch.arange(input_days, dtype=doy.dtype, device=doy.device)
    angle = 2 * math.pi * days / 365.25
    return torch.stack([torch.sin(angle), torch.cos(angle)], dim=-1)


class ITransformer(nn.Module):
    """14 daily maps (+ dates) -> inverted Transformer over cell tokens -> 3 days of corrections to persistence."""
    uses_dates = True  # forward takes (x, day_of_year)

    def __init__(self, grid_shape=(12, 14), forecast_days=3, input_mean=0.0, input_std=1.0, mask=None, input_days=14,
                 d_model=128, n_heads=8, e_layers=2, d_ff=256, dropout=0.1, activation="gelu", use_norm=True,
                 ocean_only=True, cell_embedding=True, date_tokens=True):
        super().__init__()
        if input_std <= 0: raise ValueError("input_std must be positive")
        H, W = grid_shape
        self.grid_shape, self.forecast_days, self.input_days = tuple(grid_shape), forecast_days, int(input_days)
        self.use_norm, self.date_tokens = bool(use_norm), bool(date_tokens)
        self.register_buffer("input_mean", torch.tensor(float(input_mean)))
        self.register_buffer("input_std", torch.tensor(float(input_std)))
        ocean = torch.ones(H * W, dtype=torch.bool) if mask is None or not ocean_only else torch.as_tensor(mask, dtype=torch.bool).reshape(-1)
        self.register_buffer("token_cells", ocean.nonzero().squeeze(1))  # flat grid index of each cell token
        num_tokens = len(self.token_cells)
        # DataEmbedding_inverted: Linear(seq_len -> d_model) over each variate's (and covariate's) series.
        self.embedding = nn.Linear(self.input_days, d_model)
        self.cell_embedding = nn.Parameter(torch.randn(num_tokens, d_model) * 0.02) if cell_embedding else None
        self.embedding_dropout = nn.Dropout(dropout)
        # Encoder-only, post-norm layers (attention + 1x1-conv FFN, each followed by LayerNorm), then a final LayerNorm.
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, activation, batch_first=True, norm_first=False)
        self.encoder = nn.TransformerEncoder(layer, e_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)
        self.projector = nn.Linear(d_model, forecast_days)
        nn.init.zeros_(self.projector.weight); nn.init.zeros_(self.projector.bias)  # starts out as pure persistence

    def forward(self, x, day_of_year=None):
        if x.ndim != 4 or x.shape[1] != self.input_days:
            raise ValueError(f"Expected x with shape (batch, {self.input_days}, latitude, longitude)")
        B, T, H, W = x.shape
        series = x.reshape(B, T, H * W)[:, :, self.token_cells]                          # B L N
        last = series[:, -1:]
        if self.use_norm:  # Non-stationary normalization: each token by its own window mean and std
            means = series.mean(1, keepdim=True).detach()
            stdev = torch.sqrt(torch.var(series - means, dim=1, keepdim=True, unbiased=False) + 1e-5)
        else:              # global statistics from train.npz
            means, stdev = self.input_mean, self.input_std
        series = (series - means) / stdev

        tokens = self.embedding(series.transpose(1, 2))                                   # B L N -> B N E
        if self.cell_embedding is not None: tokens = tokens + self.cell_embedding
        if self.date_tokens:
            if day_of_year is None: raise ValueError("This model uses date tokens: pass day_of_year")
            covariates = input_day_features(day_of_year.to(x.dtype), T)                  # B L 2
            tokens = torch.cat([tokens, self.embedding(covariates.transpose(1, 2))], dim=1)
        encoded = self.encoder(self.embedding_dropout(tokens))                           # B N E -> B N E

        n = series.shape[2]
        correction = self.projector(encoded[:, :n]).transpose(1, 2)                      # B N S -> B S N (covariates filtered)
        forecast = last + torch.cumsum(correction, dim=1) * stdev                         # de-normalized correction to persistence
        output = x[:, -1:].repeat(1, self.forecast_days, 1, 1).reshape(B, self.forecast_days, H * W).clone()
        output[:, :, self.token_cells] = forecast                                        # land cells stay persistence
        return output.view(B, self.forecast_days, H, W)

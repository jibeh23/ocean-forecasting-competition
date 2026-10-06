"""Models used in the competition."""
from __future__ import annotations
from pyclbr import Class
import torch
from torch import nn



class PersistenceModel(nn.Module):
    """Repeat the most recently observed SST map for each forecast day."""
    def __init__(self, forecast_days: int = 3):
        super().__init__(); self.forecast_days = forecast_days
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4: raise ValueError("Expected x with shape (batch, time, latitude, longitude)")
        return x[:, -1:, :, :].repeat(1, self.forecast_days, 1, 1)

class SmallCNN(nn.Module):
    """Compact spatial model that predicts corrections to persistence."""
    def __init__(self, hidden_channels=32, forecast_days=3, input_mean=0.0, input_std=1.0):
        super().__init__()
        if input_std <= 0: raise ValueError("input_std must be positive")
        self.forecast_days, self.hidden_channels = forecast_days, hidden_channels
        self.register_buffer("input_mean", torch.tensor(float(input_mean)))
        self.register_buffer("input_std", torch.tensor(float(input_std)))
        self.network = nn.Sequential(
            nn.Conv2d(14, hidden_channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hidden_channels, forecast_days, 1),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 14: raise ValueError("Expected x with shape (batch, 14, latitude, longitude)")
        correction = self.network((x - self.input_mean) / self.input_std) * self.input_std
        persistence = x[:, -1:, :, :].repeat(1, self.forecast_days, 1, 1)
        return persistence + correction

def build_model(model_type: str, *, hidden_channels=32, input_mean=0.0, input_std=1.0) -> nn.Module:
    if model_type == "persistence": return PersistenceModel()
    if model_type == "small_cnn":
        return SmallCNN(hidden_channels=hidden_channels, input_mean=input_mean, input_std=input_std)
    raise ValueError(f"Unknown model type: {model_type}")

class GRUForecaster(nn.Module):
    def __init__(self, hidden_size=128, forecast_days=3, input_mean=0.0, input_std=1.0, height=12, width=14):
        super().__init__()
        self.forecast_days, self.h, self.w = forecast_days, height, width
        self.register_buffer("input_mean", torch.tensor(float(input_mean)))
        self.register_buffer("input_std", torch.tensor(float(input_std)))
        self.gru = nn.GRU(height * width, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, forecast_days * height * width)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)  # starts out as pure persistence

    def forward(self, x):                      # x: (B, 14, H, W)
        b, t, h, w = x.shape
        z = ((x - self.input_mean) / self.input_std).reshape(b, t, h * w)
        out, _ = self.gru(z)
        corr = self.head(out[:, -1]).reshape(b, self.forecast_days, h, w) * self.input_std
        return x[:, -1:].repeat(1, self.forecast_days, 1, 1) + corr

def build_model(model_type:  str, *, hidden_channels=32, input_mean=0.0, input_std=1.0, kernel_size=3, dilations=(1, 2, 4), dropout=0.1) -> nn.Module:
    if model_type == "tcn": return TCNModel(hidden_channels=hidden_channels, input_mean=input_mean, input_std=input_std, kernel_size=kernel_size, dilations=dilations, dropout=dropout)
    if model_type == "persistence": return PersistenceModel()
    if model_type == "small_cnn":
        return SmallCNN(hidden_channels=hidden_channels, input_mean=input_mean, input_std=input_std)
    if model_type == "gru":
        return GRUForecaster(hidden_size=hidden_channels, input_mean=input_mean, input_std=input_std)
    raise ValueError(f"Unknown model type: {model_type}")


class CasualConv1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super().__init__()
        self.left_pad = dilation * (kernel_size - 1)
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)

    def forward(self, x):
        x = nn.functional.pad(x, (self.left_pad, 0))
        return self.conv(x)


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.main_path = nn.Sequential(
            CasualConv1D(in_channels, out_channels, kernel_size, dilation),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.shortcut = (nn.Identity() if in_channels == out_channels else
                         nn.Conv1d(in_channels, out_channels, kernel_size=1))

    def forward(self, x):
        return nn.functional.relu(self.main_path(x) + self.shortcut(x))


class TCNModel(nn.Module):
    """Apply dilated temporal convolutions to each grid cell's history."""

    def __init__(self, hidden_channels=32, kernel_size=3, dilations=(1, 2, 4),
                 dropout=0.1, forecast_days=3, grid_shape=(12, 14),
                 input_mean=0.0, input_std=1.0):
        super().__init__()
        if input_std <= 0:
            raise ValueError("input_std must be positive")
        self.grid_shape = tuple(grid_shape)
        self.dilations = tuple(dilations)
        self.forecast_days = forecast_days
        self.register_buffer("input_mean", torch.tensor(float(input_mean)))
        self.register_buffer("input_std", torch.tensor(float(input_std)))

        cells_per_map = self.grid_shape[0] * self.grid_shape[1]  # 168
        blocks = []
        in_channels = cells_per_map

        for dilation in self.dilations:
            blocks.append(
                TemporalBlock(
                    in_channels, hidden_channels, kernel_size, dilation, dropout
                )
            )
            in_channels = hidden_channels

        self.network = nn.Sequential(*blocks)
        self.readout = nn.Linear(
            hidden_channels, forecast_days * cells_per_map,
        )  # 32 -> 504 with the default settings
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[-2:]) != self.grid_shape:
            raise ValueError(
                f"Expected x with shape (batch, time, {self.grid_shape[0]}, {self.grid_shape[1]})"
            )
        batch, time, height, width = x.shape
        # Normalize the input data.
        normalized = (x - self.input_mean) / self.input_std

        # Flatten each map: (B, 14, 12, 14) -> (B, 14, 168).
        flattened = normalized.reshape(batch, time, height * width)

        # Conv1d expects (batch, channels, time): (B, 14, 168) -> (B, 168, 14).
        temporal_input = flattened.transpose(1, 2)

        # The TCN returns (B, hidden_channels, time); select the final time step.
        hidden_sequence = self.network(temporal_input)
        final_hidden_state = hidden_sequence[:, :, -1]  # (B, hidden_channels)

        # Read out all forecast maps: (B, 504) -> (B, 3, 12, 14) by default.
        correction = self.readout(final_hidden_state).reshape(
            batch, self.forecast_days, height, width
        ) * self.input_std
        persistence = x[:, -1:].repeat(1, self.forecast_days, 1, 1)
        return persistence + correction

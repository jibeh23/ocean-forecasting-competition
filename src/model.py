"""Models used in the competition."""
from __future__ import annotations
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

def build_model(model_type: str, *, hidden_channels=32, input_mean=0.0, input_std=1.0,
                 kernel_size=3, dilations=(1, 2, 4)) -> nn.Module:
    if model_type == "persistence": return PersistenceModel()
    if model_type == "small_cnn":
        return SmallCNN(hidden_channels=hidden_channels, input_mean=input_mean, input_std=input_std)
    if model_type == "tcn":
        return TCNModel(
            grid_shape=(12, 14),
            hidden_channels=hidden_channels,
            kernel_size=kernel_size,
            dilations=tuple(dilations),
            input_mean=input_mean,
            input_std=input_std,
        )

    raise ValueError(f"Unknown model type: {model_type}")


class CausalConv1D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation)

    def forward(self, x):
        return self.conv(x)

class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout):
        
        super().__init__()
        self.main_path = nn.Sequential(
        CausalConv1D(in_channels, out_channels, kernel_size, dilation),
            nn.ReLU(),
        )
        self.shortcut = (
            nn.Identity() if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, kernel_size=1)
)
    def forward(self, x):
        return self.main_path(x) + self.shortcut(x) # not sure if this is correct yet


class TCNModel(nn.Module):
    def __init__(self, grid_shape, hidden_channels, kernel_size, dilations, dropout):
        super().__init__()
        self.grid_shape = grid_shape
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.dilations = dilations
        self.dropout = dropout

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
        self.readout = nn.Linear( hidden_channels, forecast_days * cells_per_map,
)  # 32 -> 504 with the default settings


# need to add foward function 

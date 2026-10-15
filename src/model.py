"""Models used in the competition."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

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

<<<<<<< HEAD
def build_model(model_type: str, *, hidden_channels=32, input_mean=0.0, input_std=1.0, grid_shape =(12,14), hidden_size = 32, forecast_days = 3, mask=None, **model_kwargs) -> nn.Module:
=======
def build_model(model_type: str, *, hidden_channels=32, input_mean=0.0, input_std=1.0,
                 kernel_size=3, dilations=(1, 2, 4), grid_shape=(12, 14)) -> nn.Module:
>>>>>>> e1a4e434ec040a70b84129b4f01b7878a8bab0af
    if model_type == "persistence": return PersistenceModel()
    if model_type == "LSTM":
        return LSTM(grid_shape=grid_shape,hidden_size=hidden_size,forecast_days=forecast_days, mean= input_mean, standard_deviation=input_std)
    if model_type == "small_cnn":
        return SmallCNN(hidden_channels=hidden_channels, input_mean=input_mean, input_std=input_std)
<<<<<<< HEAD
    if model_type == "xlstm":
        from src.xlstm import XLSTM
        return XLSTM(grid_shape=grid_shape, forecast_days=forecast_days, input_mean=input_mean, input_std=input_std, mask=mask, **model_kwargs)
    raise ValueError(f"Unknown model type: {model_type}")

def model_kwargs_from_config(model_cfg: dict) -> dict:
    """Constructor arguments from a YAML model section (everything except the type)."""
    return {key: value for key, value in model_cfg.items() if key != "type"}



class LSTM(nn.Module): #define class
    def __init__(self,grid_shape, hidden_size, forecast_days, mean, standard_deviation):
        super().__init__()
        self.grid_shape = grid_shape
        self.hidden_size = hidden_size
        self.forecast_days = forecast_days
        self.mean = mean
        self.standard_deviation = standard_deviation
        
        #recurrent layer
        self.LSTM = nn.LSTM(input_size=168, hidden_size=hidden_size, batch_first=True)
        
        #output layer
        self.output_layer = nn.Linear(hidden_size, forecast_days * 12 * 14)
        
    def forward(self, x):
        batch_size = x.shape[0]

        x_flat = x.reshape(batch_size, 14, 12 * 14)
        lstm_output, (hidden_state, cell_state) = self.LSTM(x_flat)

        final_summary = lstm_output[:, -1, :]
        changes = self.output_layer(final_summary)
        changes = changes.reshape(batch_size, self.forecast_days, 12, 14)
        cumulative_changes = torch.cumsum(changes, dim=1)

        last_map = x[:, -1]   # (batch, 12, 14) if x is (batch, 14, 12, 14)

        return last_map.unsqueeze(1) + cumulative_changes
=======
    if model_type == "tcn":
        return TCNModel(
            grid_shape=tuple(grid_shape),
            hidden_channels=hidden_channels,
            kernel_size=kernel_size,
            dilations=tuple(dilations),
            input_mean=input_mean,
            input_std=input_std,
        )
    if model_type == "gru":
        return GRUForecaster(hidden_size=hidden_channels, input_mean=input_mean, input_std=input_std)
    raise ValueError(f"Unknown model type: {model_type}")


class CausalConv1D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)

    def forward(self, x):
        x = F.pad(x, (self.padding, 0))
        return self.conv(x)

class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        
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
    def __init__(self, grid_shape, hidden_channels, kernel_size, dilations, input_mean=0.0, input_std=1.0):
        super().__init__()
        if input_std <= 0: raise ValueError("input_std must be positive")
        self.grid_shape = grid_shape
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.dilations = dilations
        self.forecast_days = 3
        self.register_buffer("input_mean", torch.tensor(float(input_mean)))
        self.register_buffer("input_std", torch.tensor(float(input_std)))

        cells_per_map = self.grid_shape[0] * self.grid_shape[1]  # 168
        blocks = []
        in_channels = cells_per_map

        for dilation in self.dilations:
            blocks.append(
                TemporalBlock(
                    in_channels, hidden_channels, kernel_size, dilation
                )
            )
            in_channels = hidden_channels

        self.network = nn.Sequential(*blocks)
        self.readout = nn.Linear( hidden_channels, self.forecast_days * cells_per_map,
)  # 32 -> 504 with the default settings

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError("Expected x with shape (batch, time, latitude, longitude)")
        batch_size = x.shape[0]
        persistence = x[:, -1:, :, :].repeat(1, self.forecast_days, 1, 1)
        x = (x - self.input_mean) / self.input_std

        # (B, T, H, W)
        #       |
        # (B, H*W, T)
        x = x.flatten(2)
        x = x.transpose(1, 2)

        # TCN
        x = self.network(x)

        # Take representation from final time step
        x = x[:, :, -1]

        # (B, hidden_channels) -> (B, 504)
        x = self.readout(x)

        # (B, 504) -> (B, 3, 12, 14)
        correction = x.view(
            batch_size,
            self.forecast_days,
            self.grid_shape[0],
            self.grid_shape[1]
        ) * self.input_std

        return persistence + correction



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
>>>>>>> e1a4e434ec040a70b84129b4f01b7878a8bab0af

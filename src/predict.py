"""Generate three-day predictions for test_inputs.npz (one checkpoint, or the mean of several)."""
import argparse
from pathlib import Path
import numpy as np
import torch
from src.dataset import SSTDataset
from src.model import build_model, model_kwargs_from_config
from src.train import dataset_day_of_year, predict_array

def load_checkpoint(path, device, mask=None):
    checkpoint = torch.load(path, map_location=device, weights_only=False); model_type = checkpoint["model_type"]
    model = build_model(model_type, input_mean=float(checkpoint["input_mean"]), input_std=float(checkpoint["input_std"]), mask=mask,
                        **model_kwargs_from_config(checkpoint.get("model_config", {})))
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), model_type

def main():
    p = argparse.ArgumentParser(); p.add_argument("--input", default="data/test_inputs.npz"); p.add_argument("--output", default="outputs/test_predictions.npz")
    p.add_argument("--model", default="persistence"); p.add_argument("--checkpoint", nargs="+", help="one or more checkpoints; predictions are averaged")
    p.add_argument("--batch-size", type=int, default=64); p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"]); args = p.parse_args()
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto": device_name = "cpu"
    if device_name == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA was requested, but no CUDA GPU is available")
    device = torch.device(device_name); dataset = SSTDataset(args.input, require_targets=False)
    X, doy = torch.from_numpy(dataset.X), dataset_day_of_year(dataset)
    if args.checkpoint:
<<<<<<< HEAD
        members = [load_checkpoint(path, device, dataset.mask) for path in args.checkpoint]
        model_type = members[0][1] if len(members) == 1 else f"ensemble_of_{len(members)}_{members[0][1]}"
        predictions = torch.stack([predict_array(model, X, device, doy, args.batch_size) for model, _ in members]).mean(0).numpy()
=======
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False); 
        model_type = checkpoint["model_type"]; 
        model_cfg = checkpoint.get("model_config", {})
        tcn_settings = {}										# make a new dictionary for TCN specific params
        if model_type == "tcn":
            tcn_settings = {
                "kernel_size": model_cfg.get("kernel_size", 3),
                "dilations": model_cfg.get("dilations", (1, 2, 4)),
                "grid_shape": model_cfg.get("grid_shape", (12, 14)),
            }
        model = build_model(model_type, 
                            hidden_channels=int(model_cfg.get("hidden_channels", 32)),
                            **tcn_settings, 
                            input_mean=float(checkpoint["input_mean"]), 
                            input_std=float(checkpoint["input_std"]))
        model.load_state_dict(checkpoint["model_state_dict"])
>>>>>>> e1a4e434ec040a70b84129b4f01b7878a8bab0af
    else:
        model_type = args.model
        if model_type != "persistence": raise ValueError("A trained model requires --checkpoint")
        predictions = predict_array(build_model(model_type).to(device), X, device, batch_size=args.batch_size).numpy()
    with np.load(args.input, allow_pickle=False) as source:
        dates, lat, lon = source["dates"], source["lat"], source["lon"]
        mask = source["mask"] if "mask" in source else np.ones((len(lat), len(lon)), bool)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, predictions=predictions, dates=dates, lat=lat, lon=lon, mask=mask, model=np.asarray(model_type))
    print(f"Saved {predictions.shape[0]} forecasts from {model_type} to {output}")

if __name__ == "__main__": main()

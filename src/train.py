"""Train or evaluate one competition model from a YAML configuration."""
import argparse, copy, json, math, random, time
from pathlib import Path
import numpy as np
import torch, yaml
from torch.utils.data import DataLoader
from src.dataset import SSTDataset
from src.evaluate import rmse
from src.model import build_model, model_kwargs_from_config

def choose_device(requested):
    if requested == "auto": return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA was requested, but no CUDA GPU is available")
    return torch.device(requested)

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def evaluate(model, loader, mask, device):
    model.eval(); predictions, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            predictions.append(model(x.to(device)).cpu()); targets.append(y)
    return float(rmse(torch.cat(predictions), torch.cat(targets), mask))

def run_model(model, x, doy=None):
    """Call a model, passing the day of year to models that use dates (the xLSTM)."""
    return model(x, doy) if getattr(model, "uses_dates", False) else model(x)

def predict_array(model, X, device, doy=None, batch_size=256):
    model.eval()
    with torch.no_grad():
        return torch.cat([run_model(model, X[i:i + batch_size].to(device), None if doy is None else doy[i:i + batch_size].to(device)).cpu()
                          for i in range(0, len(X), batch_size)])

def dataset_day_of_year(dataset):
    if dataset.dates is None: return None
    from src.xlstm import day_of_year
    return day_of_year(dataset.dates)

def recency_weights(dates, halflife_years):
    """Sample weights that halve every `halflife_years` going back from the newest training example."""
    if not halflife_years or dates is None: return None
    age_days = (dates.max() - dates).astype("timedelta64[D]").astype(np.float64)
    weights = 0.5 ** (age_days / (365.25 * float(halflife_years)))
    return torch.from_numpy(weights / weights.mean()).float()

def lr_at(step, total_steps, warmup_steps, base_lr, schedule):
    if step < warmup_steps: return base_lr * (step + 1) / warmup_steps
    if schedule != "cosine": return base_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress)))

def fit(config, *, verbose=True, epoch_callback=None):
    """Train the configured model with early stopping on validation; returns metrics, best state and model.

    `epoch_callback(epoch, validation_score)` lets the tuner report progress and prune (it may raise).
    With `train_on_validation: true` the validation split is appended to the training data and the model
    is trained for exactly `epochs` epochs (use the best epoch found in an earlier run); the reported
    validation score is then in-sample and only a sanity check.
    """
    seed = int(config.get("seed", 444)); set_seed(seed)
    torch.set_num_threads(int(config.get("num_threads", torch.get_num_threads())))
    model_cfg = config["model"]; model_type = model_cfg["type"]
<<<<<<< HEAD
    batch_size = int(config.get("batch_size", 64)); device = choose_device(config.get("device", "auto"))
    validation = SSTDataset(config["data"]["validation_file"]); training = SSTDataset(config["data"]["train_file"])
    if not np.array_equal(training.mask, validation.mask): raise ValueError("Training and validation masks do not match")
    mask = torch.from_numpy(validation.mask); mask_device = mask.to(device)
    mean, std = training.input_statistics()  # preprocessing statistics come from train.npz only
    model = build_model(model_type, input_mean=mean, input_std=std, mask=training.mask, **model_kwargs_from_config(model_cfg)).to(device)

    X_train, y_train, dates = torch.from_numpy(training.X), torch.from_numpy(training.y), training.dates
    doy_train, doy_val = dataset_day_of_year(training), dataset_day_of_year(validation)
    X_val, y_val = torch.from_numpy(validation.X), torch.from_numpy(validation.y)
    if hasattr(model, "fit_climatology") and model.climatology_order:
        if doy_train is None: raise ValueError("Climatology features need dates in the data files")
        model.cpu().fit_climatology(X_train, doy_train).to(device)  # from train.npz only, before validation is appended
    if config.get("train_on_validation", False):
        X_train = torch.cat([X_train, X_val]); y_train = torch.cat([y_train, y_val])
        dates = None if dates is None or validation.dates is None else np.concatenate([dates, validation.dates])
        doy_train = None if doy_train is None or doy_val is None else torch.cat([doy_train, doy_val])
    weights = recency_weights(dates, config.get("recency_halflife_years"))
    if config.get("ridge_skip_lambda") is not None and hasattr(model, "fit_linear_skip"):
        model.cpu().fit_linear_skip(X_train, y_train, float(config["ridge_skip_lambda"]), doy=doy_train, weights=weights,
                                    freeze=bool(config.get("freeze_skip", False))).to(device)
        if verbose: print(f"Ridge-initialized skip: validation mean RMSE {float(rmse(predict_array(model, X_val, device, doy_val), y_val, mask)):.4f} C")

    base_lr = float(config.get("learning_rate", 1e-3)); epochs = int(config.get("epochs", 10))
    steps_per_epoch = math.ceil(len(X_train) / batch_size); total_steps = epochs * steps_per_epoch
    warmup_steps = int(float(config.get("warmup_epochs", 0)) * steps_per_epoch)
    schedule = config.get("lr_schedule", "constant"); grad_clip = float(config.get("grad_clip", 0) or 0)
    optimizer_name = config.get("optimizer", "adam")
    optimizer_cls = torch.optim.AdamW if optimizer_name == "adamw" else torch.optim.Adam
    optimizer = optimizer_cls([p for p in model.parameters() if p.requires_grad], lr=base_lr, weight_decay=float(config.get("weight_decay", 0.0)))
    ema_decay = float(config.get("ema_decay", 0) or 0); ema_model = copy.deepcopy(model) if ema_decay else None
    patience = int(config.get("early_stopping_patience", epochs)); fixed_epochs = config.get("train_on_validation", False)

    history = []; best_score = float("inf"); best_epoch = 0; best_state = None; step = 0; start = time.time()
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(1, epochs + 1):
        model.train(); total_squared_error = 0.0; total_values = 0
        order = torch.randperm(len(X_train), generator=generator)
        for batch_start in range(0, len(order), batch_size):
            index = order[batch_start:batch_start + batch_size]
            x, y = X_train[index].to(device), y_train[index].to(device)
            doy = None if doy_train is None else doy_train[index].to(device)
            for group in optimizer.param_groups: group["lr"] = lr_at(step, total_steps, warmup_steps, base_lr, schedule)
            optimizer.zero_grad(); prediction = run_model(model, x, doy)
            error = (prediction[:, :, mask_device] - y[:, :, mask_device]) ** 2
            loss = error.mean() if weights is None else (error.mean(dim=(1, 2)) * weights[index].to(device)).mean()
            loss.backward()
            if grad_clip: torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step(); step += 1
            if ema_model is not None:
                with torch.no_grad():
                    for ema_p, p in zip(ema_model.parameters(), model.parameters()): ema_p.lerp_(p, 1 - ema_decay)
            total_squared_error += float(error.detach().sum().cpu()); total_values += error.numel()
        train_rmse = (total_squared_error / total_values) ** 0.5
        scored_model = ema_model if ema_model is not None else model
        validation_score = float(rmse(predict_array(scored_model, X_val, device, doy_val), y_val, mask))
        history.append({"epoch": epoch, "training_rmse_c": train_rmse, "validation_mean_rmse_c": validation_score})
        if verbose: print(f"Epoch {epoch:02d}: training RMSE {train_rmse:.4f} C; validation mean RMSE {validation_score:.4f} C ({time.time() - start:.0f}s)", flush=True)
        if fixed_epochs or validation_score < best_score:
            best_score, best_epoch = validation_score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in scored_model.state_dict().items()}
        if epoch_callback is not None: epoch_callback(epoch, validation_score)
        if not fixed_epochs and epoch - best_epoch >= patience:
            if verbose: print(f"Early stopping: no improvement for {patience} epochs")
            break
    scored_model.load_state_dict(best_state)
    return {"model": scored_model, "state_dict": best_state, "history": history, "best_score": best_score, "best_epoch": best_epoch,
            "input_mean": mean, "input_std": std, "device": str(device), "seconds": time.time() - start}

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--seed", type=int); parser.add_argument("--output-dir"); parser.add_argument("--epochs", type=int)
    parser.add_argument("--train-on-validation", action="store_true", help="refit on train + validation for exactly --epochs epochs")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as stream: config = yaml.safe_load(stream)
    if args.seed is not None: config["seed"] = args.seed
    if args.output_dir: config["output_dir"] = args.output_dir
    if args.epochs: config["epochs"] = args.epochs
    if args.train_on_validation:
        if not args.epochs: parser.error("--train-on-validation needs --epochs (use the best epoch from a validation run)")
        config["train_on_validation"] = True
    model_cfg = config["model"]; model_type = model_cfg["type"]
=======
    training_cfg = config.get("training", {})
    batch_size = int(config.get("batch_size", training_cfg.get("batch_size", 64))); device = choose_device(config.get("device", "auto"))
    validation = SSTDataset(config["data"]["validation_file"])
    validation_loader = DataLoader(validation, batch_size=batch_size, shuffle=False)
    mask = torch.from_numpy(validation.mask)
>>>>>>> e1a4e434ec040a70b84129b4f01b7878a8bab0af
    output_dir = Path(config.get("output_dir", f"outputs/{model_type}")); output_dir.mkdir(parents=True, exist_ok=True)

    if model_type == "persistence":
        set_seed(int(config.get("seed", 444))); device = choose_device(config.get("device", "auto"))
        validation = SSTDataset(config["data"]["validation_file"])
        validation_loader = DataLoader(validation, batch_size=int(config.get("batch_size", 64)), shuffle=False)
        model = build_model("persistence").to(device)
        score = evaluate(model, validation_loader, torch.from_numpy(validation.mask), device)
        metrics = {"model": model_type, "validation_mean_rmse_c": score}
    else:
<<<<<<< HEAD
        result = fit(config); score = result["best_score"]; checkpoint_path = output_dir / "best_model.pt"
        torch.save({"model_type": model_type, "model_config": model_cfg, "input_mean": result["input_mean"], "input_std": result["input_std"],
                    "model_state_dict": result["state_dict"], "validation_mean_rmse_c": score, "best_epoch": result["best_epoch"]}, checkpoint_path)
        (output_dir / "history.json").write_text(json.dumps(result["history"], indent=2) + "\n", encoding="utf-8")
        metrics = {"model": model_type, "device": result["device"], "epochs": len(result["history"]), "best_epoch": result["best_epoch"],
                   "input_mean_c": result["input_mean"], "input_std_c": result["input_std"], "best_validation_mean_rmse_c": score,
                   "train_on_validation": bool(config.get("train_on_validation", False)), "checkpoint": str(checkpoint_path)}
=======
        training = SSTDataset(config["data"]["train_file"])
        if not np.array_equal(training.mask, validation.mask): raise ValueError("Training and validation masks do not match")
        mean, std = training.input_statistics()
        model = build_model(
            model_type,
            hidden_channels=int(model_cfg.get("hidden_channels", 32)),
            kernel_size=int(model_cfg.get("kernel_size", 3)),
            dilations=model_cfg.get("dilations", (1, 2, 4)),
            grid_shape=model_cfg.get("grid_shape", (12, 14)),
            input_mean=mean,
            input_std=std,
        ).to(device)
        training_loader = DataLoader(training, batch_size=batch_size, shuffle=True, num_workers=int(config.get("num_workers", 0)))
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(config.get("learning_rate", training_cfg.get("learning_rate", 1e-3))),
            weight_decay=float(config.get("weight_decay", training_cfg.get("weight_decay", 0.0))),
        )
        epochs = int(config.get("epochs", training_cfg.get("epochs", 10))); history = []; best_score = float("inf"); checkpoint_path = output_dir / "best_model.pt"
        for epoch in range(1, epochs + 1):
            model.train(); total_squared_error = 0.0; total_values = 0; mask_device = mask.to(device)
            for x, y in training_loader:
                x, y = x.to(device), y.to(device); optimizer.zero_grad(); prediction = model(x)
                error = (prediction[:, :, mask_device] - y[:, :, mask_device]) ** 2
                loss = error.mean(); loss.backward(); optimizer.step()
                total_squared_error += float(error.detach().sum().cpu()); total_values += error.numel()
            train_rmse = (total_squared_error / total_values) ** 0.5
            validation_score = evaluate(model, validation_loader, mask, device)
            history.append({"epoch": epoch, "training_rmse_c": train_rmse, "validation_mean_rmse_c": validation_score})
            print(f"Epoch {epoch:02d}: training RMSE {train_rmse:.4f} C; validation mean RMSE {validation_score:.4f} C")
            if validation_score < best_score:
                best_score = validation_score
                torch.save({"model_type": model_type, "model_config": model_cfg, "input_mean": mean, "input_std": std, "model_state_dict": model.state_dict(), "validation_mean_rmse_c": best_score}, checkpoint_path)
        (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        score = best_score
        metrics = {"model": model_type, "device": str(device), "epochs": epochs, "input_mean_c": mean, "input_std_c": std, "best_validation_mean_rmse_c": score, "checkpoint": str(checkpoint_path)}
>>>>>>> e1a4e434ec040a70b84129b4f01b7878a8bab0af
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Validation mean RMSE: {score:.4f} C"); print(f"Saved results to {output_dir}")

if __name__ == "__main__": main()

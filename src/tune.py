"""Hyperparameter search for the xLSTM forecaster with Optuna (TPE sampler + median pruning).

Run several workers against the same study to use all CPU cores, e.g.
    python -m src.tune --config configs/xlstm.yaml --trials 30 --threads 3   (in 4 terminals)
then write the best trial back to a config with
    python -m src.tune --config configs/xlstm.yaml --export configs/xlstm_tuned.yaml
"""
import argparse, copy, json
from pathlib import Path
import optuna, yaml
from src.train import fit

def suggest(trial, base):
    """Sample one configuration. Architecture choices follow the xLSTM paper's design space."""
    config = copy.deepcopy(base); model = config["model"]
    model["embedding_dim"] = trial.suggest_categorical("embedding_dim", [32, 64, 128])
    model["num_blocks"] = trial.suggest_int("num_blocks", 1, 4)
    # mLSTM:sLSTM ratio: none = xLSTM[1:0], middle = one sLSTM block, alternate = xLSTM[1:1], all = xLSTM[0:1]
    model["slstm_layout"] = trial.suggest_categorical("slstm_layout", ["none", "middle", "alternate", "all"])
    model["num_heads"] = trial.suggest_categorical("num_heads", [2, 4])
    model["mlstm_proj_factor"] = trial.suggest_categorical("mlstm_proj_factor", [1.0, 2.0])
    model["conv_kernel"] = trial.suggest_categorical("conv_kernel", [2, 4])
    model["forget_gate"] = trial.suggest_categorical("forget_gate", ["sigmoid", "exp"])
    model["dropout"] = trial.suggest_float("dropout", 0.0, 0.4)
    model["input_dropout"] = trial.suggest_float("input_dropout", 0.0, 0.3)
    model["readout"] = trial.suggest_categorical("readout", ["last", "last_mean"])
    model["climatology_order"] = trial.suggest_categorical("climatology_order", [0, 2, 3, 4])
    if model.get("token_mode", "map") == "map":
        model["encoder"] = trial.suggest_categorical("encoder", ["linear", "conv"])
        if model["encoder"] == "conv": model["encoder_channels"] = trial.suggest_categorical("encoder_channels", [4, 8])
    else:
        model["spatial_blocks"] = trial.suggest_int("spatial_blocks", 0, 2)
    config["learning_rate"] = trial.suggest_float("learning_rate", 3e-5, 1e-3, log=True)
    config["weight_decay"] = trial.suggest_float("weight_decay", 1e-4, 0.1, log=True)
    config["batch_size"] = trial.suggest_categorical("batch_size", [64, 128, 256])
    config["ema_decay"] = trial.suggest_categorical("ema_decay", [0.0, 0.995, 0.998, 0.999])
    config["grad_clip"] = trial.suggest_categorical("grad_clip", [0.5, 1.0])
    halflife = trial.suggest_categorical("recency_halflife_years", [0, 2, 4, 8])
    config["recency_halflife_years"] = halflife or None
    config["ridge_skip_lambda"] = trial.suggest_float("ridge_skip_lambda", 30.0, 3000.0, log=True)
    config["freeze_skip"] = trial.suggest_categorical("freeze_skip", [True, False])
    return config

def objective(trial, base, threads):
    config = suggest(trial, base); config["num_threads"] = threads
    def report(epoch, score):
        trial.report(score, epoch)
        if trial.should_prune(): raise optuna.TrialPruned()
    result = fit(config, verbose=False, epoch_callback=report)
    trial.set_user_attr("best_epoch", result["best_epoch"]); trial.set_user_attr("seconds", round(result["seconds"]))
    return result["best_score"]

def export(study, base, path):
    best = study.best_trial
    config = suggest(optuna.trial.FixedTrial(best.params), base)
    config["output_dir"] = str(Path(base.get("output_dir", "outputs/xlstm")).with_name("xlstm_tuned"))
    Path(path).write_text(f"# Exported from Optuna study '{study.study_name}', trial {best.number}: validation mean RMSE {best.value:.5f} C "
                          f"(best epoch {best.user_attrs.get('best_epoch')})\n" + yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(f"Best trial {best.number}: {best.value:.5f} C -> {path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/xlstm.yaml"); parser.add_argument("--study", default="xlstm")
    parser.add_argument("--storage", default="sqlite:///outputs/xlstm_tuning/study.db")
    parser.add_argument("--trials", type=int, default=20); parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--export", help="write the best configuration to this YAML file and exit")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as stream: base = yaml.safe_load(stream)
    Path("outputs/xlstm_tuning").mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(study_name=args.study, storage=args.storage, direction="minimize", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(n_startup_trials=12, multivariate=True, constant_liar=True),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=3))
    if args.export: export(study, base, args.export); return
    study.optimize(lambda trial: objective(trial, base, args.threads), n_trials=args.trials, catch=(RuntimeError, ValueError))
    complete = [t for t in study.trials if t.value is not None]
    print(json.dumps({"best_value": study.best_value, "best_params": study.best_params, "completed_trials": len(complete)}, indent=2))

if __name__ == "__main__": main()

# Experiment 

Persistence baseline: 0.3075 C

# Git Commit 

ebb5a7a

# Configuration

data:
  train_file: data/train.npz
  validation_file: data/validation.npz

model:
  type: persistence

output_dir: outputs/baseline
batch_size: 64
device: cpu
seed: 444

# Data 

Official train.npz and validation.npz files provided by the competition; data not redistributed

# Metric

Validation mean RMSE

# Runtime

~10 seconds; Windows 11, Python 3.12, CPU-only.

# Result 

Validation Mean RMSE: 0.30749401450157166

# Conclusion 

The persistence baseline establishes a reference performance level for the forecasting task by predicting future sea surface temperatures using the most recent observed temperature. Future models will be evaluated against this baseline to determine whether more complex approaches provide meaningful improvements in validation RMSE.


---

# Experiment: xLSTM (src/xlstm.py)

## Model

xLSTM forecaster following Beck et al. (2024): each daily map is one token; a residual stack of
mLSTM blocks (pre up-projection, matrix memory, parallel stabilized form, causal conv, head-wise
GroupNorm, learnable skip, Swish gate) and sLSTM blocks (post up-projection, exponential input gate
with stabilizer state, block-diagonal recurrent memory mixing, gated GeLU MLP) runs over the 14 days.
Output = persistence + cumulative daily corrections from (a) the xLSTM head and (b) a linear skip over the
whole window, initialized in closed form by ridge regression on train.npz. Inputs include a per-cell
seasonal climatology (annual harmonics fitted on train.npz only). Training: AdamW, warmup + cosine,
grad clipping, weight EMA, recency weighting (half-life 4 years), early stopping on validation.

## Tuning

Optuna TPE + median pruning, 88 trials (67 complete, 21 pruned), 4 CPU workers, ~1.5 h
(`python -m src.tune`). Search: depth, width, mLSTM:sLSTM layout, heads, projection factor, conv kernel,
sigmoid/exp forget gate, dropout, encoder, readout, climatology order, LR, weight decay, batch size, EMA,
grad clip, recency half-life, ridge lambda, frozen/trainable skip. Most important: ridge lambda, input
dropout, dropout. Best config: `configs/xlstm_tuned.yaml` (xLSTM[1:1], 3 blocks, d=32).

## Results (validation mean RMSE, C)

| Model | Score |
| :--- | :---: |
| Persistence | 0.30749 |
| Previous LSTM / small CNN | 0.30754 / 0.30032 |
| Ridge skip alone (no climatology) | 0.2740 |
| Ridge skip + climatology (xLSTM path at zero) | 0.2697 |
| Tuned xLSTM, 5 seeds (individual) | 0.26880 - 0.26952 |
| **Tuned xLSTM, 5-seed ensemble** | **0.26894** (leads 0.1503 / 0.2787 / 0.3778) |

## Notes

- Most of the gain comes from the full-map linear path and seasonal climatology; the nonlinear xLSTM residual
  adds ~0.0008 C on top. Unconstrained xLSTM variants overfit within 2-5 epochs.
- `token_mode: cell` (per-cell temporal xLSTM + Vision-LSTM spatial mixer) scored 0.2695 but is ~8x slower on CPU.
- Hyperparameters were selected on validation, so 0.26894 is optimistic for test.
- Submission: each seed refit on train + validation for 4 epochs (normalization and climatology still from
  train only), ensembled -> `outputs/xlstm_submission.csv`.

## Reproduce

    python -m src.tune --config configs/xlstm.yaml --trials 22 --threads 3     # x4 workers
    python -m src.tune --config configs/xlstm.yaml --export configs/xlstm_tuned.yaml
    python -m src.train --config configs/xlstm_tuned.yaml --seed 1 --output-dir outputs/xlstm_tuned/seed_1   # seeds 1-5
    python -m src.train --config configs/xlstm_tuned.yaml --seed 1 --epochs 4 --train-on-validation --output-dir outputs/xlstm_final/seed_1
    python -m src.predict --checkpoint outputs/xlstm_final/seed_*/best_model.pt --output outputs/xlstm_test_predictions.npz
    python submission/make_submission.py --predictions outputs/xlstm_test_predictions.npz --output outputs/xlstm_submission.csv

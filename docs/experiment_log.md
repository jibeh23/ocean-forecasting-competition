# Experiment: Persistence baseline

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

---

# Experiment: GRU (RNN)

# Git Commit

4bfd92ad2e70c5734253f746df5a32c61b0c00bf

# Configuration

data:
  train_file: data/train.npz
  validation_file: data/validation.npz

model:
  type: gru
  hidden_channels: 128

output_dir: outputs/gru
batch_size: 64
epochs: 10
learning_rate: 0.001
weight_decay: 0.00001
num_workers: 0
device: auto
seed: 444

# Data

Official train.npz and validation.npz files provided by the competition; data not redistributed.

# Metric

Validation mean RMSE

# Runtime

Not recorded; trained on CPU.

# Result


Validation Mean RMSE: 0.2938

# Conclusion

The GRU improved the best validation mean RMSE by about 4.46% relative to the persistence baseline (0.307494 °C). The best score occurred at epoch 2; validation RMSE did not improve monotonically over the full 10 epochs, so the saved best checkpoint should be used rather than the final epoch.


# Experiment: TCN

# Git Commit 

a31ffdbf33a2b1a6fa4a3533f22e24fb56f1b1d4

# Configuration

data:
  train_file: data/train.npz
  validation_file: data/validation.npz

model:
  type: tcn
  grid_shape: [12, 14]
  hidden_channels: 32
  kernel_size: 3
  dilations: [1, 2, 4, 8]


training:
  epochs: 40
  learning_rate: 0.0001
  batch_size: 32

output_dir: outputs/tcn
# Data 

Official train.npz and validation.npz files provided by the competition; data not redistributed

# Metric

Validation mean RMSE

# Runtime

~10 seconds; Windows 11, Python 3.12, CPU-only.

# Result 

Validation Mean RMSE: 0.2787

# Conclusion 
Using the TCN model I was able to get mediocre valuse up until I switched to a correction Map approach where I was then able to get under 2.9 RMSE which is much better than the 3.3 persistance and the 3.2 direct map approach. I was then able to create a better RMSE by making a larger dialtion  from [1, 2, 4] to [1, 2, 4, 8]. Then messing with the learning rate from .001 to .0001. which I was worried about over fitting but there were no signs of over fitting. batch size and kernal size I thought would help the model but only made it worse  just messing with the dialation and learning rate I was able to get a RMSE of .2787

---

# Experiment: iTransformer (src/itransformer.py)

# Git Commit 

e67d0da

# Configuration

data:
  train_file: data/train.npz
  validation_file: data/validation.npz

model:
  type: itransformer
  d_model: 128
  n_heads: 8
  e_layers: 2
  d_ff: 256
  dropout: 0.1
  activation: gelu
  use_norm: true
  ocean_only: true
  cell_embedding: true
  date_tokens: true

output_dir: outputs/itransformer
batch_size: 64
epochs: 30
optimizer: adamw
learning_rate: 0.0005
weight_decay: 0.01
warmup_epochs: 1
lr_schedule: cosine
grad_clip: 1.0
early_stopping_patience: 5
ema_decay: 0.998
device: auto
seed: 444

# Data 

Official train.npz and validation.npz files provided by the competition; data not redistributed

# Metric

Validation mean RMSE

# Runtime

[FILL IN: total minutes and best epoch from outputs/itransformer/metrics.json]; Windows 11, Python 3.12, CPU-only.

# Result 

Validation Mean RMSE: [FILL IN: best_validation_mean_rmse_c from outputs/itransformer/metrics.json]

# Conclusion 

The iTransformer (https://arxiv.org/abs/2310.06625) flips the usual Transformer: instead of treating each day as a token, each ocean grid cell's full 14-day history is embedded as one token, and attention runs across cells so the model can learn which parts of the grid inform each other. To fit the competition I dropped land cells as tokens (they are not scored and are returned as persistence), added the day of year of the input days as two extra covariate tokens so the model knows the season, and added a learned per-cell embedding so each token knows which cell it came from. Like the TCN, the big design choice was predicting a correction map on top of persistence instead of the raw map: the output layer starts at zero, so the untrained model is exactly persistence (0.3075) and training only has to learn the change. Each cell is normalized by its own 14-day mean and standard deviation before embedding (the Non-stationary Transformer normalization from the paper). [FILL IN: how the score compares with persistence 0.3075, TCN 0.2787 and xLSTM 0.2688, whether training and validation RMSE suggested overfitting, and any settings you changed, e.g. d_model, e_layers, learning rate or dropout, and what each did.]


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

Official train.npz and validation.npz files provided by the competition; data not redistributed.

# Metric

Validation mean RMSE

# Runtime

~10 seconds; Windows 11, Python 3.12, CPU-only.

# Result

Validation Mean RMSE: 0.30749401450157166

# Conclusion

The persistence baseline establishes a reference performance level for the forecasting task by predicting future sea surface temperatures using the most recent observed temperature. Future models will be evaluated against this baseline to determine whether more complex approaches provide meaningful improvements in validation RMSE.

# Experiment: GRU (RNN)

# Git Commit

Exact run commit not recorded; results were recovered from the saved run artifacts.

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

Best validation mean RMSE: 0.29378241300582886 °C (epoch 2).
Final validation mean RMSE: 0.298185795545578 °C (epoch 10).

# Conclusion

The GRU improved the best validation mean RMSE by about 4.46% relative to the persistence baseline (0.307494 °C). The best score occurred at epoch 2; validation RMSE did not improve monotonically over the full 10 epochs, so the saved best checkpoint should be used rather than the final epoch.
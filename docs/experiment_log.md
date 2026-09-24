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


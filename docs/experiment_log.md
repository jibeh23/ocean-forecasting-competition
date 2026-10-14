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


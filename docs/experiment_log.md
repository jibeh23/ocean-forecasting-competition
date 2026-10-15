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


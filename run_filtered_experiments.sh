
#!/bin/bash

# Stop if a command fails, and preserve errors through pipelines.
set -e
set -o pipefail

echo "Starting filtered sEMG sampling-rate experiments..."

# 1. 1000 Hz
echo "========================================"
echo "Running experiment: 1000 Hz"
echo "========================================"

python -m emg2qwerty.train \
  user=single_user \
  trainer.accelerator=gpu \
  trainer.devices=1 \
  downsample.method=filtered \
  downsample.factor=2 \
  logspec.n_fft=32 \
  logspec.hop_length=8 \
  module.in_features=272 \
  2>&1 | tee GRUFiltered1kHz.txt

# 2. 500 Hz
echo "========================================"
echo "Running experiment: 500 Hz"
echo "========================================"

python -m emg2qwerty.train \
  user=single_user \
  trainer.accelerator=gpu \
  trainer.devices=1 \
  downsample.method=filtered \
  downsample.factor=4 \
  logspec.n_fft=16 \
  logspec.hop_length=4 \
  module.in_features=144 \
  2>&1 | tee GRUFiltered500Hz.txt

# 3. 250 Hz
echo "========================================"
echo "Running experiment: 250 Hz"
echo "========================================"

python -m emg2qwerty.train \
  user=single_user \
  trainer.accelerator=gpu \
  trainer.devices=1 \
  downsample.method=filtered \
  downsample.factor=8 \
  logspec.n_fft=8 \
  logspec.hop_length=2 \
  module.in_features=80 \
  2>&1 | tee GRUFiltered250Hz.txt

# 4. 125 Hz
echo "========================================"
echo "Running experiment: 125 Hz"
echo "========================================"

python -m emg2qwerty.train \
  user=single_user \
  trainer.accelerator=gpu \
  trainer.devices=1 \
  downsample.method=filtered \
  downsample.factor=16 \
  logspec.n_fft=4 \
  logspec.hop_length=1 \
  module.in_features=48 \
  2>&1 | tee GRUFiltered125Hz.txt

echo "========================================"
echo "All experiments completed successfully!"
echo "========================================"


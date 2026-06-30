# Quick Start Guide

This guide gets you from zero to running the demo in under 5 minutes (assuming datasets are already downloaded).

## Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA 12.1+ (recommended, CPU also works but slow)
- ~5 GB disk space for datasets

## Step 1: Environment Setup

```bash
cd /home/fortwolf/projects/img_proj
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Step 2: Check GPU

```bash
.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Step 3: Download Data (if not already done)

```bash
.venv/bin/python datasets/download_gtsrb.py
.venv/bin/python datasets/download_gtsdb.py
```

## Step 4: Prepare Data

```bash
.venv/bin/python datasets/prepare_classification_data.py
.venv/bin/python datasets/prepare_detection_data.py
.venv/bin/python datasets/build_corruption_benchmark.py
```

## Step 5: Train Models (or skip if checkpoints exist)

```bash
bash scripts/train_symbol_expert.sh      # ~15 min
bash scripts/train_specialist_expert.sh  # ~10 min
bash scripts/train_detector.sh           # ~5 min
bash scripts/train_fusion.sh             # ~5 min
bash scripts/calibrate.sh               # ~1 min
```

## Step 6: Launch Demo

```bash
bash scripts/launch_ui.sh
```

Open browser at http://localhost:8501

## Step 7: Run Evaluation (optional)

```bash
bash scripts/evaluate_all.sh
```

Results saved to `outputs/tables/` and `outputs/figures/`.

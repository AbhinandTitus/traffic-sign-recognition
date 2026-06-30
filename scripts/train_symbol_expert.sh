#!/bin/bash
# Train Symbol Expert (EfficientNet-B0 on GTSRB)
set -e
PYTHON=/home/fortwolf/projects/img_proj/.venv/bin/python
cd /home/fortwolf/projects/img_proj
echo "Training Symbol Expert..."
$PYTHON src/experts/symbol_expert/train.py
echo "Done."

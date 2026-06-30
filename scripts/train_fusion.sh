#!/bin/bash
# Train all fusion variants
set -e
PYTHON=/home/fortwolf/projects/img_proj/.venv/bin/python
cd /home/fortwolf/projects/img_proj
echo "Extracting fusion features..."
$PYTHON src/fusion/extract_features.py
echo "Training fusion variants..."
$PYTHON src/fusion/train.py
echo "Done."

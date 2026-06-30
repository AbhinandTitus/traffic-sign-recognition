#!/bin/bash
# Train Specialist Expert (Speed-limit specialist)
set -e
PYTHON=/home/fortwolf/projects/img_proj/.venv/bin/python
cd /home/fortwolf/projects/img_proj
echo "Training Specialist Expert..."
$PYTHON src/experts/specialist_expert/train.py
echo "Done."

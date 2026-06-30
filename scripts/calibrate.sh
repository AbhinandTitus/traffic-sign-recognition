#!/bin/bash
# Run temperature scaling calibration
set -e
PYTHON=/home/fortwolf/projects/img_proj/.venv/bin/python
cd /home/fortwolf/projects/img_proj
echo "Running calibration..."
$PYTHON src/calibration/temperature_scaling.py
echo "Done."

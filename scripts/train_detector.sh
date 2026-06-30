#!/bin/bash
# Train YOLOv8n detector on GTSDB
set -e
PYTHON=/home/fortwolf/projects/img_proj/.venv/bin/python
cd /home/fortwolf/projects/img_proj
echo "Training YOLOv8 detector..."
$PYTHON src/detector/detect.py
echo "Done."

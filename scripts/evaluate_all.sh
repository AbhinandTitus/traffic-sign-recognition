#!/bin/bash
# Run full evaluation suite
set -e
PYTHON=/home/fortwolf/projects/img_proj/.venv/bin/python
cd /home/fortwolf/projects/img_proj
echo "Running full evaluation..."
$PYTHON src/evaluation/evaluate.py
echo "Done."

PYTHON := /home/fortwolf/projects/img_proj/.venv/bin/python
PIP := /home/fortwolf/projects/img_proj/.venv/bin/pip
STREAMLIT := /home/fortwolf/projects/img_proj/.venv/bin/streamlit

.PHONY: all setup download_data prepare_data train_detector train_symbol_expert train_specialist_expert train_fusion calibrate evaluate ui clean

all: setup download_data prepare_data train_detector train_symbol_expert train_specialist_expert train_fusion calibrate evaluate

setup:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

download_data:
	$(PYTHON) datasets/download_gtsrb.py
	$(PYTHON) datasets/download_gtsdb.py

prepare_data:
	$(PYTHON) datasets/prepare_classification_data.py
	$(PYTHON) datasets/prepare_detection_data.py
	$(PYTHON) datasets/build_corruption_benchmark.py

train_detector:
	bash scripts/train_detector.sh

train_symbol_expert:
	bash scripts/train_symbol_expert.sh

train_specialist_expert:
	bash scripts/train_specialist_expert.sh

train_fusion:
	bash scripts/train_fusion.sh

calibrate:
	bash scripts/calibrate.sh

evaluate:
	bash scripts/evaluate_all.sh

ui:
	bash scripts/launch_ui.sh

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} +

help:
	@echo "Available commands:"
	@echo "  make setup              - Set up virtual environment and install dependencies"
	@echo "  make download_data      - Download GTSRB and GTSDB datasets"
	@echo "  make prepare_data       - Prepare and preprocess datasets"
	@echo "  make train_detector     - Train YOLOv8 detector on GTSDB"
	@echo "  make train_symbol_expert - Train main EfficientNet-B0 expert"
	@echo "  make train_specialist_expert - Train specialist speed-limit expert"
	@echo "  make train_fusion       - Train all fusion variants"
	@echo "  make calibrate          - Run temperature scaling calibration"
	@echo "  make evaluate           - Run full evaluation suite"
	@echo "  make ui                 - Launch Streamlit demo UI"

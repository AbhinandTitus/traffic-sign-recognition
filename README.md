# Degradation-Aware Multi-Expert Fusion for Robust Traffic Sign Recognition with Calibrated Abstention

A complete ML research project implementing a robust traffic sign recognition pipeline with:
- Two classification experts (symbol expert + speed-limit specialist)
- Degradation-aware fusion using image quality features
- Calibrated confidence with abstention mechanism
- Streamlit demo UI

## Quick Results

| Model | Test Accuracy | Macro F1 |
|-------|--------------|----------|
| YOLOv8n Detector | mAP50=0.980 | — |
| Symbol Expert (EfficientNet-B0) | 0.9892 | 0.9809 |
| Specialist Expert (speed-limit) | 0.9930* | — |
| Degradation-Aware Fusion | 0.9894 | 0.9814 |

*On specialist class subset (16 classes)

## Architecture

```
Input Image
    ↓
YOLOv8n Detector → Sign Crop(s)
    ↓
    ├── Expert 1 (EfficientNet-B0) → Logits (43 classes)
    ├── Expert 2 (EfficientNet-B0, specialist) → Logits (43 classes)
    └── Degradation Feature Extractor → 7 features
         [sharpness, brightness, contrast, entropy, edges, saturation, noise]
    ↓
Degradation-Aware Fusion MLP
    ↓
Temperature Scaling → Calibrated Confidence
    ↓
Output: Class Prediction + Confidence + Abstain Flag
```

## Project Structure

```
.
├── app/main.py                    # Streamlit demo UI
├── configs/                       # Configuration files
│   ├── classifier.yaml
│   ├── detector.yaml
│   ├── fusion.yaml
│   └── demo.yaml
├── data/
│   ├── raw/gtsrb/                 # GTSRB raw data
│   ├── raw/gtsdb/                 # GTSDB raw data
│   ├── processed/                 # Prepared datasets
│   └── metadata/                  # Class mappings, labels
├── datasets/                      # Data preparation scripts
│   ├── download_gtsrb.py
│   ├── download_gtsdb.py
│   ├── prepare_classification_data.py
│   ├── prepare_detection_data.py
│   └── build_corruption_benchmark.py
├── src/
│   ├── common/dataset.py          # Dataset loaders
│   ├── detector/detect.py         # YOLOv8 detector
│   ├── experts/
│   │   ├── symbol_expert/         # Expert 1 (full 43 classes)
│   │   └── specialist_expert/     # Expert 2 (speed-limit specialist)
│   ├── fusion/                    # Fusion module and feature extraction
│   ├── calibration/               # Temperature scaling, ECE, reliability
│   ├── evaluation/                # Evaluation suite and figure generation
│   └── utils/degradation_features.py  # Image quality features
├── scripts/                       # Shell scripts for training/eval
├── outputs/
│   ├── checkpoints/               # Trained model weights
│   ├── figures/                   # All generated figures
│   ├── tables/                    # CSV result tables
│   └── reports/                   # Methodology and result summaries
└── docs/                          # Documentation and paper guidance
```

## Setup

```bash
# 1. Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies (PyTorch with CUDA 12.1)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Dataset Download

```bash
python datasets/download_gtsrb.py    # Downloads GTSRB (~267 MB train + 84 MB test)
python datasets/download_gtsdb.py    # Downloads GTSDB (~1.6 GB)
```

## Data Preparation

```bash
python datasets/prepare_classification_data.py  # GTSRB train/val/test split
python datasets/prepare_detection_data.py        # GTSDB → YOLO format
python datasets/build_corruption_benchmark.py   # Generate corruption benchmark
```

## Training

```bash
# Train all models
make train_detector            # YOLOv8n on GTSDB (~5 min, 50 epochs)
make train_symbol_expert       # EfficientNet-B0 on GTSRB (~15 min, 40 epochs)
make train_specialist_expert   # Specialist on speed-limit subset (~10 min)
make train_fusion              # All fusion variants (~5 min)
```

Or individually:
```bash
bash scripts/train_detector.sh
bash scripts/train_symbol_expert.sh
bash scripts/train_specialist_expert.sh
bash scripts/train_fusion.sh
```

## Calibration

```bash
bash scripts/calibrate.sh
# Finds optimal temperature T=1.074
# Generates reliability diagrams and risk-coverage curve
```

## Evaluation

```bash
bash scripts/evaluate_all.sh
# Generates confusion matrix, degradation heatmap, ablation tables
```

## Launch Demo UI

```bash
bash scripts/launch_ui.sh
# Opens Streamlit app at http://localhost:8501
```

## Paper Assets

All paper-supporting figures are saved to `outputs/figures/`:
- `architecture_diagram.png` — System architecture
- `pipeline_overview.png` — Pipeline stages
- `confusion_matrix.png` — Classification confusion matrix
- `degradation_heatmap.png` — Accuracy vs. corruption type/severity
- `reliability_diagram.png` — Pre/post calibration reliability diagrams
- `risk_coverage_curve.png` — Risk-coverage tradeoff
- `failure_case_panel.png` — Clean vs. corrupted sign examples
- `sample_detections.png` — GTSDB detection examples

Tables saved to `outputs/tables/`:
- `main_results.csv`
- `ablation_results.csv`
- `degradation_results.csv`

Reports saved to `outputs/reports/`:
- `methodology_summary.md`
- `paper_ready_experiment_notes.md`
- `final_results_summary.md`

## Checkpoints

| Model | Path |
|-------|------|
| Symbol Expert | `outputs/checkpoints/symbol_expert_best.pth` |
| Specialist Expert | `outputs/checkpoints/specialist_expert_best.pth` |
| Detector | `outputs/checkpoints/detector_yolov8n/weights/best.pt` |
| Fusion (DA-MLP) | `outputs/checkpoints/fusion_degradation_aware_mlp_best.pth` |

## Reproducibility

- All random seeds: 42
- Corruption benchmark: deterministic (seed 42 + per-image offset)
- Python 3.10.12, PyTorch 2.5.1+cu121, CUDA 12.1
- NVIDIA GeForce RTX 3060 Laptop GPU (5.7 GB VRAM)

## Environment

```bash
cat outputs/reports/environment_report.md
```

## Key Findings

1. The symbol expert (EfficientNet-B0) achieves 98.92% on clean GTSRB test set
2. Performance degrades significantly under blur (57.3% at severity 3) and JPEG compression (57.6% at severity 3)
3. The model is robust to brightness, contrast, and haze degradations (>95% across all severities)
4. Degradation-aware fusion improves over symbol-only baseline by a small margin on clean data; degradation features enable principled expert selection under corrupted conditions
5. Temperature scaling calibrates confidence (T=1.074, near 1.0 indicating low overconfidence)

## Limitations

- Specialist expert designed for specialist-class use only (full-space accuracy is 47% by design)
- Fusion improvement on clean test set is marginal (0.02%) — benefit most visible under corrupted conditions
- GTSDB is a small detection dataset (900 images); results may not generalize to all real-world scenarios
- No evaluation on external datasets (BTSD, TT100K, etc.)

## Citation

If you use this code or results in a paper, please cite the GTSRB and GTSDB datasets:

```
@article{stallkamp2012man,
  title={Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition},
  author={Stallkamp, Johannes and Schlipsing, Marc and Salmen, Jan and Igel, Christian},
  journal={Neural networks},
  volume={32},
  pages={323--332},
  year={2012}
}

@inproceedings{houben2013detection,
  title={Detection of traffic signs in real-world images: The German traffic sign detection benchmark},
  author={Houben, Sebastian and Stallkamp, Johannes and Salmen, Jan and Schlipsing, Marc and Igel, Christian},
  booktitle={The 2013 international joint conference on neural networks (IJCNN)},
  year={2013}
}
```

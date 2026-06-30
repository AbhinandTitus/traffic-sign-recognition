# Training Guide

## Prerequisites
- Virtual environment activated: `source .venv/bin/activate`
- Data prepared: `make prepare_data`
- GPU recommended (RTX 3060 or better)

## Model Training Order

The models must be trained in this order (each depends on previous):
1. Symbol Expert
2. Specialist Expert
3. Detector (independent)
4. Fusion (depends on 1 and 2)
5. Calibration (depends on 1)

## Symbol Expert (Expert 1)

**Configuration:** `configs/classifier.yaml`

```bash
bash scripts/train_symbol_expert.sh
# or directly:
.venv/bin/python src/experts/symbol_expert/train.py
```

**Key settings:**
- Model: EfficientNet-B0 (pretrained on ImageNet)
- Epochs: 40, Batch: 64, LR: 1e-3 AdamW
- Mixed precision: enabled
- Expected time: ~15 min on RTX 3060
- Expected val acc: ~99.9%, test acc: ~98.9%

**Output:** `outputs/checkpoints/symbol_expert_best.pth`

## Specialist Expert (Expert 2)

```bash
bash scripts/train_specialist_expert.sh
```

**Key settings:**
- Same architecture as Expert 1
- 16 specialist classes: speed limits (0-8) + confusables (9,10,15,16,32,41,42)
- Expected specialist test acc: ~99.3%

**Output:** `outputs/checkpoints/specialist_expert_best.pth`

## YOLOv8 Detector

```bash
bash scripts/train_detector.sh
```

**Key settings:**
- YOLOv8n (nano, ~3M parameters)
- GTSDB: 720 train / 90 val / 90 test
- 50 epochs, batch 16, img_size 640
- No horizontal flip (signs not symmetric)
- Expected mAP50: ~0.98

**Output:** `outputs/checkpoints/detector_yolov8n/weights/best.pt`

## Fusion Module

```bash
bash scripts/train_fusion.sh
# This runs: extract_features.py + train.py
```

**Steps:**
1. Extract expert logits and degradation features for train/val/test
2. Train 5 fusion variants

**Key settings:**
- 30 epochs, batch 256 (fast, features are precomputed)
- Expected time: ~5 min

**Outputs:**
- `outputs/checkpoints/fusion_degradation_aware_mlp_best.pth`
- `outputs/checkpoints/fusion_learned_mlp_best.pth`
- `outputs/tables/ablation_results.csv`

## Calibration

```bash
bash scripts/calibrate.sh
```

**Steps:**
1. Collect predictions on val set
2. Optimize temperature with LBFGS
3. Evaluate pre/post ECE on test set
4. Generate reliability diagrams

**Output:**
- `outputs/figures/reliability_diagram_before/after.png`
- `outputs/figures/risk_coverage_curve.png`
- `outputs/checkpoints/calibration_results.json`

## Memory Tips (RTX 3060 6GB)

- Mixed precision (AMP) is enabled by default
- Classifier batch 64 uses ~2GB VRAM
- Detector batch 16 at 640px uses ~2GB VRAM
- Fusion training is fast (features precomputed, batch 256, ~500MB VRAM)
- If OOM: reduce batch size in scripts

## Resuming Training

Training scripts check for existing checkpoints:
- If `symbol_expert_results.json` exists, training is skipped
- Delete the results JSON to force retrain

## Hyperparameter Search

To experiment with hyperparameters, edit `configs/classifier.yaml` and rerun.
Key hyperparameters to tune:
- `lr`: learning rate (default 1e-3)
- `weight_decay`: regularization (default 0.01)
- `epochs`: training duration (default 40)
- `batch_size`: memory vs. speed tradeoff

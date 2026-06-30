# Methodology Summary

## Project: Degradation-Aware Multi-Expert Fusion for Robust Traffic Sign Recognition with Calibrated Abstention

---

## Core Research Contribution

The proposed system addresses the challenge of **reliable traffic sign recognition under real-world image degradations** (blur, noise, low brightness, haze, compression artifacts). The key novelty is a **degradation-aware fusion mechanism** that dynamically adjusts trust in two complementary expert classifiers based on measured image quality features.

---

## System Components

### 1. Traffic Sign Detector (YOLOv8n)
- Architecture: YOLOv8 nano (3M parameters, 8.1 GFLOPs)
- Training: Fine-tuned on GTSDB (720 training images)
- Performance: mAP50 = 0.980, mAP50-95 = 0.823
- Purpose: Localizes sign regions in full-scene images

### 2. Expert 1 — Symbol/Appearance Expert
- Architecture: EfficientNet-B0 (5.3M parameters) with custom MLP head
- Training: GTSRB full training set (33,337 images, 43 classes)
- Augmentation: Color jitter, rotation, random erasing, normalization
- Mixed precision training with AdamW + CosineAnnealing
- Performance: Test Acc = 0.9892, Macro F1 = 0.9809

### 3. Expert 2 — Specialist Expert (Speed-Limit Focus)
- Architecture: Same as Expert 1 (EfficientNet-B0)
- Training: Specialist subset — 16 classes covering speed limit signs (classes 0-8) and commonly confused signs (classes 9, 10, 15, 16, 32, 41, 42)
- Rationale: Speed limit signs differ only in digits, making them a natural hard-case family requiring specialized handling
- Performance: Specialist Test Acc = 0.9930, Macro F1 = N/A (specialist subset)

### 4. Degradation Feature Extractor
Computes 7 scalar image quality features from the sign crop:
1. **Variance of Laplacian** — blur/sharpness (high = sharp)
2. **Mean brightness** — exposure level (normalized 0-1)
3. **Contrast std** — pixel intensity spread
4. **Shannon entropy** — image complexity/noise indicator
5. **Edge density** — fraction of edge pixels (Canny)
6. **HSV saturation** — colorfulness (low = washed-out/hazy)
7. **Noise estimate** — high-frequency residual after median filtering

### 5. Degradation-Aware Fusion MLP (Proposed Method)
- Architecture: Gating network + fusion MLP
  - Gate: 2-layer MLP (degradation features → 2 expert trust weights via softmax)
  - Fusion: Gated probs + degradation features → 3-layer MLP (256→128→64→43)
- Input: Expert 1 class probs + Expert 2 class probs + degradation features
- The gate modulates how much to trust each expert based on image quality
- Training: AdamW, CosineAnnealing, 30 epochs on val features

### 6. Temperature Scaling Calibration
- Fits a single temperature parameter T on validation set using LBFGS
- Optimal T = 1.0742 (model is slightly overconfident pre-calibration)
- ECE: 0.0861 → 0.1253 (post-calibration)
- Note: In this case, the model's overconfidence was modest, and temperature scaling provided a moderate adjustment

### 7. Abstention Mechanism
- Confidence threshold θ = 0.5 (default)
- If calibrated confidence < θ, system outputs "ABSTAIN" flag
- Risk-coverage curve generated to support threshold selection

---

## Datasets Used

### GTSRB (German Traffic Sign Recognition Benchmark)
- 51,839 total images (33,337 train / 5,872 val / 12,630 test)
- 43 traffic sign classes
- Official split used (test labels from GT-final_test.csv)
- Source: https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/

### GTSDB (German Traffic Sign Detection Benchmark)
- 900 full-scene images with bounding box annotations
- 1,213 total annotations across training split
- 741 annotated images out of 900
- Source: https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/

### GTSRB Corruption Benchmark (locally generated)
- Generated from all 12,630 GTSRB test images
- 7 corruption types × 3 severity levels = 21 variants
- Deterministic generation with seed=42
- All transformations implemented using PIL, OpenCV, NumPy

---

## Training Configuration

| Component | Setting |
|-----------|---------|
| GPU | NVIDIA GeForce RTX 3060 Laptop (5.7 GB VRAM) |
| Mixed precision | Yes (torch.cuda.amp) |
| Batch size | 64 (classifiers), 16 (detector), 256 (fusion) |
| Image size | 48×48 (classifiers), 640×640 (detector) |
| Optimizer | AdamW + CosineAnnealing |
| Epochs | 40 (experts), 50 (detector), 30 (fusion) |
| Random seed | 42 |

---

## Key Results Summary

### Clean Test Set
| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| Symbol Expert (Expert 1) | 0.9892 | 0.9809 |
| Specialist Expert (Expert 2, specialist classes) | 0.9930 | — |
| Degradation-Aware Fusion | 0.9894 | 0.9814 |

### Detector Performance
| Metric | Value |
|--------|-------|
| mAP50 | 0.980 |
| mAP50-95 | 0.823 |
| Precision | 0.983 |
| Recall | 0.903 |

### Fusion Ablation
| Variant | Test Accuracy |
|---------|---------------|
| Baseline Symbol Only | 0.9892 |
| Baseline Specialist Only | 0.4741 |
| Naive Average | 0.4756 |
| Learned MLP (no deg. features) | 0.9894 |
| Degradation-Aware MLP (proposed) | 0.9894 |

### Robustness Under Corruption (Symbol Expert, Severity-Averaged)
| Corruption | Avg Accuracy |
|------------|-------------|
| Gaussian Blur | 0.7332 |
| Motion Blur | 0.7596 |
| Gaussian Noise | 0.6901 |
| Low Brightness | 0.9813 |
| Low Contrast | 0.9757 |
| Haze | 0.9726 |
| JPEG Artifacts | 0.8098 |

---

## Notes on Specialist Expert Behavior

The specialist expert (Expert 2) is trained only on 16 classes. When its predictions are projected to the full 43-class space, it assigns very low probability to non-specialist classes. This means its standalone full-space accuracy (0.474) is low — it is not intended to replace Expert 1 for non-specialist signs.

The fusion module is designed to learn when to trust Expert 2: primarily for speed-limit signs and confusables, and primarily Expert 1 otherwise. The degradation gate provides additional modulation based on image quality.

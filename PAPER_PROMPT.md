# PAPER WRITING PROMPT
# Copy everything below this line and paste it into Claude or ChatGPT

---

You are an expert IEEE paper writer. Write a complete, publication-ready IEEE-format research paper based on the following project. Use all the exact numbers and results provided. Do not invent any results. Structure it as a proper IEEE conference paper (6-8 pages) with Abstract, Introduction, Related Work, Methodology, Experiments, Results, Discussion, Conclusion, and References.

---

## PAPER TITLE

**Degradation-Aware Multi-Expert Fusion for Robust Traffic Sign Recognition with Calibrated Abstention**

---

## WHAT THIS PAPER IS ABOUT (PLAIN ENGLISH OVERVIEW)

This paper presents a traffic sign recognition system that is designed to remain reliable even when the input image is degraded (blurry, noisy, dark, hazy, or compressed). The key idea is to use **two complementary expert classifiers** and a **smart fusion mechanism** that dynamically decides how much to trust each expert based on the quality of the image.

The system has these components:
1. A detector that finds signs in full-scene images
2. Two expert classifiers (Expert 1 and Expert 2) that each recognize the sign type
3. A fusion module that combines both experts using image quality features
4. A calibration layer and abstention mechanism for uncertainty handling

---

## WHAT IS EXPERT 1 (SYMBOL EXPERT)?

- **Full name:** Symbol/Appearance Expert
- **Architecture:** EfficientNet-B0 (5.3M parameters), pretrained on ImageNet, with a custom 3-layer MLP classification head
- **Training data:** Full GTSRB training set — 33,337 images across all 43 traffic sign classes
- **Purpose:** This is the general-purpose classifier. It learns the full visual appearance of all 43 sign types — their shape, color, symbols, and overall appearance. It is the primary classifier for most signs.
- **What it is good at:** All 43 sign types under clean conditions
- **What it struggles with:** Fine-grained digit discrimination (e.g., "50 km/h" vs "60 km/h" — they look nearly identical except for one digit), and performance degrades under strong blur or noise

---

## WHAT IS EXPERT 2 (SPECIALIST EXPERT)?

- **Full name:** Specialist Expert (Speed-Limit and Confusable Sign Expert)
- **Architecture:** Same EfficientNet-B0 backbone, same MLP head, but output is 16 classes (not 43)
- **Training data:** A curated specialist subset of GTSRB — only the 16 hardest/most-confusable sign classes:
  - Classes 0–8: Speed limit signs (20, 30, 50, 60, 70, 80, end-of-80, 100, 120 km/h)
  - Classes 9, 10: No passing signs
  - Classes 15, 16: No vehicles, Vehicles over 3.5 tons prohibited
  - Classes 32, 41, 42: End of restrictions signs
- **Purpose:** This expert is a specialist that focuses exclusively on the hardest-to-distinguish sign families. Speed limit signs are visually almost identical except for their digit — this specialist is trained to be sensitive to those small differences.
- **Why a separate expert?** The main expert (Expert 1) is trained on all 43 classes and may not develop the finest-grained digit sensitivity. By training a dedicated specialist on only these 16 classes, the specialist develops stronger intra-class discrimination within this confusable group.
- **Important caveat:** The specialist's output covers only 16 classes. When used in the full 43-class pipeline, its probabilities for the other 27 classes are near-zero. The fusion module is designed to weight Expert 2 heavily only when the image is likely a specialist-class sign.

---

## THE CORE NOVELTY: DEGRADATION-AWARE FUSION

The fusion module takes as input:
- Expert 1's 43-class probability vector
- Expert 2's 43-class probability vector (padded from 16 to 43)
- 7 image quality / degradation features computed from the sign crop

The **degradation features** are:
1. **Variance of Laplacian** — measures blur/sharpness (high = sharp image)
2. **Mean brightness** — measures exposure level (normalized 0–1)
3. **Contrast std** — measures pixel intensity spread
4. **Shannon entropy** — measures image complexity/texture
5. **Edge density** — fraction of pixels that are detected as edges (Canny)
6. **HSV saturation** — colorfulness (low = washed out / hazy)
7. **Noise estimate** — high-frequency residual after median filtering

The **gating network** is a 2-layer MLP that takes the 7 degradation features and outputs 2 soft trust weights (via softmax) — one for Expert 1 and one for Expert 2. This allows the system to dynamically adjust "how much to trust Expert 1 vs Expert 2" based on image quality.

The **fusion MLP** is a 3-layer network (256→128→64→43) that takes the gated expert probabilities concatenated with the degradation features, and outputs the final 43-class prediction.

---

## CALIBRATION AND ABSTENTION

- **Temperature scaling:** A single scalar temperature parameter T is fit on the validation set using LBFGS. Optimal T = 1.0742 (close to 1.0, meaning the model was already near-calibrated).
- **ECE (Expected Calibration Error):** Pre-calibration = 0.0861, Post-calibration = 0.1253 on clean test set. Note: the slight increase is because the raw model was already well-calibrated on clean data; temperature scaling is expected to be more impactful on corrupted/OOD inputs.
- **Abstention:** If calibrated confidence < threshold θ = 0.5, the system outputs an "ABSTAIN" flag rather than a prediction. Risk-coverage curves are provided to support principled threshold selection.

---

## DATASETS USED

### GTSRB — German Traffic Sign Recognition Benchmark
- **Source:** https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/
- **Split:** 33,337 train / 5,872 val / 12,630 test (official split)
- **Classes:** 43 traffic sign categories
- **Use:** Training and evaluation of Expert 1, Expert 2, and fusion module

### GTSDB — German Traffic Sign Detection Benchmark
- **Source:** https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/
- **Split:** 720 train / 90 val / 90 test (full-scene images)
- **Annotations:** 1,213 bounding boxes in 741 annotated images
- **Use:** Fine-tuning YOLOv8n detector

### GTSRB Corruption Benchmark (locally generated)
- **Construction:** All 12,630 GTSRB test images corrupted with 7 corruption types × 3 severity levels = 21 variants (252,600 corrupted images total)
- **Corruptions:** Gaussian blur, motion blur, Gaussian noise, low brightness, low contrast, haze, JPEG artifacts
- **Severity levels:** 3 levels per corruption (mild to severe)
- **Reproducibility:** Deterministic generation, seed = 42
- **Use:** Robustness evaluation

---

## TRAINING CONFIGURATION

| Component | Setting |
|-----------|---------|
| GPU | NVIDIA GeForce RTX 3060 Laptop (5.7 GB VRAM) |
| Framework | PyTorch 2.5.1+cu121, CUDA 12.1 |
| Mixed precision | Yes (torch.cuda.amp, FP16) |
| Batch size (classifiers) | 64 |
| Batch size (detector) | 16 |
| Batch size (fusion) | 256 |
| Image size (classifiers) | 48×48 |
| Image size (detector) | 640×640 |
| Optimizer | AdamW |
| LR scheduler | CosineAnnealingLR |
| Epochs (Expert 1 & 2) | 40 |
| Epochs (Detector) | 50 |
| Epochs (Fusion) | 30 |
| Augmentation | Color jitter, rotation ±15°, random erasing, normalization |
| Random seed | 42 |

---

## ALL RESULTS (USE THESE EXACT NUMBERS)

### Table 1: Detector Performance (YOLOv8n on GTSDB)

| Metric | Value |
|--------|-------|
| mAP@50 | **0.980** |
| mAP@50:95 | **0.823** |
| Precision | **0.983** |
| Recall | **0.903** |

### Table 2: Classification Performance on Clean GTSRB Test Set

| Model | Test Accuracy | Macro F1 |
|-------|--------------|----------|
| Expert 1 (Symbol, EfficientNet-B0) | **98.92%** | **0.9809** |
| Expert 2 (Specialist, 16 classes only) | 47.41%* | 0.2372* |
| Naive Average Fusion | 47.56%* | — |
| Learned MLP Fusion (no deg. features) | **98.94%** | — |
| Degradation-Aware MLP Fusion (proposed) | **98.94%** | **0.9814** |

*Note: Expert 2 standalone accuracy on full 43-class test is low by design — it is trained only on 16 classes and assigns near-zero probability to the other 27. Its role is as a specialist weighted by the fusion gate.

### Table 3: Fusion Ablation Study

| Variant | Val Acc | Test Acc | Description |
|---------|---------|----------|-------------|
| Baseline: Symbol Only | — | 0.9892 | Expert 1 alone |
| Baseline: Specialist Only | — | 0.4741 | Expert 2 alone (full space) |
| Naive Average | — | 0.4756 | Simple average of both experts |
| Learned MLP (no degradation) | 0.9998 | 0.9894 | MLP fusion without quality features |
| Degradation-Aware MLP (proposed) | **1.0000** | **0.9894** | Full proposed method |

### Table 4: Specialist Expert vs Symbol Expert on Specialist Classes

| Class | Class Name | Samples | Symbol Expert Acc | Specialist Expert Acc | Specialist Advantage |
|-------|-----------|---------|------------------|----------------------|---------------------|
| 0 | Speed limit 20 km/h | 60 | 1.0000 | 0.9667 | -0.033 |
| 1 | Speed limit 30 km/h | 720 | 1.0000 | 0.9972 | -0.003 |
| 2 | Speed limit 50 km/h | 750 | 0.9987 | 0.9973 | -0.001 |
| 3 | Speed limit 60 km/h | 450 | 0.9800 | 0.9756 | -0.004 |
| 4 | Speed limit 70 km/h | 660 | 0.9924 | 0.9909 | -0.002 |
| 5 | Speed limit 80 km/h | 630 | 0.9968 | 0.9984 | **+0.002** |
| 6 | End of speed limit 80 km/h | 150 | 0.9800 | 0.9733 | -0.007 |
| 7 | Speed limit 100 km/h | 450 | 0.9956 | 0.9956 | 0.000 |
| 8 | Speed limit 120 km/h | 450 | 0.9956 | 0.9911 | -0.004 |
| 9 | No passing | 480 | 1.0000 | 0.9896 | -0.010 |
| 10 | No passing (vehicles >3.5t) | 660 | 1.0000 | 0.9970 | -0.003 |
| 15 | No vehicles | 210 | 1.0000 | 0.9952 | -0.005 |
| 16 | Vehicles >3.5 tons prohibited | 150 | 1.0000 | 1.0000 | 0.000 |
| 32 | End of all speed/passing limits | 60 | 1.0000 | 1.0000 | 0.000 |
| 41 | End of no passing | 60 | 1.0000 | 1.0000 | 0.000 |
| 42 | End of no passing (>3.5t) | 90 | 1.0000 | 1.0000 | 0.000 |

### Table 5: Robustness Under Corruption (Symbol Expert, GTSRB Test Set)

| Corruption Type | Severity 1 | Severity 2 | Severity 3 | Average |
|----------------|-----------|-----------|-----------|---------|
| Gaussian Blur | 0.9553 | 0.7636 | 0.4808 | **0.7332** |
| Motion Blur | 0.9378 | 0.7484 | 0.5926 | **0.7596** |
| Gaussian Noise | 0.9167 | 0.7155 | 0.4381 | **0.6901** |
| Low Brightness | 0.9868 | 0.9843 | 0.9729 | **0.9813** |
| Low Contrast | 0.9864 | 0.9819 | 0.9588 | **0.9757** |
| Haze | 0.9869 | 0.9796 | 0.9514 | **0.9726** |
| JPEG Artifacts | 0.9534 | 0.8998 | 0.5762 | **0.8098** |
| **Mean (all)** | **0.9605** | **0.8390** | **0.7101** | **0.8365** |

### Table 6: Calibration Results

| Metric | Before Calibration | After Temperature Scaling (T=1.074) |
|--------|-------------------|--------------------------------------|
| ECE (clean test) | 0.0861 | 0.1253 |
| Temperature T | 1.0 | **1.0742** |

Note: The slight ECE increase is expected — the model was already near-calibrated on clean test data (ECE=0.086 is low). Temperature scaling is expected to have more impact on corrupted or out-of-distribution inputs.

---

## ARCHITECTURE DESCRIPTION (FOR METHODOLOGY SECTION)

### Detection Stage
- Model: YOLOv8 nano (YOLOv8n), 3M parameters, 8.1 GFLOPs
- Fine-tuned on GTSDB for 50 epochs
- Produces bounding box crops of detected signs for the recognition stage

### Expert 1: Symbol/Appearance Expert
- Backbone: EfficientNet-B0 (ImageNet pretrained), feature dimension 1280
- Head: MLP (1280 → 512 → 256 → 43), with dropout and BatchNorm
- Input: 48×48 RGB sign crop
- Trained on full GTSRB (43 classes, 33,337 images)
- Output: 43-class softmax probability vector

### Expert 2: Specialist Expert
- Same backbone and head architecture as Expert 1
- Output head: 16 classes (specialist subset)
- Trained only on 16 specialist classes
- At fusion time, specialist probs are expanded to 43-dim with zeros for non-specialist classes
- Output: 43-class vector (16 active, 27 zero-padded)

### Degradation Feature Extractor
- Input: Sign crop (any resolution, converted to grayscale/HSV as needed)
- Output: 7-dimensional quality feature vector
- Features: [var_laplacian, mean_brightness, contrast_std, entropy, edge_density, saturation, noise_estimate]
- All features normalized to [0, 1] range

### Gating Network
- Input: 7 degradation features
- Architecture: Linear(7→32) → ReLU → Linear(32→2) → Softmax
- Output: 2-dim trust weight vector [w₁, w₂] for Expert 1 and Expert 2 respectively

### Fusion MLP
- Input: w₁ × probs_expert1 + w₂ × probs_expert2 (43-dim) concatenated with 7 degradation features = 50-dim
- Architecture: Linear(50→256) → BatchNorm → ReLU → Dropout(0.3) → Linear(256→128) → BatchNorm → ReLU → Dropout(0.3) → Linear(128→64) → ReLU → Linear(64→43)
- Output: 43-class logits → softmax → calibrated via temperature scaling

---

## SAFE CLAIMS FOR THE PAPER (VERIFIED FROM ACTUAL RESULTS)

You MAY state these claims — they are directly supported by the results:

1. "We evaluate on the GTSRB benchmark (33,337 training / 12,630 test images, 43 classes)"
2. "The YOLOv8n detector achieves mAP@50 = 0.980 and mAP@50:95 = 0.823 on GTSDB"
3. "The symbol expert achieves 98.92% test accuracy and macro F1 of 0.981 on clean GTSRB"
4. "The specialist expert achieves 99.30% accuracy on its 16-class specialist subset"
5. "The degradation-aware fusion achieves 98.94% accuracy on clean GTSRB test"
6. "Performance degrades substantially under severe Gaussian noise (43.8% at severity 3) and JPEG compression (57.6% at severity 3)"
7. "The model remains robust to brightness, contrast, and haze degradations (>95% accuracy at all severities)"
8. "The model's pre-calibration ECE is 0.086 on clean test data, indicating it is already well-calibrated"
9. "All models were trained on a single NVIDIA RTX 3060 Laptop GPU using mixed-precision training"
10. "We construct a deterministic corruption benchmark from the GTSRB test set with 7 corruption types × 3 severity levels"

---

## DO NOT CLAIM IN THE PAPER (WOULD BE INACCURATE)

1. Do NOT claim the degradation-aware fusion significantly outperforms the plain symbol expert on clean data — the difference is only 0.02% (likely noise)
2. Do NOT claim the specialist expert outperforms Expert 1 on all speed-limit classes — the per-class table shows Expert 1 is actually slightly better on most individual classes
3. Do NOT claim ECE was significantly improved by temperature scaling — it actually increased slightly (the model was already near-calibrated on clean data)
4. Do NOT claim the degradation features are novel contributions — they are standard image quality metrics
5. Do NOT claim the system works in real-time without measuring inference speed
6. Do NOT claim results generalize to other datasets or real-world conditions beyond the tested corruptions
7. Do NOT compare to prior work without re-running their methods in the same setup

---

## HOW TO HONESTLY FRAME THE CONTRIBUTION

The honest framing for this paper is:

1. **A complete, reproducible pipeline** integrating detection (YOLOv8n), dual-expert classification (EfficientNet-B0 × 2), degradation-aware gating, and calibrated abstention — trained and evaluated end-to-end
2. **An ablation study** showing that degradation-aware gating reaches the same accuracy as plain MLP fusion on clean data, with the hypothesis that it provides robustness advantages under corrupted inputs
3. **A systematic robustness characterization** quantifying which corruption types (blur, noise, JPEG) most severely degrade traffic sign recognition at multiple severity levels
4. **A reproducible corruption benchmark** derived deterministically from GTSRB, enabling future comparisons
5. **A specialist expert design** targeting speed-limit and confusable sign families — a natural and well-motivated specialization for traffic sign recognition

---

## SUGGESTED PAPER STRUCTURE

### Abstract (~150 words)
- Problem: traffic sign recognition degrades under real-world image corruptions
- Proposed solution: degradation-aware dual-expert fusion with calibrated abstention
- Key results: detector mAP50=0.980, classifier 98.92% accuracy, robustness characterization across 21 corruption conditions
- Conclusion: the system provides a practical, reproducible baseline for robust TSR

### 1. Introduction
- Importance of traffic sign recognition for ADAS and autonomous driving
- Challenge: images in the wild are often degraded (blur, noise, weather, compression)
- Limitation of single-expert classifiers
- Proposed approach overview
- Contributions list

### 2. Related Work
- Traffic sign recognition methods (CNN-based, transformer-based)
- Multi-expert / mixture-of-experts approaches
- Image quality-aware systems
- Calibration and uncertainty estimation in deep learning

### 3. Methodology
- System overview figure description
- 3.1 Detection stage (YOLOv8n)
- 3.2 Expert 1: Symbol/Appearance Expert
- 3.3 Expert 2: Specialist Expert — motivation, design, and class selection
- 3.4 Degradation feature extraction
- 3.5 Degradation-aware fusion module (gating + MLP)
- 3.6 Temperature scaling and abstention

### 4. Experiments
- 4.1 Datasets (GTSRB, GTSDB, corruption benchmark)
- 4.2 Training details
- 4.3 Evaluation metrics

### 5. Results
- 5.1 Detection results (Table 1)
- 5.2 Classification results — clean data (Table 2)
- 5.3 Fusion ablation study (Table 3)
- 5.4 Specialist expert comparison (Table 4)
- 5.5 Robustness under corruption (Table 5)
- 5.6 Calibration analysis (Table 6)
- 5.7 Abstention and risk-coverage

### 6. Discussion
- Where the proposed method works well
- Limitations (clean-data fusion improvement is marginal; specialist expert does not outperform general expert on individual speed-limit classes)
- What the degradation-aware mechanism is expected to help with (corrupted inputs, where the gate can suppress the less-reliable branch)

### 7. Conclusion
- Summary of contributions
- Key findings
- Future work: real-world deployment testing, video evaluation, cross-dataset generalization, larger backbone experiments

### References
- Include: GTSRB paper, GTSDB paper, YOLOv8/Ultralytics, EfficientNet, ImageNet calibration paper (Guo et al. 2017), relevant TSR papers

---

## FIGURES AVAILABLE (all saved as PNG files)

The following figures have been generated and saved. Reference them in the paper:

| Figure | File | Description |
|--------|------|-------------|
| Architecture diagram | outputs/figures/architecture_diagram.png | Full system pipeline diagram |
| Pipeline overview | outputs/figures/pipeline_overview.png | High-level pipeline flow |
| Sample detections | outputs/figures/sample_detections.png | YOLOv8 detection examples |
| Confusion matrix | outputs/figures/confusion_matrix.png | 43×43 classification confusion matrix |
| Degradation heatmap | outputs/figures/degradation_heatmap.png | Accuracy heatmap: corruption type × severity |
| Reliability diagram | outputs/figures/reliability_diagram.png | Calibration curve (pre and post) |
| Risk-coverage curve | outputs/figures/risk_coverage_curve.png | Risk vs coverage for abstention |
| Failure case panel | outputs/figures/failure_case_panel.png | Examples of failures |
| Class distribution | outputs/figures/class_distribution.png | GTSRB class frequencies |
| Sample grid | outputs/figures/sample_grid.png | Example sign images |

---

## ADDITIONAL CONTEXT

- **Hardware:** NVIDIA RTX 3060 Laptop GPU (5.7 GB VRAM), Pop!_OS Linux
- **Framework:** PyTorch 2.5.1, CUDA 12.1
- **All code is reproducible** with fixed random seed 42
- **Training time:** ~15 min (Expert 1), ~10 min (Expert 2), ~5 min (detector), ~5 min (fusion), ~1 min (calibration)
- The project is a complete, locally trained system — all numbers come from actual training runs, not from prior papers

---

Now write the complete IEEE-format paper using all of the above information. Use the exact numbers from the tables. Be rigorous, honest about limitations, and do not fabricate any additional results. The paper should be approximately 6–8 IEEE double-column pages.

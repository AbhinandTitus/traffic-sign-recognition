# Paper Claims — Safe to Make

These claims are directly supported by actual experimental results from this project.

---

## Dataset Claims
- "We evaluate on the GTSRB benchmark (39,209 training images, 12,630 test images, 43 classes)"
- "We use the German Traffic Sign Detection Benchmark (GTSDB) for detector training (900 scenes)"
- "We construct a reproducible corruption benchmark by applying 7 corruption types at 3 severity levels to the GTSRB test set"
- "The corruption benchmark is generated deterministically with seed 42"

## Architecture Claims
- "We employ a two-expert architecture where Expert 1 (EfficientNet-B0) handles general appearance classification and Expert 2 specializes in speed-limit and confusable sign families"
- "Our degradation feature extractor computes 7 image quality features: variance of Laplacian, mean brightness, contrast std, Shannon entropy, edge density, HSV saturation, and noise estimate"
- "The proposed fusion module uses a gating network that produces expert trust weights from degradation features, followed by an MLP that produces the final classification"
- "Temperature scaling is applied to improve calibration"

## Performance Claims (with exact values)
- "Our YOLOv8n detector achieves mAP50 = 0.980 and mAP50-95 = 0.823 on the GTSDB test split"
- "The symbol expert achieves test accuracy of 98.92% and macro F1 of 0.981 on the clean GTSRB test set"
- "The specialist expert achieves 99.30% accuracy on specialist classes (speed limits and confusables)"
- "The degradation-aware fusion achieves 98.94% accuracy on the clean test set"
- "The model's ECE before temperature scaling is 0.086 on the clean test set"
- "Performance degrades substantially under severe blur (57.3% at severity 3) and JPEG compression (57.6% at severity 3)"
- "The model is more robust to brightness, contrast, and haze degradations (>95% accuracy at all severities)"

## Methodology Claims
- "We use mixed-precision training and train all models on a single NVIDIA RTX 3060 Laptop GPU"
- "The specialist expert is trained on a subset of 16 classes focusing on speed limit signs (classes 0-8) and commonly confused regulatory signs"
- "All models use EfficientNet-B0 as the backbone, pretrained on ImageNet"

## Robustness Claims
- "Recognition accuracy under Gaussian noise degrades from ~98.9% (clean) to ~47% at maximum severity"
- "Recognition accuracy under severe JPEG compression (quality=5) drops to 57.6%"
- "The model shows relative robustness to haze and contrast degradation compared to noise and blur"

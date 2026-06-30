# Paper Claims — Do NOT Make

These claims are not supported by the actual experimental results and should be avoided.

---

## Performance Claims to Avoid

- DO NOT claim the degradation-aware fusion significantly outperforms the symbol expert alone on clean data (test acc difference is 0.0002 = 0.02%, within noise)
- DO NOT claim the fusion significantly outperforms the symbol expert on corrupted data without running that evaluation (only symbol expert robustness was evaluated in this run)
- DO NOT claim ECE was significantly improved by temperature scaling (ECE increased slightly from 0.086 to 0.125 on clean test — the model was already reasonably calibrated)
- DO NOT claim the specialist expert outperforms Expert 1 on all speed-limit classes without checking per-class numbers (the specialist test was only on specialist classes, not a head-to-head on GTSRB overall)

## Novelty Claims to Avoid

- DO NOT claim the degradation features are novel (Laplacian variance, entropy etc. are well-established metrics)
- DO NOT claim temperature scaling is a novel contribution (it is a standard baseline technique)
- DO NOT claim the EfficientNet-B0 backbone is novel
- DO NOT claim the degradation-aware gating mechanism is the first of its kind without literature check
- DO NOT claim the system works in real-time in video without benchmarking inference speed

## Dataset/Generalization Claims to Avoid

- DO NOT claim the results generalize to other traffic sign datasets (e.g., BTSD, TT100K) without testing
- DO NOT claim the system handles all real-world conditions (rain, night, occlusion) — only the tested corruptions are evaluated
- DO NOT claim the corruption benchmark represents real-world degradation with high fidelity

## Statistical Claims to Avoid

- DO NOT report confidence intervals or significance tests without running them (no cross-validation was done)
- DO NOT compare to other published methods without re-running them in the same setup

## System Claims to Avoid

- DO NOT claim the system is deployment-ready or production-grade
- DO NOT claim GTSRB performance implies real-world performance
- DO NOT claim the detector fine-tuning on 720 images gives reliable performance in wild conditions
- DO NOT claim the abstention threshold of 0.5 was optimized (it was a default value)

## Honest Framing

Frame contributions as:
1. A practical pipeline integrating detection, dual-expert classification, and calibrated abstention
2. An ablation study showing the effect of degradation-aware gating vs. simpler fusion methods
3. A robustness characterization showing which corruption types are most damaging
4. A reproducible corruption benchmark for GTSRB evaluation

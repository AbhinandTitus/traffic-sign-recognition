# Final Results Summary

## Clean Test Set Performance

| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| symbol_expert | 0.9892 | 0.9809 |
| specialist_expert | 0.4741 | 0.2372 |
| fusion_degradation_aware | 0.9894 | 0.9814 |

## Degradation Robustness (Symbol Expert)

| Corruption | Severity 1 | Severity 2 | Severity 3 |
|------------|------------|------------|------------|
| gaussian_blur | 0.9553 | 0.7636 | 0.4808 |
| motion_blur | 0.9378 | 0.7484 | 0.5926 |
| gaussian_noise | 0.9167 | 0.7155 | 0.4381 |
| brightness | 0.9868 | 0.9843 | 0.9729 |
| contrast | 0.9864 | 0.9819 | 0.9588 |
| haze | 0.9869 | 0.9796 | 0.9514 |
| jpeg_artifact | 0.9534 | 0.8998 | 0.5762 |

# Evaluation Guide

## Full Evaluation Suite

```bash
bash scripts/evaluate_all.sh
```

This generates:
- Confusion matrix: `outputs/figures/confusion_matrix.png`
- Degradation heatmap: `outputs/figures/degradation_heatmap.png`
- Main results: `outputs/tables/main_results.csv`
- Degradation results: `outputs/tables/degradation_results.csv`
- Specialist comparison: `outputs/tables/specialist_comparison.csv`
- Final summary: `outputs/reports/final_results_summary.md`

## Individual Evaluations

### Symbol Expert Only
```python
from src.experts.symbol_expert.model import SymbolExpert
from src.common.dataset import GTSRBDataset
# Load model and evaluate on test set
```

### Degradation Robustness
The corruption benchmark is at `data/processed/corruption_benchmark/`.
Each corruption type has 3 severity folders with PNG images.

```python
from src.common.dataset import CorruptedGTSRBDataset
dataset = CorruptedGTSRBDataset("gaussian_blur", severity=3)
```

### Calibration Metrics
```python
from src.calibration.temperature_scaling import compute_ece, plot_reliability_diagram
```

### Fusion Ablation
See `outputs/tables/ablation_results.csv` for all 5 variants:
- baseline_symbol_only
- baseline_specialist_only
- naive_avg
- learned_mlp
- degradation_aware_mlp

## Metrics Reported

- **Accuracy**: fraction of correctly classified samples
- **Macro F1**: unweighted average F1 across all classes
- **ECE**: Expected Calibration Error (lower = better calibrated)
- **AURC**: Area Under Risk-Coverage Curve (lower = better)
- **mAP50**: Detection mean Average Precision at IoU=0.5

## Reproducing Paper Tables

```bash
# Table 1: Main results
cat outputs/tables/main_results.csv

# Table 2: Fusion ablation
cat outputs/tables/ablation_results.csv

# Table 3: Degradation robustness
cat outputs/tables/degradation_results.csv
```

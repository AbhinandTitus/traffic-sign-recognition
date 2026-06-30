# Demo Guide

## Launching the Demo

```bash
bash scripts/launch_ui.sh
# Opens at http://localhost:8501
```

Or directly:
```bash
.venv/bin/streamlit run app/main.py --server.port 8501
```

## UI Sections

### 1. Upload Image Tab
- Upload any image (JPG, PNG, PPM)
- Click "Run Detection" to find sign regions with YOLOv8n
- The system will crop detected signs and run classification
- Shows Expert 1, Expert 2 predictions and fusion result
- Shows calibrated confidence and abstain/accept status
- Displays degradation feature values

### 2. Sample Images Tab
- Browse pre-loaded GTSRB test images
- Click "Analyze" to run the full pipeline

### 3. Results Overview Tab
- Main accuracy table
- Fusion ablation table
- Degradation heatmap
- Reliability diagrams

## Good Test Images

For screenshots/demo, use:
- `data/raw/gtsdb/FullIJCNN2013/00001.ppm` — full scene with signs
- Any image from `data/processed/test/` — individual sign crops
- Images from the corruption benchmark to show degradation effects

## Abstention Demo

To demonstrate abstention:
1. Use a severely blurred image (from `data/processed/corruption_benchmark/gaussian_blur/severity_3/`)
2. The confidence will drop below 0.5 → system shows "ABSTAIN" warning

## Screenshots for Paper

Good screenshot scenarios:
1. Clean image → high confidence correct prediction
2. Corrupted image → low confidence / abstain
3. Speed limit sign → compare Expert 1 vs Expert 2
4. Results Overview tab → show metrics tables

## Running without GPU

Set `device: cpu` in `configs/demo.yaml` if no GPU is available.
Inference will be slower (~2-5 sec per image) but fully functional.

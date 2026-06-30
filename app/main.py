#!/usr/bin/env python3
"""
Streamlit Demo App: Degradation-Aware Traffic Sign Recognition

Provides a polished UI for:
- Image upload and detection
- Expert 1 (symbol expert) predictions
- Expert 2 (specialist expert) predictions
- Degradation feature analysis
- Fusion result with calibrated confidence
- Abstention mechanism
"""

import sys
import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from PIL import Image
import io
import time

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# Setup paths
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
import cv2

# --- Configuration ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_DIR = PROJECT_ROOT / "outputs/checkpoints"
NUM_CLASSES = 43
IMG_SIZE = 48
SPECIALIST_CLASSES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 32, 41, 42]

CLASS_NAMES = {
    0: "Speed limit (20km/h)", 1: "Speed limit (30km/h)", 2: "Speed limit (50km/h)",
    3: "Speed limit (60km/h)", 4: "Speed limit (70km/h)", 5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)", 7: "Speed limit (100km/h)", 8: "Speed limit (120km/h)",
    9: "No passing", 10: "No passing >3.5t", 11: "Right-of-way at intersection",
    12: "Priority road", 13: "Yield", 14: "Stop", 15: "No vehicles",
    16: "Vehicles >3.5t prohibited", 17: "No entry", 18: "General caution",
    19: "Dangerous curve left", 20: "Dangerous curve right", 21: "Double curve",
    22: "Bumpy road", 23: "Slippery road", 24: "Road narrows right", 25: "Road work",
    26: "Traffic signals", 27: "Pedestrians", 28: "Children crossing",
    29: "Bicycles crossing", 30: "Beware ice/snow", 31: "Wild animals crossing",
    32: "End speed/passing limits", 33: "Turn right ahead", 34: "Turn left ahead",
    35: "Ahead only", 36: "Go straight or right", 37: "Go straight or left",
    38: "Keep right", 39: "Keep left", 40: "Roundabout mandatory",
    41: "End of no passing", 42: "End of no passing >3.5t",
}

# Temperature from config
def load_temperature():
    try:
        import yaml
        cfg_path = PROJECT_ROOT / "configs/demo.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        return float(cfg.get("temperature", 1.0))
    except:
        return 1.0

TEMPERATURE = load_temperature()
ABSTAIN_THRESHOLD = 0.5


# --- Model Loading (cached) ---
@st.cache_resource
def load_models():
    from src.experts.symbol_expert.model import SymbolExpert
    from src.experts.specialist_expert.model import SpecialistExpert
    from src.fusion.models import DegradationAwareFusionMLP

    models = {}

    # Symbol expert
    try:
        sym = SymbolExpert(num_classes=NUM_CLASSES, pretrained=False).to(DEVICE)
        ckpt = torch.load(CKPT_DIR / "symbol_expert_best.pth", map_location=DEVICE, weights_only=False)
        sym.load_state_dict(ckpt['model_state_dict'])
        sym.eval()
        models['symbol'] = sym
    except Exception as e:
        st.warning(f"Could not load symbol expert: {e}")

    # Specialist expert
    try:
        spec = SpecialistExpert(
            num_classes=NUM_CLASSES,
            num_specialist_classes=len(SPECIALIST_CLASSES),
            specialist_class_ids=SPECIALIST_CLASSES,
            pretrained=False
        ).to(DEVICE)
        ckpt = torch.load(CKPT_DIR / "specialist_expert_best.pth", map_location=DEVICE, weights_only=False)
        spec.load_state_dict(ckpt['model_state_dict'])
        spec.eval()
        models['specialist'] = spec
    except Exception as e:
        st.warning(f"Could not load specialist expert: {e}")

    # Fusion
    try:
        fusion = DegradationAwareFusionMLP(num_classes=NUM_CLASSES, num_degradation_features=7).to(DEVICE)
        ckpt_path = CKPT_DIR / "fusion_degradation_aware_mlp_best.pth"
        if not ckpt_path.exists():
            ckpt_path = CKPT_DIR / "fusion_degradation_aware_best.pth"
        if ckpt_path.exists():
            fusion.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=False))
        fusion.eval()
        models['fusion'] = fusion
    except Exception as e:
        st.warning(f"Could not load fusion model: {e}")

    # Detector
    try:
        from ultralytics import YOLO
        det_path = CKPT_DIR / "detector_yolov8n/weights/best.pt"
        if det_path.exists():
            models['detector'] = YOLO(str(det_path))
        else:
            models['detector'] = YOLO("yolov8n.pt")
    except Exception as e:
        st.warning(f"Could not load detector: {e}")

    return models


def preprocess_image(img_array: np.ndarray) -> torch.Tensor:
    """Preprocess image for classification."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    MEAN = [0.3398, 0.3117, 0.3210]
    STD  = [0.2755, 0.2643, 0.2712]
    transform = A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])
    result = transform(image=img_array)
    return result['image'].unsqueeze(0).to(DEVICE)


def extract_degradation_features(img_array: np.ndarray) -> dict:
    """Extract and return named degradation features."""
    from src.utils.degradation_features import (
        variance_of_laplacian, mean_brightness, contrast_std,
        shannon_entropy, edge_density, mean_saturation, noise_estimate
    )
    img = img_array.copy()
    if img.shape[:2] != (48, 48):
        img = cv2.resize(img, (48, 48))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return {
        "Sharpness (Var. Laplacian)": variance_of_laplacian(gray),
        "Mean Brightness": mean_brightness(gray),
        "Contrast (Std)": contrast_std(gray),
        "Shannon Entropy": shannon_entropy(gray),
        "Edge Density": edge_density(gray),
        "Saturation": mean_saturation(img),
        "Noise Estimate": noise_estimate(gray),
    }


def get_degradation_feature_vector(img_array: np.ndarray) -> np.ndarray:
    from src.utils.degradation_features import extract_degradation_features as _extract
    feats = _extract(img_array)

    # Normalize using dataset statistics (approx)
    feat_dir = CKPT_DIR / "fusion_features"
    if (feat_dir / "deg_feat_mean.npy").exists():
        mean = np.load(feat_dir / "deg_feat_mean.npy")
        std = np.load(feat_dir / "deg_feat_std.npy")
        feats = (feats - mean) / (std + 1e-8)
    return feats


@torch.no_grad()
def classify_image(img_array: np.ndarray, models: dict):
    """Run full classification pipeline on a single image."""
    tensor = preprocess_image(img_array)

    # Symbol expert
    e1_logits = None
    e1_probs = None
    e1_pred = None
    e1_conf = None
    if 'symbol' in models:
        with autocast():
            e1_logits = models['symbol'](tensor)
        e1_probs = F.softmax(e1_logits / TEMPERATURE, dim=1).cpu().numpy()[0]
        e1_pred = int(e1_probs.argmax())
        e1_conf = float(e1_probs.max())

    # Specialist expert
    e2_logits = None
    e2_probs = None
    e2_pred = None
    e2_conf = None
    if 'specialist' in models:
        with autocast():
            e2_logits = models['specialist'].forward_full_space(tensor)
        e2_probs_raw = F.softmax(e2_logits, dim=1).cpu().numpy()[0]
        e2_pred = int(e2_probs_raw.argmax())
        e2_conf = float(e2_probs_raw.max())
        e2_probs = e2_probs_raw

    # Degradation features
    deg_feats = get_degradation_feature_vector(img_array)
    deg_named = extract_degradation_features(img_array)

    # Fusion
    fusion_pred = None
    fusion_conf = None
    fusion_probs = None
    gate_weights = None
    if 'fusion' in models and e1_logits is not None and e2_logits is not None:
        try:
            e1_prob_t = torch.tensor(e1_probs, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            e2_prob_t = torch.tensor(e2_probs, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            deg_t = torch.tensor(deg_feats, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            with autocast():
                f_logits = models['fusion'](e1_prob_t, e2_prob_t, deg_t)
                gw = models['fusion'].get_gate_weights(deg_t)
            fusion_probs = F.softmax(f_logits / TEMPERATURE, dim=1).cpu().numpy()[0]
            fusion_pred = int(fusion_probs.argmax())
            fusion_conf = float(fusion_probs.max())
            gate_weights = gw.cpu().numpy()[0]
        except Exception as e:
            fusion_pred = e1_pred
            fusion_conf = e1_conf
            fusion_probs = e1_probs

    return {
        "expert1_pred": e1_pred,
        "expert1_conf": e1_conf,
        "expert1_probs": e1_probs,
        "expert2_pred": e2_pred,
        "expert2_conf": e2_conf,
        "expert2_probs": e2_probs,
        "fusion_pred": fusion_pred,
        "fusion_conf": fusion_conf,
        "fusion_probs": fusion_probs,
        "gate_weights": gate_weights,
        "degradation_features": deg_named,
        "abstain": fusion_conf is not None and fusion_conf < ABSTAIN_THRESHOLD,
    }


def draw_detections(img_array: np.ndarray, detections, model_conf=0.25) -> np.ndarray:
    """Draw detection boxes on image."""
    img_out = img_array.copy()
    for det in detections:
        box = det.boxes
        if box is None:
            continue
        for b in box:
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].cpu().numpy()]
            conf = float(b.conf[0].cpu().numpy())
            cv2.rectangle(img_out, (x1, y1), (x2, y2), (0, 255, 0), 3)
            label = f"Sign {conf:.2f}"
            cv2.putText(img_out, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return img_out


def plot_top_predictions(probs: np.ndarray, title: str, top_k: int = 5):
    """Create a plotly bar chart of top-k predictions."""
    if probs is None:
        return None
    top_idx = np.argsort(probs)[-top_k:][::-1]
    top_probs = probs[top_idx]
    top_names = [CLASS_NAMES.get(i, str(i))[:25] for i in top_idx]

    colors = ['#1f77b4' if i != top_idx[0] else '#d62728' for i in range(len(top_idx))]
    fig = go.Figure(go.Bar(
        x=top_probs[::-1],
        y=top_names[::-1],
        orientation='h',
        marker_color=colors[::-1],
        text=[f"{p:.3f}" for p in top_probs[::-1]],
        textposition='outside',
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Confidence",
        yaxis_title="Class",
        height=250,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(range=[0, 1.1]),
    )
    return fig


def render_degradation_gauge(features: dict):
    """Render degradation feature gauges."""
    names = list(features.keys())
    values = list(features.values())

    # Normalize for display
    display_vals = []
    for name, val in zip(names, values):
        if "Laplacian" in name:
            display_vals.append(min(1.0, val / 500.0))
        elif "Entropy" in name:
            display_vals.append(min(1.0, val))
        else:
            display_vals.append(min(1.0, max(0.0, float(val))))

    fig = go.Figure()
    for i, (name, val) in enumerate(zip(names, display_vals)):
        fig.add_trace(go.Bar(
            name=name,
            x=[name],
            y=[val],
            text=f"{values[i]:.3f}",
            textposition='auto',
        ))

    fig.update_layout(
        title="Image Quality / Degradation Features",
        yaxis_title="Normalized Value",
        showlegend=False,
        height=200,
        margin=dict(l=5, r=5, t=30, b=5),
    )
    return fig


# ======================================================================
# MAIN APP
# ======================================================================

def main():
    st.set_page_config(
        page_title="Traffic Sign Recognition Demo",
        page_icon="🚦",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Header
    st.title("Traffic Sign Recognition: Degradation-Aware Multi-Expert Fusion")
    st.markdown(
        "_A demonstration of robust traffic sign recognition using two classification experts, "
        "degradation-aware fusion, and calibrated confidence with abstention._"
    )
    st.divider()

    # Sidebar
    with st.sidebar:
        st.header("Model Details")

        # Check model availability
        sym_exists = (CKPT_DIR / "symbol_expert_best.pth").exists()
        spec_exists = (CKPT_DIR / "specialist_expert_best.pth").exists()
        det_path = CKPT_DIR / "detector_yolov8n/weights/best.pt"
        det_exists = det_path.exists()
        fusion_exists = (CKPT_DIR / "fusion_degradation_aware_mlp_best.pth").exists() or \
                        (CKPT_DIR / "fusion_degradation_aware_best.pth").exists()

        st.markdown(f"**Detector:** YOLOv8n {'✅' if det_exists else '⚠️ (pretrained)'}")
        st.markdown(f"**Expert 1 (Symbol):** EfficientNet-B0 {'✅' if sym_exists else '❌'}")
        st.markdown(f"**Expert 2 (Specialist):** EfficientNet-B0-Specialist {'✅' if spec_exists else '❌'}")
        st.markdown(f"**Fusion:** Degradation-Aware MLP {'✅' if fusion_exists else '❌'}")
        st.markdown(f"**Calibration:** Temperature={TEMPERATURE:.3f}")
        st.markdown(f"**Device:** {DEVICE}")
        st.markdown(f"**Abstain Threshold:** {ABSTAIN_THRESHOLD}")

        st.divider()

        # Load results if available
        try:
            with open(PROJECT_ROOT / "outputs/reports/final_results_summary.json") as f:
                summary = json.load(f)
            st.markdown("**Model Performance:**")
            clean = summary.get("clean_test_results", {})
            if "symbol_expert" in clean:
                st.metric("Symbol Expert Acc.", f"{clean['symbol_expert']['acc']:.2%}")
            if "fusion_degradation_aware" in clean:
                st.metric("Fusion Acc.", f"{clean['fusion_degradation_aware']['acc']:.2%}")
        except:
            pass

        st.divider()
        st.markdown("**Quick Start:**")
        st.code("bash scripts/launch_ui.sh", language="bash")
        st.caption("Retrain: `make train_symbol_expert`")

    # Load models
    with st.spinner("Loading models..."):
        models = load_models()

    # Input tabs
    tab1, tab2, tab3 = st.tabs(["Upload Image", "Sample Images", "Results Overview"])

    with tab1:
        st.subheader("Upload a Traffic Sign Image")
        uploaded_file = st.file_uploader(
            "Choose an image (JPG, PNG, or PPM)",
            type=["jpg", "jpeg", "png", "ppm", "bmp"],
            help="Upload a photo containing one or more traffic signs."
        )

        if uploaded_file is not None:
            # Load image
            img = Image.open(uploaded_file).convert('RGB')
            img_array = np.array(img)

            col1, col2 = st.columns([1, 1])

            with col1:
                st.subheader("Input Image")
                detect_btn = st.button("Run Detection", type="primary")

                if 'detector' in models and detect_btn:
                    with st.spinner("Running detector..."):
                        results = models['detector'](img_array, conf=0.25, verbose=False)
                        det_img = draw_detections(img_array, results)
                        st.image(det_img, caption=f"Detected signs", use_container_width=True)

                        # Get crops
                        crops = []
                        for r in results:
                            for box in r.boxes:
                                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].cpu().numpy()]
                                pad = 5
                                x1c, y1c = max(0, x1-pad), max(0, y1-pad)
                                x2c, y2c = min(img_array.shape[1], x2+pad), min(img_array.shape[0], y2+pad)
                                crop = img_array[y1c:y2c, x1c:x2c]
                                if crop.size > 0:
                                    crops.append(crop)

                        if crops:
                            st.success(f"Detected {len(crops)} sign(s)")
                            st.session_state['crops'] = crops
                        else:
                            st.info("No signs detected. Using full image.")
                            st.session_state['crops'] = [img_array]
                else:
                    st.image(img, caption="Uploaded image", use_container_width=True)
                    if 'crops' not in st.session_state:
                        st.session_state['crops'] = [img_array]

            with col2:
                st.subheader("Classification Results")

                # Choose which crop to analyze
                crops = st.session_state.get('crops', [img_array])
                if len(crops) > 1:
                    crop_idx = st.selectbox(f"Select detection ({len(crops)} found):",
                                            range(len(crops)), format_func=lambda i: f"Sign {i+1}")
                    sign_crop = crops[crop_idx]
                else:
                    sign_crop = crops[0]

                # Show crop
                st.image(sign_crop, caption="Sign crop", width=150)

                # Classify
                with st.spinner("Classifying..."):
                    cls_result = classify_image(sign_crop, models)

                # Abstain warning
                if cls_result["abstain"]:
                    st.error(f"⚠️ LOW CONFIDENCE — ABSTAIN\nConfidence {cls_result['fusion_conf']:.2%} < threshold {ABSTAIN_THRESHOLD:.0%}")
                else:
                    fusion_pred = cls_result["fusion_pred"]
                    fusion_conf = cls_result["fusion_conf"]
                    pred_name = CLASS_NAMES.get(fusion_pred, str(fusion_pred))
                    st.success(f"**Prediction:** {pred_name}")
                    st.metric("Confidence (calibrated)", f"{fusion_conf:.2%}" if fusion_conf else "N/A")
                    st.caption(f"Status: **Accepted** (conf ≥ {ABSTAIN_THRESHOLD:.0%} threshold)")

                st.divider()

                # Expert comparisons
                st.markdown("**Expert Predictions:**")
                col_e1, col_e2 = st.columns(2)
                with col_e1:
                    e1_name = CLASS_NAMES.get(cls_result["expert1_pred"], "N/A")
                    st.metric("Expert 1 (Symbol)", e1_name[:20] if e1_name else "N/A",
                              f"{cls_result['expert1_conf']:.2%}" if cls_result['expert1_conf'] else "")
                with col_e2:
                    e2_name = CLASS_NAMES.get(cls_result["expert2_pred"], "N/A")
                    st.metric("Expert 2 (Specialist)", e2_name[:20] if e2_name else "N/A",
                              f"{cls_result['expert2_conf']:.2%}" if cls_result['expert2_conf'] else "")

                if cls_result.get("gate_weights") is not None:
                    gw = cls_result["gate_weights"]
                    st.markdown(f"**Fusion Gate Weights:** E1={gw[0]:.3f}, E2={gw[1]:.3f}")
                    st.progress(float(gw[0]), text=f"Expert 1 trust: {gw[0]:.1%}")

            # Bottom section: detailed results
            st.divider()
            col_a, col_b, col_c = st.columns(3)

            with col_a:
                if cls_result.get("fusion_probs") is not None:
                    fig = plot_top_predictions(cls_result["fusion_probs"], "Fusion Top-5 Predictions")
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)

            with col_b:
                if cls_result.get("expert1_probs") is not None:
                    fig = plot_top_predictions(cls_result["expert1_probs"], "Expert 1 Top-5 Predictions")
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)

            with col_c:
                deg_fig = render_degradation_gauge(cls_result["degradation_features"])
                st.plotly_chart(deg_fig, use_container_width=True)

                # Raw degradation values
                with st.expander("Degradation Feature Values"):
                    for name, val in cls_result["degradation_features"].items():
                        st.write(f"{name}: **{val:.4f}**")

    with tab2:
        st.subheader("Sample Images")

        # Find sample images from test set
        test_dir = PROJECT_ROOT / "data/processed/test"
        sample_imgs = []

        if test_dir.exists():
            for cls_dir in sorted(test_dir.iterdir())[:10]:
                if cls_dir.is_dir():
                    imgs = list(cls_dir.glob("*.png"))[:1]
                    if imgs:
                        sample_imgs.append((imgs[0], int(cls_dir.name)))

        if sample_imgs:
            st.write(f"Showing {len(sample_imgs)} sample signs from the GTSRB test set:")
            cols = st.columns(5)
            for i, (img_path, cls_id) in enumerate(sample_imgs[:10]):
                with cols[i % 5]:
                    img = Image.open(img_path).convert('RGB').resize((96, 96))
                    st.image(img, caption=f"C{cls_id}: {CLASS_NAMES.get(cls_id, '')[:15]}")
                    if st.button(f"Analyze", key=f"sample_{i}"):
                        img_array = np.array(Image.open(img_path).convert('RGB'))
                        with st.spinner("Classifying..."):
                            result = classify_image(img_array, models)
                        pred_name = CLASS_NAMES.get(result["fusion_pred"], "N/A")
                        true_name = CLASS_NAMES.get(cls_id, "N/A")
                        if result["fusion_pred"] == cls_id:
                            st.success(f"Correct: {pred_name[:20]}")
                        else:
                            st.error(f"Pred: {pred_name[:20]}\nTrue: {true_name[:20]}")
        else:
            st.info("No sample images found. Run data preparation first.")

    with tab3:
        st.subheader("Evaluation Results Overview")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Main Results**")
            results_path = PROJECT_ROOT / "outputs/tables/main_results.csv"
            if results_path.exists():
                import pandas as pd
                df = pd.read_csv(results_path)
                df_clean = df[df['condition'] == 'clean'][['model', 'test_accuracy', 'macro_f1']]
                st.dataframe(df_clean, use_container_width=True)

            st.markdown("**Fusion Ablation**")
            abl_path = PROJECT_ROOT / "outputs/tables/ablation_results.csv"
            if abl_path.exists():
                import pandas as pd
                df_abl = pd.read_csv(abl_path)
                st.dataframe(df_abl, use_container_width=True)

        with col2:
            st.markdown("**Degradation Heatmap**")
            heatmap_path = PROJECT_ROOT / "outputs/figures/degradation_heatmap.png"
            if heatmap_path.exists():
                st.image(str(heatmap_path), caption="Accuracy by corruption type and severity")
            else:
                st.info("Run evaluate_all.sh to generate this figure.")

        st.markdown("**Reliability Diagram**")
        rel_path = PROJECT_ROOT / "outputs/figures/reliability_diagram.png"
        if rel_path.exists():
            col_r1, col_r2 = st.columns(2)
            with col_r1:
                before_path = PROJECT_ROOT / "outputs/figures/reliability_diagram_before.png"
                if before_path.exists():
                    st.image(str(before_path), caption="Before Calibration")
            with col_r2:
                after_path = PROJECT_ROOT / "outputs/figures/reliability_diagram_after.png"
                if after_path.exists():
                    st.image(str(after_path), caption="After Temperature Scaling")

        risk_path = PROJECT_ROOT / "outputs/figures/risk_coverage_curve.png"
        if risk_path.exists():
            st.image(str(risk_path), caption="Risk-Coverage Curve")


if __name__ == "__main__":
    main()

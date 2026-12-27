"""Streamlit demonstration interface for Indian Traffic Detection.

Allows users to upload a traffic image, select a model, run object detection,
view bounding boxes/labels/confidence scores, see detection statistics, and
download the processed image.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import streamlit as st

# Ensure project root is on sys.path so `src` modules can be imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import TrafficDetector
from src.utils import load_config, read_image


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Indian Traffic Intelligence",
    page_icon="🚦",
    layout="wide",
)

st.title("🚦 Indian Traffic Intelligence")
st.caption("Vehicle and Pedestrian Detection — IISc VISTA Lab CV for Indian Traffic")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def load_detector(model_path: str, conf: float, iou: float, device: str) -> TrafficDetector:
    """Load and cache a TrafficDetector."""
    return TrafficDetector(
        model_path=model_path,
        conf_threshold=conf,
        iou_threshold=iou,
        device=device,
    )


def _available_models() -> Dict[str, str]:
    """Return a dict of display name -> model path for available models."""
    models: Dict[str, str] = {}
    candidates = [
        ("YOLOv8n Pretrained (baseline)", str(PROJECT_ROOT / "yolov8n.pt")),
        ("Fine-tuned (best)", str(PROJECT_ROOT / "models" / "train" / "weights" / "best.pt")),
        ("Fine-tuned (last)", str(PROJECT_ROOT / "models" / "train" / "weights" / "last.pt")),
    ]
    for name, path in candidates:
        if Path(path).exists():
            models[name] = path
    return models


def _annotate_image_bgr(
    detector: TrafficDetector,
    image_bgr,
    conf: float,
    iou: float,
):
    """Run detection and return (annotated_image, result)."""
    annotated, result = detector.predict_and_draw(
        image_bgr, conf_threshold=conf, iou_threshold=iou
    )
    return annotated, result


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ Settings")

config_path = str(PROJECT_ROOT / "config.yaml")
config = load_config(config_path)
class_map = config.get("dataset", {}).get("class_map", {})

models = _available_models()
if not models:
    st.sidebar.error("No model files found. Run baseline.py or train.py first.")
    st.stop()

selected_model_name = st.sidebar.selectbox("Select model", list(models.keys()))
selected_model_path = models[selected_model_name]

conf_threshold = st.sidebar.slider(
    "Confidence threshold", 0.05, 0.95,
    float(config.get("inference", {}).get("conf_threshold", 0.25)), 0.05,
)
iou_threshold = st.sidebar.slider(
    "IoU threshold", 0.05, 0.95,
    float(config.get("inference", {}).get("iou_threshold", 0.45)), 0.05,
)

device_option = st.sidebar.selectbox(
    "Device", ["auto", "cpu"], index=0,
    help="Use 'cpu' on laptops without a GPU; 'auto' lets Ultralytics choose.",
)

# ---------------------------------------------------------------------------
# Main area: upload + detect
# ---------------------------------------------------------------------------
st.header("📤 Upload a traffic image")

uploaded = st.file_uploader(
    "Choose an image (jpg, jpeg, png)",
    type=["jpg", "jpeg", "png"],
)

col_orig, col_det = st.columns(2)

if uploaded is not None:
    image_bytes = uploaded.read()
    image = read_image(uploaded.name) if False else None
    # Read from bytes
    import numpy as np
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    if cv2 is None:
        st.error("OpenCV is not available.")
        st.stop()
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        st.error("Could not decode the uploaded image.")
        st.stop()

    with col_orig:
        st.subheader("Original")
        st.image(img_bgr[:, :, ::-1], use_column_width=True)

    # Load detector and run inference
    detector = load_detector(selected_model_path, conf_threshold, iou_threshold, device_option)

    with st.spinner("Running detection..."):
        annotated, result = _annotate_image_bgr(detector, img_bgr, conf_threshold, iou_threshold)

    with col_det:
        st.subheader("Detections")
        st.image(annotated[:, :, ::-1], use_column_width=True)

    # Detection statistics
    st.header("📊 Detection Statistics")
    counts = detector.count_by_class(result)
    total = result.num_detections

    m1, m2, m3 = st.columns(3)
    m1.metric("Total detections", total)
    m2.metric("Inference time (ms)", f"{result.inference_time_ms:.1f}" if result.inference_time_ms else "—")
    m3.metric("Model", selected_model_name)

    if counts:
        st.subheader("Detections by class")
        for class_name, count in sorted(counts.items()):
            st.write(f"• **{class_name}**: {count}")
    else:
        st.info("No objects detected above the confidence threshold.")

    # Per-detection table
    if result.detections:
        st.subheader("Detailed detections")
        rows = []
        for d in result.detections:
            rows.append(
                {
                    "Class": d.class_name,
                    "Confidence": f"{d.confidence:.2f}",
                    "x_center": f"{d.x_center:.3f}",
                    "y_center": f"{d.y_center:.3f}",
                    "width": f"{d.width:.3f}",
                    "height": f"{d.height:.3f}",
                }
            )
        st.dataframe(rows, use_container_width=True)

    # Download processed image
    if cv2 is not None:
        success, encoded = cv2.imencode(".jpg", annotated)
        if success:
            st.download_button(
                label="⬇️ Download processed image",
                data=encoded.tobytes(),
                file_name=f"detected_{uploaded.name}",
                mime="image/jpeg",
            )

    # Class legend
    st.header("🏷️ Class map")
    for cid, name in sorted(class_map.items()):
        st.write(f"• [{cid}] {name}")

else:
    st.info("Upload an image to begin.")
    st.subheader("Available classes")
    for cid, name in sorted(class_map.items()):
        st.write(f"• [{cid}] {name}")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.caption(
    "Indian Traffic Intelligence — Vehicle and Pedestrian Detection. "
    "Dataset: Roboflow Universe Indian Traffic Detection v2 (CC BY 4.0). "
    "Built with PyTorch, Ultralytics YOLOv8, OpenCV, and Streamlit."
)

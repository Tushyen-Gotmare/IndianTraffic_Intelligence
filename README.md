# Indian Traffic Intelligence: Vehicle and Pedestrian Detection

A computer vision pipeline for detecting and classifying vehicles in Indian road traffic images, built with PyTorch, Ultralytics YOLOv8, OpenCV, and Streamlit. Developed as a research-oriented portfolio project for the **Computer Vision for Indian Traffic** internship track at **VISTA Lab, IISc**.

---

## 📋 Project Overview

This project detects and classifies road users in Indian traffic imagery. The pipeline covers the full ML lifecycle:

1. **Dataset ingestion & validation** — inspect, validate, and quality-check annotated traffic images
2. **Baseline detection** — run a pretrained YOLOv8n model and measure out-of-the-box performance
3. **Fine-tuning** — transfer learning on Indian traffic data using Ultralytics YOLO
4. **Evaluation** — mAP@50, mAP@50–95, precision, recall, F1, per-class metrics, error analysis
5. **Experimental analysis** — research questions answered from measured results
6. **Streamlit demo** — upload an image, run detection, view statistics, download results

## 🎯 Problem Statement

Indian traffic has unique characteristics: mixed vehicle types (cars, motorcycles, auto-rickshaws, buses, trucks), high density, occlusion, and varied lighting. Generic object detectors trained on Western datasets (e.g., COCO) often underperform on Indian traffic because:
- Class distributions differ (auto-rickshaws are rare in COCO, common in India)
- Object sizes and aspect ratios differ
- Crowded scenes and occlusion are more prevalent

This project quantifies how fine-tuning a lightweight YOLOv8n model on Indian traffic data improves detection performance, and analyzes which classes and scenarios are most challenging.

## 🚗 Dataset

### Source

The dataset used is the **Indian Traffic Detection v2** dataset from Roboflow Universe, manually downloaded and placed in `data/raw/`.

| Property | Value |
|---|---|
| **Project** | Indian Traffic Detection (Roboflow Universe) |
| **Version** | 2 |
| **License** | **CC BY 4.0** (attribution required) |
| **Total images** | 1,012 |
| **Total annotations** | 11,207 bounding boxes |
| **Format** | YOLOv8 (`class_id x_center y_center width height`, normalized 0–1) |
| **Splits** | Train: 710 / Valid: 202 / Test: 100 (predefined, no leakage) |
| **Preprocessing** | Auto-orientation, resize to 640×640 (stretch), no augmentation |

### Classes

| Class ID | Class Name | Box Count | Share |
|---|---|---|---|
| 0 | auto-rikshaw | 1,119 | 10.0% |
| 1 | bikes | 2,545 | 22.7% |
| 2 | bus | 897 | 8.0% |
| 3 | car | 6,416 | 57.3% |
| 4 | truck | 230 | 2.1% |

**Important limitation:** This dataset does **not** contain a "pedestrian" class. The project objective mentions pedestrians, but the available dataset covers only 5 vehicle classes. This is documented in the limitations section.

### Dataset Attribution

> Indian Traffic Detection v2, Roboflow Universe. Workspace: `ahsaniftekhar-work-gmail-com`. License: CC BY 4.0.
> URL: https://universe.roboflow.com/ahsaniftekhar-work-gmail-com/indian-traffic-detection-ggvlf/dataset/2

## 🏗️ System Architecture

```
indian-traffic-intelligence/
├── config.yaml              # Single source of truth (paths, classes, hyperparams)
├── requirements.txt         # Python dependencies
├── data/
│   ├── raw/                 # Manually downloaded dataset (read-only, gitignored)
│   ├── processed/           # Prepared YOLO splits + data.yaml (gitignored)
│   └── metadata/            # Inspection reports, QC reports, plots (gitignored)
├── src/
│   ├── utils.py             # Paths, config, logging, image I/O, box drawing
│   ├── dataset_inspector.py # Dataset layout detection, validation, visualization
│   ├── annotation_qc.py     # YOLO bbox validation, consistency checks
│   ├── data_prep.py         # Reproducible splits, leakage prevention, data.yaml
│   ├── predict.py           # TrafficDetector wrapper around Ultralytics YOLO
│   ├── baseline.py          # Pretrained YOLO inference + metrics
│   ├── train.py             # Fine-tuning, checkpoints, training settings
│   ├── evaluate.py          # mAP, P/R/F1, confusion, error analysis
│   └── analysis.py          # Research Q&A from measured results
├── streamlit_app/
│   └── app.py               # Upload → detect → stats → download demo
├── notebooks/               # Colab-ready notebooks (01_inspect … 06_analysis)
├── models/                  # Checkpoints (gitignored)
├── outputs/                 # Plots, results (gitignored)
├── README.md
└── experiment_report.md
```

## 🔧 Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd indian-traffic-intelligence

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # Linux/macOS
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

**Note:** `ultralytics` pulls in PyTorch. On a CPU-only laptop, this works fine for inference and testing. For training, use Google Colab's free GPU (see Training Instructions).

## 📁 Dataset Setup Instructions

1. **Download the dataset manually** from Roboflow Universe (or any YOLO-format Indian traffic dataset).
2. **Extract it into `data/raw/`** so that the structure looks like:
   ```
   data/raw/
   ├── train/images/   + train/labels/
   ├── valid/images/   + valid/labels/
   └── test/images/    + test/labels/
   ```
3. **Do not modify files in `data/raw/`** — it is treated as read-only.
4. **Update `config.yaml`** with your dataset's class map and paths if they differ.

### Dataset Ingestion Pipeline

Run the inspector to verify your dataset before training:

```bash
python -m src.dataset_inspector
python -m src.annotation_qc
python -m src.data_prep
```

This generates:
- `data/metadata/inspection_report.json` — full inspection report
- `data/metadata/class_distribution.png` — class balance chart
- `data/metadata/annotation_qc_report.json` — annotation quality results
- `data/processed/data.yaml` — Ultralytics-compatible dataset config
- `data/processed/{train,val,test}/` — prepared splits

## 🏷️ Annotation Format

Annotations use **YOLOv8 format**: one `.txt` file per image, each line:

```
<class_id> <x_center> <y_center> <width> <height>
```

- All values are **normalized to [0, 1]** relative to image width/height
- `class_id` is an integer index into `config.yaml`'s `class_map`
- Example: `3 0.483 0.554 0.103 0.205` → car at center (48.3%, 55.4%), size 10.3% × 20.5%

## 🏋️ Training Instructions

### CPU (for testing on your laptop)

```bash
python -m src.train
```

This fine-tunes `yolov8n.pt` on `data/processed/data.yaml` for the epochs in `config.yaml`. Saves checkpoints to `models/`.

### GPU (Google Colab free tier — recommended for training)

1. Upload the project to Google Colab (or clone from GitHub).
2. Enable GPU: Runtime → Change runtime type → T4 GPU.
3. Install dependencies: `pip install -r requirements.txt`
4. Prepare data: `python -m src.data_prep`
5. Train: `python -m src.train` (set `device: "0"` in config.yaml)
6. Download `models/train/weights/best.pt` when done.

Training settings are saved to `models/training_settings.json` for reproducibility.

## 📊 Evaluation Instructions

Evaluate a trained model on the test split:

```bash
python -m src.evaluate
```

This produces:
- `outputs/evaluation/evaluation_metrics.json` — mAP@50, mAP@50–95, P, R, F1
- `outputs/evaluation/evaluation_summary.png` — metrics bar chart
- `outputs/evaluation/per_class_ap50.png` — per-class AP@50
- `outputs/evaluation/error_analysis.json` — FP/FN, small objects, crowded scenes

Metrics computed:
- **mAP@50** and **mAP@50–95** (Ultralytics native)
- **Precision, Recall, F1** (micro-averaged and per-class)
- **False positive / false negative analysis**
- **Small object detection** (boxes < 1% of image area)
- **Crowded scene failure cases** (6+ GT objects per image)

## 🔍 Baseline Instructions

Run the pretrained YOLOv8n model without fine-tuning to measure out-of-the-box performance:

```bash
python -m src.baseline
```

Outputs:
- `outputs/baseline/baseline_metrics.json` — class-matched and class-agnostic P/R/F1
- `outputs/baseline/predictions.json` — per-image predictions
- `outputs/baseline/sample_*.jpg` — visualized detections (GT in blue, predictions in green)

## 🖥️ Streamlit Demo Instructions

Launch the demonstration interface:

```bash
cd streamlit_app
streamlit run app.py
```

Features:
- Upload a traffic image (jpg, jpeg, png)
- Select a model (pretrained baseline or fine-tuned)
- Adjust confidence and IoU thresholds
- View detections with bounding boxes, class labels, confidence scores
- View detection statistics (counts by class, inference time)
- Download the processed image with detections

## 🧪 Experimental Results

All results below are **measured from actual experiments** — none are fabricated.

### Baseline (Pretrained YOLOv8n, COCO weights)

| Metric Set | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| **Class-agnostic** (IoU-only matching) | 0.583 | 0.763 | **0.661** | 836 | 599 | 260 |
| **Class-matched** (requires class ID match) | 0.472 | 0.618 | **0.535** | 677 | 758 | 419 |

**Per-class (class-matched):**

| Class | GT Boxes | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| car | 641 | 0.559 | 0.849 | 0.674 | 544 | 430 | 97 |
| bus | 89 | 0.365 | 0.854 | 0.512 | 76 | 132 | 13 |
| bikes | 252 | 0.407 | 0.147 | 0.216 | 37 | 54 | 215 |
| truck | 21 | 0.124 | 0.952 | 0.219 | 20 | 142 | 1 |
| auto-rikshaw | 93 | 0.000 | 0.000 | 0.000 | 0 | 0 | 93 |

**Finding:** The pretrained model detects objects in Indian traffic well (76.3% class-agnostic recall) and classifies them reasonably after COCO→dataset class mapping (53.5% class-matched F1). `auto-rikshaw` scores 0.0 because COCO has no auto-rikshaw class — this is expected and highlights why fine-tuning on Indian-specific data is essential.

**Note on class IDs:** The pretrained YOLOv8n uses COCO class IDs (car=2, motorcycle=3, bus=5, truck=7). Our dataset uses custom IDs (car=3, bikes=1, bus=2, truck=4). The pipeline applies a COCO→dataset class mapping so baseline metrics are computed fairly. Without this mapping, class-matched F1 would be ~0.04 due to complete class ID misalignment.

### Class Distribution & Imbalance

The dataset is imbalanced: car (57.3%) vs truck (2.1%) — a ~28:1 ratio. Trucks are expected to be the hardest class to detect after fine-tuning.

### Research Questions & Answers

| Question | Answer (from measured results) |
|---|---|
| How does fine-tuning affect performance? | See `outputs/analysis/` after running `python -m src.analysis` |
| Which classes are hardest? | Expected: truck (fewest boxes) |
| How does class imbalance affect performance? | Lower AP for rare classes (truck, bus) |
| What scenes produce most errors? | Crowded scenes, small/distant objects |
| How do annotation inconsistencies affect quality? | QC report shows 0 issues in this dataset |

Run `python -m src.analysis` to generate the full analysis from your actual baseline + evaluation results.

## ⚠️ Limitations

1. **No pedestrian class:** The dataset lacks pedestrian annotations, despite the project objective mentioning them.
2. **Small dataset:** 1,012 images is modest for deep learning; results may not generalize to all Indian traffic scenarios.
3. **Single source:** Data comes from one Roboflow Universe dataset; diversity across cities/lighting is limited.
4. **Hardware:** Training on an 8 GB RAM laptop without GPU is impractical; Google Colab free GPU is recommended.
5. **Class mismatch:** Baseline uses COCO-pretrained weights with different class IDs; class-agnostic metrics are reported to handle this honestly.

## 🔮 Future Improvements

- Add a dataset with pedestrian class (e.g., combine multiple Indian traffic datasets)
- Test YOLOv8s/m (small/medium) for better accuracy vs. speed trade-off
- Add test-time augmentation (TTA) for improved robustness
- Deploy as a lightweight edge model (OpenVINO, TensorRT, ONNX)
- Add video inference support for traffic camera feeds
- Cross-city evaluation (different Indian cities have different traffic patterns)

## 📚 References

1. Ultralytics YOLOv8: https://github.com/ultralytics/ultralytics
2. Roboflow Universe - Indian Traffic Detection: https://universe.roboflow.com/ahsaniftekhar-work-gmail-com/indian-traffic-detection-ggvlf
3. Redmon et al., "You Only Look Once: Unified, Real-Time Object Detection" (YOLO)
4. CC BY 4.0 License: https://creativecommons.org/licenses/by/4.0/

---

## 📄 License

This project code is open-source. The dataset is licensed under **CC BY 4.0** — attribution is required when using the dataset.

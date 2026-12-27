# Indian Traffic Intelligence: Vehicle Detection

> A computer vision pipeline for detecting and classifying vehicles in Indian road traffic images using YOLOv8n. Built as a research-oriented portfolio project for the **Computer Vision for Indian Traffic** internship track at **VISTA Lab, IISc**.

[![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4+-orange.svg)](https://pytorch.org)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-nano-green.svg)](https://github.com/ultralytics/ultralytics)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

## 🖥️ Live Demo

See the Streamlit demo in action:

| Upload & Detection | Detection Statistics |
|:---:|:---:|
| ![Streamlit Demo - Upload & Detection](./assets/screenshot-2026-12-27-170100.png) | ![Streamlit Demo - Statistics](./assets/screenshot-2026-12-27-170145.png) |

*Left: Upload a traffic image and view detections with bounding boxes, class labels, and confidence scores. Right: Detection statistics by class, inference time, and download button.*

---

##  Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Motivation](#motivation)
- [Dataset](#dataset)
- [System Architecture](#system-architecture)
- [Installation](#installation)
- [Dataset Setup](#dataset-setup)
- [Usage](#usage)
- [Experimental Results](#experimental-results)
- [Error Analysis](#error-analysis)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [License & Attribution](#license--attribution)
- [References](#references)

---

##  Overview

**Indian Traffic Intelligence** is an end-to-end object detection pipeline that identifies and classifies vehicles in Indian road traffic imagery. The project covers the full ML lifecycle:

1. **Dataset ingestion & validation** — inspect, validate, and quality-check annotated traffic images
2. **Baseline detection** — measure out-of-the-box performance of a COCO-pretrained YOLOv8n model
3. **Fine-tuning** — transfer learning on Indian traffic data using Ultralytics YOLO
4. **Evaluation** — mAP@50, mAP@50–95, precision, recall, F1, per-class metrics, error analysis
5. **Experimental analysis** — research questions answered from measured results
6. **Streamlit demo** — upload an image, run detection, view statistics, download results

All reported results are **measured from actual experiments** — none are fabricated or estimated.

---

##  Problem Statement

Indian traffic has unique characteristics that differ significantly from Western datasets:

| Characteristic | Indian Traffic | COCO / Western Datasets |
|---|---|---|
| Vehicle mix | Cars, bikes, buses, trucks, auto-rickshaws | Mostly cars, trucks, buses |
| Density | High, crowded scenes | Moderate |
| Occlusion | Frequent | Less common |
| Auto-rickshaws | Common | Absent |

Generic object detectors trained on COCO often underperform on Indian traffic because:
- Class distributions differ (auto-rickshaws are rare/absent in COCO)
- Object sizes, aspect ratios, and densities differ
- Crowded scenes and occlusion are more prevalent

This project quantifies how fine-tuning a lightweight YOLOv8n model on Indian traffic data improves detection performance, and analyzes which classes and scenarios are most challenging.

---

##  Motivation

- Build a complete, reproducible CV pipeline suitable for academic review
- Demonstrate practical skills in PyTorch, YOLO, dataset preparation, and model evaluation
- Create a portfolio-ready project aligned with the IISc VISTA Lab internship track
- Operate within hardware constraints (8 GB RAM laptop, no dedicated GPU, free tools only)

---

##  Dataset

The **Indian Traffic Detection v2** dataset from Roboflow Universe was manually downloaded and placed in `data/raw/`.

| Property | Value |
|---|---|
| Source | Roboflow Universe |
| License | **CC BY 4.0** (attribution required) |
| Total images | 1,012 |
| Total bounding boxes | 11,207 |
| Format | YOLOv8 (`class_id x_center y_center width height`, normalized 0–1) |
| Splits | Train: 710 / Valid: 202 / Test: 100 (predefined, no leakage) |
| Preprocessing | Auto-orientation, resize to 640×640 (stretch), no augmentation |

### Class Distribution

| Class ID | Class Name | Box Count | Share |
|---|---|---|---|
| 3 | car | 6,416 | 57.3% |
| 1 | bikes | 2,545 | 22.7% |
| 2 | bus | 897 | 8.0% |
| 0 | auto-rikshaw | 1,119 | 10.0% |
| 4 | truck | 230 | 2.1% |

**Important limitation:** This dataset does **not** contain a pedestrian class. Trucks are the rarest class (~2.1%), expected to be hardest to detect due to class imbalance (~28:1 car-to-truck ratio).

### Dataset Attribution

> Indian Traffic Detection v2, Roboflow Universe. Workspace: `ahsaniftekhar-work-gmail-com`. License: CC BY 4.0.
> URL: https://universe.roboflow.com/ahsaniftekhar-work-gmail-com/indian-traffic-detection-ggvlf/dataset/2

---

##  System Architecture

### Data Flow Diagram

The diagram below shows the complete end to end pipeline from raw dataset ingestion to Streamlit demonstration:

<div align="center">
<img src="./assets/data_flow.png" alt="System Data Flow" width="400"/>
</div>

**Pipeline stages:**

| Stage | Component | Description |
|---|---|---|
| 1 | Dataset Ingestion | Inspect, validate, and quality-check annotated traffic images |
| 2 | Baseline Detection | Measure out-of-the-box performance of COCO-pretrained YOLOv8n |
| 3 | Fine-Tuning | Transfer learning on Indian traffic data using Ultralytics YOLO |
| 4 | Evaluation | mAP@50, mAP@50–95, precision, recall, F1, per-class metrics |
| 5 | Analysis | Research questions answered from measured results |
| 6 | Streamlit Demo | Upload → detect → view statistics → download |

---

### Project Directory Structure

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
├── notebooks/               # Colab-ready notebooks
├── models/                  # Checkpoints (gitignored)
├── outputs/                 # Plots, results (gitignored)
├── README.md
└── experiment_report.md
```

---

##  Installation

```bash
# Clone the repository
git clone https://github.com/Tushyen-Gotmare/IndianTraffic_Intelligence.git
cd IndianTraffic_Intelligence

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # Linux/macOS
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

**Note:** `ultralytics` pulls in PyTorch. On a CPU-only laptop, this works fine for inference and testing. For training, use Google Colab's free GPU (see Training Instructions).

---

##  Dataset Setup Instructions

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

---

##  Annotation Format

Annotations use **YOLOv8 format**: one `.txt` file per image, each line:

```
<class_id> <x_center> <y_center> <width> <height>
```

- All values are **normalized to [0, 1]** relative to image width/height
- `class_id` is an integer index into `config.yaml`'s `class_map`
- Example: `3 0.483 0.554 0.103 0.205` → car at center (48.3%, 55.4%), size 10.3% × 20.5%

---

##  Usage Instructions

### Baseline Detection (CPU, no fine-tuning)

Run the pretrained YOLOv8n model without fine-tuning to measure out-of-the-box performance:

```bash
python -m src.baseline
```

Outputs:
- `outputs/baseline/baseline_metrics.json` — class-matched and class-agnostic P/R/F1
- `outputs/baseline/predictions.json` — per-image predictions
- `outputs/baseline/sample_*.jpg` — visualized detections (GT in blue, predictions in green)

### Fine-Tuning (Training)

**CPU (for testing on your laptop):**

```bash
python -m src.train
```

**GPU (Google Colab free tier — recommended):**

1. Enable GPU: Runtime → Change runtime type → T4 GPU
2. Upload project to Colab (or clone from GitHub)
3. Install dependencies: `pip install -r requirements.txt`
4. Prepare data: `python -m src.data_prep`
5. Train: `python -m src.train` (set `device: "0"` in config.yaml)
6. Download `models/train/weights/best.pt` when done

Training settings are saved to `models/training_settings.json` for reproducibility.

### Model Evaluation

Evaluate a trained model on the test split:

```bash
python -m src.evaluate
```

Produces:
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

### Experimental Analysis

Run analysis to answer research questions from measured results:

```bash
python -m src.analysis
```

Outputs:
- `outputs/analysis/experimental_analysis.json`
- `outputs/analysis/class_difficulty.png`

### Streamlit Demo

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

---

##  Experimental Results

All results below are **measured from actual experiments** — none are fabricated.

### Baseline (Pretrained YOLOv8n, COCO Weights)

Run on the 100-image test split. Two metrics are reported:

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

**Class ID alignment:** The pretrained YOLOv8n uses COCO class IDs (car=2, motorcycle=3, bus=5, truck=7). Our dataset uses custom IDs (car=3, bikes=1, bus=2, truck=4). The pipeline applies a COCO→dataset class mapping so baseline metrics are computed fairly. Without this mapping, class-matched F1 would be ~0.04 due to complete class ID misalignment.

### Fine-Tuned Model

*Results populated after running `python -m src.train` (Google Colab GPU) and `python -m src.evaluate`.*

| Metric | Value |
|---|---|
| mAP@50 | [measured after training] |
| mAP@50–95 | [measured after training] |
| Precision | [measured after training] |
| Recall | [measured after training] |
| F1 | [measured after training] |

### Per-Class Performance (Expected After Fine-Tuning)

| Class | Boxes in Dataset | Expected Difficulty | AP@50 (measured) |
|---|---|---|---|
| car | 6,416 | Lowest (most examples) | [measured] |
| bikes | 2,545 | Low-medium | [measured] |
| auto-rikshaw | 1,119 | Medium | [measured] |
| bus | 897 | Medium-high | [measured] |
| truck | 230 | Highest (fewest examples) | [measured] |

---

##  Error Analysis

*Populated after running `python -m src.evaluate`.*

| Analysis Type | What It Reveals |
|---|---|
| False positives by class | Which classes trigger most false alarms |
| False negatives by class | Which classes are most often missed |
| Small objects (<1% image area) | Detection quality for distant/small vehicles |
| Crowded scenes (6+ objects) | Performance degradation in dense traffic |

---

##  Limitations

1. **No pedestrian class:** The dataset lacks pedestrian annotations, despite the project objective mentioning them.
2. **Small dataset:** 1,012 images is modest for deep learning; results may not generalize to all Indian traffic scenarios.
3. **Single source:** Data comes from one Roboflow Universe dataset; diversity across cities/lighting is limited.
4. **Hardware:** Training on an 8 GB RAM laptop without GPU is impractical; Google Colab free GPU is recommended.
5. **Class mismatch:** Baseline uses COCO-pretrained weights with different class IDs; class-agnostic metrics are reported to handle this honestly.
6. **Model size:** YOLOv8n (nano) was chosen for lightweight inference; larger models (YOLOv8s/m) would improve accuracy at the cost of speed.

---

##  Future Work

- Add a dataset with pedestrian class (e.g., combine multiple Indian traffic datasets)
- Test YOLOv8s/m (small/medium) for better accuracy vs. speed trade-off
- Add test-time augmentation (TTA) for improved robustness
- Deploy as a lightweight edge model (OpenVINO, TensorRT, ONNX)
- Add video inference support for traffic camera feeds
- Cross-city evaluation (different Indian cities have different traffic patterns)
- Active learning loop for continuous dataset improvement

---

##  License & Attribution

### Project Code

This project code is open-source.

### Dataset

The **Indian Traffic Detection v2** dataset is licensed under **CC BY 4.0** — attribution is required when using the dataset.

> Indian Traffic Detection v2, Roboflow Universe. Workspace: `ahsaniftekhar-work-gmail-com`. License: CC BY 4.0.
> URL: https://universe.roboflow.com/ahsaniftekhar-work-gmail-com/indian-traffic-detection-ggvlf/dataset/2

---

##  References

1. Ultralytics YOLOv8: https://github.com/ultralytics/ultralytics
2. Roboflow Universe - Indian Traffic Detection: https://universe.roboflow.com/ahsaniftekhar-work-gmail-com/indian-traffic-detection-ggvlf
3. Redmon et al., "You Only Look Once: Unified, Real-Time Object Detection" (YOLO)
4. CC BY 4.0 License: https://creativecommons.org/licenses/by/4.0/

---

##  Author

**Tushyen Gotmare** — Early-career ML Engineer  
Portfolio project for IISc VISTA Lab Computer Vision for Indian Traffic internship track

---

*Built with PyTorch, Ultralytics YOLOv8, OpenCV, and Streamlit. All results measured from actual experiments — none fabricated.*
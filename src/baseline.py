"""Baseline object detection using a pretrained YOLO model.

Runs inference on the test split (and optional sample images) without fine-tuning,
measures baseline performance when ground-truth annotations are available, and
saves prediction results and visualizations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import matplotlib.pyplot as plt

from .predict import TrafficDetector
from .utils import (
    ensure_dir,
    image_dimensions,
    list_images,
    list_labels,
    load_config,
    read_image,
    save_json,
    save_plot,
    setup_logging,
    stem,
    draw_boxes,
)

logger = setup_logging()


def _parse_yolo_label(label_path: Path) -> List[Dict[str, Any]]:
    """Parse a YOLO label file into a list of ground-truth box dicts."""
    gts: List[Dict[str, Any]] = []
    try:
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(parts[0])
                cx, cy, w, h = (float(p) for p in parts[1:])
                gts.append(
                    {
                        "class_id": cls_id,
                        "x_center": cx,
                        "y_center": cy,
                        "width": w,
                        "height": h,
                    }
                )
    except Exception:
        pass
    return gts


def _iou_xywh_norm(box_a: Dict[str, float], box_b: Dict[str, float]) -> float:
    """IoU between two normalized (cx, cy, w, h) boxes."""
    ax1 = box_a["x_center"] - box_a["width"] / 2
    ay1 = box_a["y_center"] - box_a["height"] / 2
    ax2 = box_a["x_center"] + box_a["width"] / 2
    ay2 = box_a["y_center"] + box_a["height"] / 2

    bx1 = box_b["x_center"] - box_b["width"] / 2
    by1 = box_b["y_center"] - box_b["height"] / 2
    bx2 = box_b["x_center"] + box_b["width"] / 2
    by2 = box_b["y_center"] + box_b["height"] / 2

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    area_a = max(0.0, box_a["width"] * box_a["height"])
    area_b = max(0.0, box_b["width"] * box_b["height"])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def evaluate_predictions(
    detections: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]],
    class_map: Dict[int, str],
    iou_threshold: float = 0.45,
    conf_threshold: float = 0.25,
) -> Dict[str, Any]:
    """Compute precision/recall/F1 per class from detections vs ground truths.

    Uses greedy matching: each detection matched to at most one ground truth and
    vice versa, by highest IoU above threshold.
    """
    # Filter detections by confidence
    dets = [d for d in detections if d.get("confidence", 0) >= conf_threshold]

    per_class: Dict[int, Dict[str, int]] = {
        cid: {"tp": 0, "fp": 0, "fn": 0} for cid in class_map.keys()
    }

    for cid in class_map.keys():
        cls_dets = [d for d in dets if d.get("class_id") == cid]
        cls_gts = [g for g in ground_truths if g.get("class_id") == cid]

        # Sort detections by confidence descending
        cls_dets.sort(key=lambda d: d.get("confidence", 0), reverse=True)

        gt_matched = [False] * len(cls_gts)

        for det in cls_dets:
            best_iou = 0.0
            best_gt_idx = -1
            for gt_idx, gt in enumerate(cls_gts):
                if gt_matched[gt_idx]:
                    continue
                iou = _iou_xywh_norm(det, gt)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            if best_gt_idx >= 0 and best_iou >= iou_threshold:
                per_class[cid]["tp"] += 1
                gt_matched[best_gt_idx] = True
            else:
                per_class[cid]["fp"] += 1

        per_class[cid]["fn"] = sum(1 for m in gt_matched if not m)

    # Compute metrics
    class_metrics: Dict[str, Any] = {}
    total_tp = total_fp = total_fn = 0
    for cid, counts in per_class.items():
        tp = counts["tp"]
        fp = counts["fp"]
        fn = counts["fn"]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        total_tp += tp
        total_fp += fp
        total_fn += fn
        class_metrics[class_map.get(cid, f"class_{cid}")] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": len([g for g in ground_truths if g.get("class_id") == cid]),
        }

    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if (micro_precision + micro_recall) > 0
        else 0.0
    )

    return {
        "per_class": class_metrics,
        "micro": {
            "precision": round(micro_precision, 4),
            "recall": round(micro_recall, 4),
            "f1": round(micro_f1, 4),
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
        },
        "iou_threshold": iou_threshold,
        "conf_threshold": conf_threshold,
    }


def evaluate_predictions_class_agnostic(
    detections: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]],
    iou_threshold: float = 0.45,
    conf_threshold: float = 0.25,
) -> Dict[str, Any]:
    """Class-agnostic precision/recall/F1: match detections to GT by IoU only.

    Useful for a pretrained model whose class IDs do not align with the dataset
    (e.g. COCO pretrained weights vs custom Indian traffic classes). Measures
    detection capability regardless of classification.
    """
    dets = [d for d in detections if d.get("confidence", 0) >= conf_threshold]
    dets.sort(key=lambda d: d.get("confidence", 0), reverse=True)

    gt_matched = [False] * len(ground_truths)
    tp = fp = 0

    for det in dets:
        best_iou = 0.0
        best_gt_idx = -1
        for gt_idx, gt in enumerate(ground_truths):
            if gt_matched[gt_idx]:
                continue
            iou = _iou_xywh_norm(det, gt)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        if best_gt_idx >= 0 and best_iou >= iou_threshold:
            tp += 1
            gt_matched[best_gt_idx] = True
        else:
            fp += 1

    fn = sum(1 for m in gt_matched if not m)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": len(ground_truths),
        "iou_threshold": iou_threshold,
        "conf_threshold": conf_threshold,
        "note": "Class-agnostic: matches by IoU only, ignores class ID.",
    }


def run_baseline(
    config_path: str | Path = "config.yaml",
    model_path: Optional[str | Path] = None,
    output_dir: str | Path = "outputs/baseline",
) -> Dict[str, Any]:
    """Run baseline detection on the test split and compute metrics.

    Args:
        config_path: Path to config.yaml.
        model_path: Path to a pretrained YOLO model (default: config training.model).
        output_dir: Directory to save results and visualizations.

    Returns:
        Dictionary with metrics and result paths.
    """
    config = load_config(config_path)
    ds_cfg = config.get("dataset", {})
    inf_cfg = config.get("inference", {})
    class_map = ds_cfg.get("class_map", {})
    conf_threshold = inf_cfg.get("conf_threshold", 0.25)
    iou_threshold = inf_cfg.get("iou_threshold", 0.45)
    max_samples = config.get("visualization", {}).get("max_samples_to_plot", 12)

    model_path = model_path or config.get("training", {}).get("model", "yolov8n.pt")
    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    detector = TrafficDetector(
        model_path=model_path,
        class_map=class_map,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )

    # Use the test split from processed data if available, otherwise raw test
    test_img_dir = Path("data/processed/test/images")
    test_lbl_dir = Path("data/processed/test/labels")
    if not test_img_dir.exists():
        test_img_dir = Path(ds_cfg["data_raw"]) / "test" / "images"
        test_lbl_dir = Path(ds_cfg["data_raw"]) / "test" / "labels"

    images = list_images(test_img_dir, tuple(ds_cfg.get("image_extensions", (".jpg", ".jpeg", ".png"))))

    all_results: List[Dict[str, Any]] = []
    all_detections: List[Dict[str, Any]] = []
    all_ground_truths: List[Dict[str, Any]] = []

    sample_count = 0
    for img_path in images:
        lbl_path = test_lbl_dir / (stem(img_path) + ".txt")
        gts = _parse_yolo_label(lbl_path) if lbl_path.exists() else []

        result = detector.predict(img_path)
        all_ground_truths.extend(gts)

        for d in result.detections:
            all_detections.append(
                {
                    "class_id": d.class_id,
                    "class_name": d.class_name,
                    "confidence": d.confidence,
                    "x_center": d.x_center,
                    "y_center": d.y_center,
                    "width": d.width,
                    "height": d.height,
                    "image": stem(img_path),
                }
            )

        all_results.append(
            {
                "image": stem(img_path),
                "image_path": str(img_path),
                "num_detections": result.num_detections,
                "inference_time_ms": result.inference_time_ms,
                "detections": [
                    {
                        "class_id": d.class_id,
                        "class_name": d.class_name,
                        "confidence": d.confidence,
                    }
                    for d in result.detections
                ],
            }
        )

        # Visualize first `max_samples` images with ground truth + predictions
        if sample_count < max_samples:
            img = read_image(img_path)
            if img is not None:
                # Draw ground truth in blue
                gt_boxes = [
                    {
                        "class_id": g["class_id"],
                        "x_center": g["x_center"],
                        "y_center": g["y_center"],
                        "width": g["width"],
                        "height": g["height"],
                    }
                    for g in gts
                ]
                img_gt = draw_boxes(img, gt_boxes, class_map, color=(255, 0, 0))

                # Draw predictions in green
                pred_boxes = [
                    {
                        "class_id": d.class_id,
                        "x_center": d.x_center,
                        "y_center": d.y_center,
                        "width": d.width,
                        "height": d.height,
                        "confidence": d.confidence,
                    }
                    for d in result.detections
                ]
                img_both = draw_boxes(img_gt, pred_boxes, class_map, color=(0, 255, 0))

                save_path = output_dir / f"sample_{sample_count:02d}_{stem(img_path)}.jpg"
                cv2.imwrite(str(save_path), img_both)
                sample_count += 1

    # Compute metrics
    metrics = evaluate_predictions(
        all_detections, all_ground_truths, class_map,
        iou_threshold=iou_threshold, conf_threshold=conf_threshold,
    )

    # Class-agnostic metrics (IoU-only matching, ignores class ID mismatch)
    class_agnostic = evaluate_predictions_class_agnostic(
        all_detections, all_ground_truths,
        iou_threshold=iou_threshold, conf_threshold=conf_threshold,
    )
    metrics["class_agnostic"] = class_agnostic

    # Save results
    ensure_dir(output_dir)
    save_json(all_results, output_dir / "predictions.json")
    save_json(metrics, output_dir / "baseline_metrics.json")

    # Plot per-class metrics
    _plot_baseline_metrics(metrics, output_dir)

    logger.info(
        "Baseline complete: class-agnostic P=%.3f R=%.3f F1=%.3f | "
        "class-matched micro P=%.3f R=%.3f F1=%.3f | %d images, %d detections",
        class_agnostic["precision"], class_agnostic["recall"], class_agnostic["f1"],
        metrics["micro"]["precision"], metrics["micro"]["recall"], metrics["micro"]["f1"],
        len(images), len(all_detections),
    )

    return {
        "metrics": metrics,
        "class_agnostic": class_agnostic,
        "num_images": len(images),
        "num_detections": len(all_detections),
        "output_dir": str(output_dir),
        "predictions_json": str(output_dir / "predictions.json"),
        "metrics_json": str(output_dir / "baseline_metrics.json"),
    }


def _plot_baseline_metrics(metrics: Dict[str, Any], output_dir: Path) -> None:
    """Plot per-class precision/recall/F1 from baseline metrics."""
    per_class = metrics.get("per_class", {})
    if not per_class:
        return

    classes = list(per_class.keys())
    precision = [per_class[c]["precision"] for c in classes]
    recall = [per_class[c]["recall"] for c in classes]
    f1 = [per_class[c]["f1"] for c in classes]

    x = range(len(classes))
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.25
    ax.bar([i - width for i in x], precision, width, label="Precision", color="#4c78a8")
    ax.bar(x, recall, width, label="Recall", color="#f58518")
    ax.bar([i + width for i in x], f1, width, label="F1", color="#e45756")
    ax.set_xticks(list(x))
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Baseline Per-Class Metrics (Pretrained YOLOv8n)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1)
    save_plot(fig, output_dir / "baseline_per_class_metrics.png")
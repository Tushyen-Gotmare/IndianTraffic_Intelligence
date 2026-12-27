"""Model evaluation: mAP, precision/recall/F1, confusion matrix, error analysis.

Computes Ultralytics-native validation metrics (mAP@50, mAP@50-95) plus
custom per-class metrics and error analysis (false positives, false negatives,
small objects, crowded scenes). All results are computed on the test split.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

from .baseline import _iou_xywh_norm, _parse_yolo_label, evaluate_predictions
from .predict import COCO_TO_DATASET_CLASS_MAP, TrafficDetector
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
)

logger = setup_logging()


def evaluate_model(
    config_path: str | Path = "config.yaml",
    model_path: Optional[str | Path] = None,
    data_yaml: Optional[str | Path] = None,
    output_dir: str | Path = "outputs/evaluation",
) -> Dict[str, Any]:
    """Run full evaluation on the test split.

    Args:
        config_path: Path to config.yaml.
        model_path: Path to trained model (default: models/train/weights/best.pt,
            falling back to config training.model).
        data_yaml: Path to data.yaml (default: data/processed/data.yaml).
        output_dir: Directory to save evaluation results.

    Returns:
        Dictionary with evaluation metrics and result paths.
    """
    from ultralytics import YOLO

    config = load_config(config_path)
    ds_cfg = config.get("dataset", {})
    inf_cfg = config.get("inference", {})
    class_map = ds_cfg.get("class_map", {})

    model_path = model_path or (
        "models/train/weights/best.pt"
        if Path("models/train/weights/best.pt").exists()
        else config.get("training", {}).get("model", "yolov8n.pt")
    )
    data_yaml = data_yaml or config["paths"]["data_processed"] + "/data.yaml"

    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    class_map = ds_cfg.get("class_map", {})
    num_dataset_classes = len(class_map)

    # 1. Ultralytics native validation (mAP@50, mAP@50-95, per-class)
    # Only valid when the model's class count matches the dataset class count.
    # For a pretrained COCO model (80 classes) vs our 5-class dataset, this would
    # produce incorrect results due to class index mismatch. In that case we fall
    # back to our custom TrafficDetector-based evaluation below.
    model = YOLO(str(model_path))
    model_class_count = getattr(model.model, "nc", None)

    metrics: Dict[str, Any] = {
        "map50": 0.0,
        "map50_95": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "per_class": {},
        "val_used": False,
    }

    if model_class_count == num_dataset_classes:
        val_results = model.val(data=str(data_yaml), split="test", verbose=False)
        metrics["map50"] = float(val_results.box.map50) if hasattr(val_results.box, "map50") else 0.0
        metrics["map50_95"] = float(val_results.box.map) if hasattr(val_results.box, "map") else 0.0
        metrics["precision"] = float(val_results.box.mp) if hasattr(val_results.box, "mp") else 0.0
        metrics["recall"] = float(val_results.box.mr) if hasattr(val_results.box, "mr") else 0.0
        metrics["val_used"] = True
        if metrics["precision"] + metrics["recall"] > 0:
            metrics["f1"] = 2 * metrics["precision"] * metrics["recall"] / (
                metrics["precision"] + metrics["recall"]
            )

        # Per-class AP if available
        try:
            class_ap = val_results.box.ap  # array per class
            class_ap50 = val_results.box.ap50
            for i, cid in enumerate(sorted(class_map.keys())):
                name = class_map.get(cid, f"class_{cid}")
                metrics["per_class"][name] = {
                    "ap50": float(class_ap50[i]) if i < len(class_ap50) else 0.0,
                    "ap50_95": float(class_ap[i]) if i < len(class_ap) else 0.0,
                }
        except Exception as exc:
            logger.warning("Could not extract per-class AP: %s", exc)
    else:
        logger.warning(
            "Model has %d classes but dataset has %d. Skipping Ultralytics val(); "
            "using custom TrafficDetector-based evaluation instead.",
            model_class_count, num_dataset_classes,
        )

    # 2. Custom error analysis + per-class metrics on test images
    # Uses TrafficDetector with COCO->dataset class mapping for pretrained models.
    custom_metrics = _run_custom_evaluation(
        model_path=str(model_path),
        data_yaml=str(data_yaml),
        class_map=class_map,
        output_dir=output_dir,
        conf_threshold=inf_cfg.get("conf_threshold", 0.25),
        iou_threshold=inf_cfg.get("iou_threshold", 0.45),
    )

    # Merge: if Ultralytics val was used, keep its mAP; otherwise use custom metrics
    if not metrics["val_used"]:
        metrics.update({
            "map50": custom_metrics.get("map50", 0.0),
            "map50_95": custom_metrics.get("map50_95", 0.0),
            "precision": custom_metrics.get("precision", 0.0),
            "recall": custom_metrics.get("recall", 0.0),
            "f1": custom_metrics.get("f1", 0.0),
        })
    metrics["per_class"] = custom_metrics.get("per_class", metrics.get("per_class", {}))
    metrics["error_analysis"] = custom_metrics.get("error_analysis", {})

    # 3. Save results
    save_json(metrics, output_dir / "evaluation_metrics.json")
    _plot_evaluation(metrics, output_dir)

    logger.info(
        "Evaluation complete: mAP50=%.3f mAP50-95=%.3f P=%.3f R=%.3f F1=%.3f (val_used=%s)",
        metrics["map50"], metrics["map50_95"], metrics["precision"],
        metrics["recall"], metrics["f1"], metrics["val_used"],
    )

    return {
        "metrics": metrics,
        "output_dir": str(output_dir),
        "metrics_json": str(output_dir / "evaluation_metrics.json"),
    }


def _run_custom_evaluation(
    model_path: str,
    data_yaml: str,
    class_map: Dict[int, str],
    output_dir: Path,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    max_images: int = 50,
) -> Dict[str, Any]:
    """Custom evaluation using TrafficDetector with COCO->dataset class mapping.

    Works for both pretrained COCO models (with class mapping) and fine-tuned
    models (without class mapping). Computes precision/recall/F1 per class
    and error analysis.
    """
    import yaml

    from .baseline import _iou_xywh_norm, _parse_yolo_label, evaluate_predictions

    with open(data_yaml, "r", encoding="utf-8") as f:
        dy = yaml.safe_load(f)

    yaml_dir = Path(data_yaml).resolve().parent
    test_img_dir = (yaml_dir / dy["test"]).resolve()
    test_lbl_dir = test_img_dir.parent / "labels"

    images = list_images(test_img_dir, (".jpg", ".jpeg", ".png"))
    if max_images and len(images) > max_images:
        images = images[:max_images]

    # Use TrafficDetector with COCO->dataset mapping for pretrained models
    detector = TrafficDetector(
        model_path=model_path,
        class_map=class_map,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        coco_to_dataset_map=COCO_TO_DATASET_CLASS_MAP,
    )

    all_detections: List[Dict[str, Any]] = []
    all_ground_truths: List[Dict[str, Any]] = []

    false_positives: List[Dict[str, Any]] = []
    false_negatives: List[Dict[str, Any]] = []
    small_object_detections: List[Dict[str, Any]] = []
    crowded_scene_errors: List[Dict[str, Any]] = []

    for img_path in images:
        lbl_path = test_lbl_dir / (stem(img_path) + ".txt")
        gts = _parse_yolo_label(lbl_path) if lbl_path.exists() else []

        result = detector.predict(img_path)
        dets = result.detections

        # Count GT per image for crowded-scene detection
        num_gt = len(gts)
        is_crowded = num_gt >= 6  # 6+ objects = crowded

        # Match detections to GT (class-aware, using mapped class IDs)
        gt_matched = [False] * len(gts)
        for d in dets:
            best_iou = 0.0
            best_gt_idx = -1
            for gt_idx, gt in enumerate(gts):
                if gt_matched[gt_idx]:
                    continue
                iou = _iou_xywh_norm(
                    {"x_center": d.x_center, "y_center": d.y_center,
                     "width": d.width, "height": d.height},
                    gt,
                )
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            if best_gt_idx >= 0 and best_iou >= iou_threshold:
                gt_matched[best_gt_idx] = True
                # Small object analysis on matched GT
                gt = gts[best_gt_idx]
                if gt["width"] * gt["height"] < 0.01:  # < 1% of image area
                    small_object_detections.append(
                        {
                            "image": stem(img_path),
                            "class": class_map.get(d.class_id, str(d.class_id)),
                            "iou": round(best_iou, 3),
                            "gt_area": round(gt["width"] * gt["height"], 4),
                        }
                    )
            else:
                false_positives.append(
                    {
                        "image": stem(img_path),
                        "class": class_map.get(d.class_id, str(d.class_id)),
                        "confidence": round(d.confidence, 3),
                        "crowded": is_crowded,
                    }
                )

        for gt_idx, matched in enumerate(gt_matched):
            if not matched:
                gt = gts[gt_idx]
                false_negatives.append(
                    {
                        "image": stem(img_path),
                        "class": class_map.get(gt["class_id"], str(gt["class_id"])),
                        "gt_area": round(gt["width"] * gt["height"], 4),
                        "crowded": is_crowded,
                    }
                )
                if is_crowded:
                    crowded_scene_errors.append(
                        {
                            "image": stem(img_path),
                            "class": class_map.get(gt["class_id"], str(gt["class_id"])),
                            "gt_area": round(gt["width"] * gt["height"], 4),
                        }
                    )

        # Collect detections and GTs for class-aware metrics
        for d in dets:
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
        all_ground_truths.extend(gts)

    # Compute class-aware precision/recall/F1
    class_metrics = evaluate_predictions(
        all_detections, all_ground_truths, class_map,
        iou_threshold=iou_threshold, conf_threshold=conf_threshold,
    )

    micro = class_metrics["micro"]
    per_class = class_metrics["per_class"]

    # Aggregate error analysis
    fp_by_class: Dict[str, int] = {}
    for fp in false_positives:
        fp_by_class[fp["class"]] = fp_by_class.get(fp["class"], 0) + 1

    fn_by_class: Dict[str, int] = {}
    for fn in false_negatives:
        fn_by_class[fn["class"]] = fn_by_class.get(fn["class"], 0) + 1

    crowded_fn = sum(1 for fn in false_negatives if fn["crowded"])
    crowded_fp = sum(1 for fp in false_positives if fp["crowded"])

    small_obj_count = len(small_object_detections)
    small_obj_avg_iou = (
        round(sum(o["iou"] for o in small_object_detections) / small_obj_count, 3)
        if small_obj_count > 0 else 0.0
    )

    error_analysis = {
        "false_positives": {
            "total": len(false_positives),
            "by_class": fp_by_class,
            "in_crowded_scenes": crowded_fp,
            "examples": false_positives[:10],
        },
        "false_negatives": {
            "total": len(false_negatives),
            "by_class": fn_by_class,
            "in_crowded_scenes": crowded_fn,
            "examples": false_negatives[:10],
        },
        "small_objects": {
            "count": small_obj_count,
            "avg_iou": small_obj_avg_iou,
            "examples": small_object_detections[:10],
        },
        "crowded_scenes": {
            "fn_in_crowded": crowded_fn,
            "fp_in_crowded": crowded_fp,
            "examples": crowded_scene_errors[:10],
        },
    }

    return {
        "precision": micro["precision"],
        "recall": micro["recall"],
        "f1": micro["f1"],
        "per_class": per_class,
        "error_analysis": error_analysis,
        # mAP not computed in custom eval; left as 0.0 unless val_used
        "map50": 0.0,
        "map50_95": 0.0,
    }


def _plot_evaluation(metrics: Dict[str, Any], output_dir: Path) -> None:
    """Plot evaluation summary charts."""
    # mAP bar
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(["mAP@50", "mAP@50-95", "Precision", "Recall", "F1"],
           [metrics["map50"], metrics["map50_95"],
            metrics["precision"], metrics["recall"], metrics["f1"]],
           color=["#4c78a8", "#f58518", "#e45756", "#72b7b2", "#54a24b"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Evaluation Metrics (Test Split)")
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate([metrics["map50"], metrics["map50_95"],
                           metrics["precision"], metrics["recall"], metrics["f1"]]):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center")
    save_plot(fig, output_dir / "evaluation_summary.png")

    # Per-class AP50
    per_class = metrics.get("per_class", {})
    if per_class:
        classes = list(per_class.keys())
        ap50 = [per_class[c].get("ap50", 0.0) for c in classes]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(classes, ap50, color="#4c78a8")
        ax.set_ylabel("AP@50")
        ax.set_title("Per-Class AP@50 (Test Split)")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.3)
        save_plot(fig, output_dir / "per_class_ap50.png")
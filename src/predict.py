"""Shared inference helpers for YOLO object detection.

Wraps Ultralytics YOLO so baseline, training, evaluation, and the Streamlit demo
can all reuse the same prediction logic with consistent confidence/IoU handling.

COCO pretrained models output COCO class IDs (0-79). Our Indian traffic dataset
uses custom class IDs (0-4). This module maps COCO class IDs to dataset class IDs
so that pretrained-model predictions can be evaluated against our ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from .utils import draw_boxes, image_dimensions, load_config, read_image

try:
    from ultralytics.engine.results import Results
except Exception:  # pragma: no cover - ultralytics version differences
    Results = Any  # type: ignore

# COCO class ID -> dataset class ID mapping for pretrained YOLOv8n (COCO weights).
# Only classes present in both COCO and our dataset are mapped.
# COCO classes not in our dataset (e.g. person, auto-rikshaw has no COCO equivalent)
# are excluded; detections of those classes are skipped during evaluation.
COCO_TO_DATASET_CLASS_MAP: Dict[int, int] = {
    2: 3,   # COCO car     -> dataset car (3)
    3: 1,   # COCO motorcycle -> dataset bikes (1)
    5: 2,   # COCO bus     -> dataset bus (2)
    7: 4,   # COCO truck   -> dataset truck (4)
    # COCO 0 (person) is not mapped: our dataset has no pedestrian class
    # Auto-rikshaw (dataset 0) has no COCO equivalent
}


@dataclass
class Detection:
    """A single detected object."""
    class_id: int          # Dataset class ID (after COCO->dataset mapping)
    class_name: str
    confidence: float
    x_center: float   # normalized 0-1
    y_center: float   # normalized 0-1
    width: float      # normalized 0-1
    height: float     # normalized 0-1
    x1: float         # normalized 0-1
    y1: float         # normalized 0-1
    x2: float         # normalized 0-1
    y2: float         # normalized 0-1


@dataclass
class PredictionResult:
    """Result of running inference on a single image."""
    image_path: str
    image_width: int
    image_height: int
    detections: List[Detection] = field(default_factory=list)
    num_detections: int = 0
    inference_time_ms: Optional[float] = None


class TrafficDetector:
    """Wrapper around a YOLO model for Indian traffic detection."""

    def __init__(
        self,
        model_path: str | Path,
        class_map: Optional[Dict[int, str]] = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: str = "auto",
        coco_to_dataset_map: Optional[Dict[int, int]] = None,
    ):
        self.model_path = str(model_path)
        self.class_map = class_map or {}
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        # Resolve 'auto' to a concrete device
        if self.device == "auto":
            try:
                import torch
                self.device = "0" if torch.cuda.is_available() else "cpu"
            except Exception:
                self.device = "cpu"
        # COCO -> dataset class ID mapping (None = use raw model class IDs)
        self.coco_to_dataset_map = coco_to_dataset_map or COCO_TO_DATASET_CLASS_MAP
        self.model = YOLO(str(model_path))

    @classmethod
    def from_config(
        cls,
        config_path: str | Path = "config.yaml",
        model_path: Optional[str | Path] = None,
    ) -> "TrafficDetector":
        """Build a detector from config.yaml."""
        config = load_config(config_path)
        model_path = model_path or config["training"]["model"]
        inf_cfg = config.get("inference", {})
        ds_cfg = config.get("dataset", {})
        return cls(
            model_path=model_path,
            class_map=ds_cfg.get("class_map", {}),
            conf_threshold=inf_cfg.get("conf_threshold", 0.25),
            iou_threshold=inf_cfg.get("iou_threshold", 0.45),
            device=config.get("training", {}).get("device", "auto"),
            coco_to_dataset_map=COCO_TO_DATASET_CLASS_MAP,
        )

    def predict(
        self,
        image: str | Path | np.ndarray,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ) -> PredictionResult:
        """Run inference on an image.

        Args:
            image: Path to image file or a BGR numpy array.
            conf_threshold: Override confidence threshold.
            iou_threshold: Override IoU threshold.

        Returns:
            PredictionResult with detections.
        """
        conf = conf_threshold if conf_threshold is not None else self.conf_threshold
        iou = iou_threshold if iou_threshold is not None else self.iou_threshold

        if isinstance(image, (str, Path)):
            image_path = str(image)
            img = read_image(image_path)
            if img is None:
                raise ValueError(f"Cannot read image: {image_path}")
            h, w = img.shape[:2]
        else:
            img = image
            image_path = "<array>"
            h, w = img.shape[:2]

        import time

        start = time.perf_counter()
        results = self.model(
            img,
            conf=conf,
            iou=iou,
            device=self.device,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        detections: List[Detection] = []
        res = results[0]
        if res.boxes is not None:
            for box in res.boxes:
                coco_cls_id = int(box.cls.item())
                # Map COCO class ID to dataset class ID
                # If using a fine-tuned model (no COCO mapping needed), coco_to_dataset_map
                # will be None or empty, so we use the raw class ID.
                if self.coco_to_dataset_map:
                    cls_id = self.coco_to_dataset_map.get(coco_cls_id)
                    if cls_id is None:
                        # Class not in our dataset (e.g. COCO person, sports ball, etc.)
                        continue
                else:
                    cls_id = coco_cls_id
                conf_val = float(box.conf.item())
                # Ultralytics returns xyxy in absolute pixels; normalize to 0-1
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                cx_abs = (x1 + x2) / 2.0
                cy_abs = (y1 + y2) / 2.0
                bw_abs = x2 - x1
                bh_abs = y2 - y1
                cx = cx_abs / w
                cy = cy_abs / h
                bw = bw_abs / w
                bh = bh_abs / h
                detections.append(
                    Detection(
                        class_id=cls_id,
                        class_name=self.class_map.get(cls_id, f"class_{cls_id}"),
                        confidence=conf_val,
                        x_center=cx,
                        y_center=cy,
                        width=bw,
                        height=bh,
                        x1=x1 / w,
                        y1=y1 / h,
                        x2=x2 / w,
                        y2=y2 / h,
                    )
                )

        return PredictionResult(
            image_path=image_path,
            image_width=w,
            image_height=h,
            detections=detections,
            num_detections=len(detections),
            inference_time_ms=elapsed_ms,
        )

    def predict_and_draw(
        self,
        image: str | Path | np.ndarray,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ) -> Tuple[np.ndarray, PredictionResult]:
        """Run inference and draw boxes on the image.

        Returns:
            (annotated_bgr_image, PredictionResult)
        """
        if isinstance(image, (str, Path)):
            img = read_image(image)
            if img is None:
                raise ValueError(f"Cannot read image: {image}")
        else:
            img = image

        result = self.predict(image, conf_threshold=conf_threshold, iou_threshold=iou_threshold)

        boxes = [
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
        annotated = draw_boxes(img, boxes, self.class_map)
        return annotated, result

    def count_by_class(self, result: PredictionResult) -> Dict[str, int]:
        """Count detections per class name."""
        counts: Dict[str, int] = {}
        for d in result.detections:
            counts[d.class_name] = counts.get(d.class_name, 0) + 1
        return counts
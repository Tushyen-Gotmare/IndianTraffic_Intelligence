"""Model fine-tuning with Ultralytics YOLO.

Fine-tunes a lightweight pretrained YOLO model on the prepared dataset using
transfer learning. Supports configurable training parameters, checkpoint saving,
CPU execution for testing, and GPU training via Google Colab.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from .utils import ensure_dir, load_config, save_json, setup_logging

logger = setup_logging()


def train_model(
    config_path: str | Path = "config.yaml",
    data_yaml: Optional[str | Path] = None,
    model_path: Optional[str | Path] = None,
    epochs: Optional[int] = None,
    batch: Optional[int] = None,
    img_size: Optional[int] = None,
    device: Optional[str] = None,
    output_dir: str | Path = "models",
) -> Dict[str, Any]:
    """Fine-tune a YOLO model on the prepared dataset.

    Args:
        config_path: Path to config.yaml.
        data_yaml: Path to data.yaml (default: data/processed/data.yaml).
        model_path: Pretrained model to fine-tune (default: config training.model).
        epochs: Number of training epochs (default: config training.epochs).
        batch: Batch size (default: config training.batch).
        img_size: Image size (default: config training.img_size).
        device: Device string ("cpu", "0", "auto", ...). Default: config training.device.
        output_dir: Directory to save checkpoints.

    Returns:
        Dictionary with training results and best model path.
    """
    from ultralytics import YOLO

    config = load_config(config_path)
    train_cfg = config.get("training", {})

    data_yaml = data_yaml or config["paths"]["data_processed"] + "/data.yaml"
    model_path = model_path or train_cfg.get("model", "yolov8n.pt")
    epochs = epochs or train_cfg.get("epochs", 50)
    batch = batch or train_cfg.get("batch", 16)
    img_size = img_size or train_cfg.get("img_size", 640)
    device = device or train_cfg.get("device", "auto")

    # Resolve 'auto' to a concrete device (YOLO does not accept 'auto' on CPU-only systems)
    if device == "auto":
        try:
            import torch
            device = "0" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"

    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    logger.info(
        "Starting fine-tuning: model=%s, epochs=%d, batch=%d, img_size=%d, device=%s",
        model_path, epochs, batch, img_size, device,
    )

    model = YOLO(str(model_path))

    # Record training settings for reproducibility
    settings = {
        "model": str(model_path),
        "data_yaml": str(data_yaml),
        "epochs": epochs,
        "batch": batch,
        "img_size": img_size,
        "device": device,
        "augment": train_cfg.get("augment", True),
        "seed": train_cfg.get("seed", 42),
    }
    save_json(settings, output_dir / "training_settings.json")
    logger.info("Training settings saved to %s", output_dir / "training_settings.json")

    # Train
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        batch=batch,
        imgsz=img_size,
        device=device,
        project=str(output_dir),
        name="train",
        exist_ok=True,
        verbose=True,
    )

    # Determine best model path
    best_model = output_dir / "train" / "weights" / "best.pt"
    last_model = output_dir / "train" / "weights" / "last.pt"

    train_result: Dict[str, Any] = {
        "settings": settings,
        "best_model": str(best_model) if best_model.exists() else None,
        "last_model": str(last_model) if last_model.exists() else None,
        "output_dir": str(output_dir / "train"),
    }

    # Extract metrics from results if available
    try:
        metrics = results.results_dict
        train_result["metrics"] = {k: float(v) for k, v in metrics.items()}
    except Exception as exc:
        logger.warning("Could not extract training metrics: %s", exc)
        train_result["metrics"] = {}

    save_json(train_result, output_dir / "training_result.json")
    logger.info("Fine-tuning complete. Best model: %s", train_result["best_model"])
    return train_result


def export_model(
    model_path: str | Path = "models/train/weights/best.pt",
    export_format: str = "onnx",
    output_dir: str | Path = "models",
) -> str:
    """Export a trained model to another format (e.g., ONNX) for deployment."""
    from ultralytics import YOLO

    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    model = YOLO(str(model_path))
    exported = model.export(format=export_format, output_dir=str(output_dir))
    logger.info("Model exported to %s", exported)
    return str(exported)
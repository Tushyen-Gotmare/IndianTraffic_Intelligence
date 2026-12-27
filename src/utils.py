"""Shared utilities: paths, config loading, logging, and visualization helpers."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure and return a module logger."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger("indian_traffic")


def load_config(config_path: str | Path = "config.yaml") -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (including parents) if it does not exist."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def list_images(
    directory: str | Path,
    extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"),
) -> List[Path]:
    """Recursively list image files in a directory."""
    directory = Path(directory)
    if not directory.exists():
        return []
    return sorted(
        [p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in extensions]
    )


def list_labels(
    directory: str | Path,
    extensions: Tuple[str, ...] = (".txt",),
) -> List[Path]:
    """Recursively list label/annotation files in a directory."""
    directory = Path(directory)
    if not directory.exists():
        return []
    return sorted(
        [p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in extensions]
    )


def stem(path: str | Path) -> str:
    """Return the file stem (name without extension)."""
    return Path(path).stem


def save_json(data: Dict[str, Any], path: str | Path) -> None:
    """Save a dictionary as a JSON file."""
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def load_json(path: str | Path) -> Dict[str, Any]:
    """Load a JSON file into a dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def timestamp() -> str:
    """Return a compact timestamp string."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def read_image(path: str | Path) -> Optional[np.ndarray]:
    """Read an image with OpenCV. Returns None if the file is unreadable/corrupt."""
    try:
        img = cv2.imread(str(path))
        if img is None:
            return None
        return img
    except Exception:
        return None


def image_dimensions(path: str | Path) -> Optional[Tuple[int, int]]:
    """Return (width, height) of an image, or None if unreadable."""
    img = read_image(path)
    if img is None:
        return None
    height, width = img.shape[:2]
    return width, height


def draw_boxes(
    image: np.ndarray,
    boxes: List[Dict[str, Any]],
    class_map: Dict[int, str],
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    """Draw bounding boxes and class labels on an image (BGR). Returns a copy."""
    out = image.copy()
    h, w = out.shape[:2]
    for box in boxes:
        cls = int(box.get("class_id", -1))
        label = class_map.get(cls, f"class_{cls}")
        conf = box.get("confidence", None)

        # Accept either normalized (cx, cy, w, h) or absolute (x1, y1, x2, y2)
        if "x_center" in box:
            cx = float(box["x_center"]) * w
            cy = float(box["y_center"]) * h
            bw = float(box["width"]) * w
            bh = float(box["height"]) * h
            x1 = int(cx - bw / 2)
            y1 = int(cy - bh / 2)
            x2 = int(cx + bw / 2)
            y2 = int(cy + bh / 2)
        else:
            x1 = int(box["x1"] * w)
            y1 = int(box["y1"] * h)
            x2 = int(box["x2"] * w)
            y2 = int(box["y2"] * h)

        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))

        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        text = label if conf is None else f"{label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 4)), (x1 + tw, y1), color, -1)
        cv2.putText(out, text, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    return out


def save_plot(fig: plt.Figure, path: str | Path) -> None:
    """Save a matplotlib figure to disk, creating parent directories."""
    path = Path(path)
    ensure_dir(path.parent)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
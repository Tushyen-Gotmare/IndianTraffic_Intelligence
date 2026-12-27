"""Dataset inspection: detect layout, validate integrity, analyze distribution, visualize samples.

This module is dataset-agnostic: it inspects whatever is placed in data/raw/ without
assuming structure, classes, or annotation format until the files are actually read.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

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


@dataclass
class ImageIssue:
    """A single issue found on an image file."""
    path: str
    issue: str
    severity: str  # "error" or "warning"


@dataclass
class LabelIssue:
    """A single issue found in a label file."""
    path: str
    line_no: Optional[int]
    issue: str
    severity: str


@dataclass
class InspectionReport:
    """Complete inspection report for a dataset."""
    dataset_root: str
    splits: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    total_images: int = 0
    total_labels: int = 0
    total_boxes: int = 0
    class_distribution: Dict[int, int] = field(default_factory=dict)
    class_names: Dict[int, str] = field(default_factory=dict)
    image_issues: List[ImageIssue] = field(default_factory=list)
    label_issues: List[LabelIssue] = field(default_factory=list)
    missing_labels: List[str] = field(default_factory=list)
    missing_images: List[str] = field(default_factory=list)
    duplicates: List[Tuple[str, str]] = field(default_factory=list)
    annotation_format_detected: str = "unknown"
    has_predefined_splits: bool = False


def _parse_yolo_line(line: str, line_no: int, label_path: str) -> List[LabelIssue]:
    """Validate a single YOLO annotation line: class cx cy w h, all normalized."""
    issues: List[LabelIssue] = []
    parts = line.strip().split()
    if len(parts) != 5:
        issues.append(LabelIssue(
            path=str(label_path), line_no=line_no,
            issue=f"Expected 5 values, got {len(parts)}",
            severity="error",
        ))
        return issues
    try:
        cls_id = int(parts[0])
        cx, cy, w, h = (float(p) for p in parts[1:])
    except ValueError:
        issues.append(LabelIssue(
            path=str(label_path), line_no=line_no,
            issue="Non-numeric values in annotation line",
            severity="error",
        ))
        return issues
    if cls_id < 0:
        issues.append(LabelIssue(
            path=str(label_path), line_no=line_no,
            issue=f"Negative class_id: {cls_id}",
            severity="error",
        ))
    if not (0.0 <= cx <= 1.0):
        issues.append(LabelIssue(
            path=str(label_path), line_no=line_no,
            issue=f"x_center out of [0,1]: {cx}",
            severity="error",
        ))
    if not (0.0 <= cy <= 1.0):
        issues.append(LabelIssue(
            path=str(label_path), line_no=line_no,
            issue=f"y_center out of [0,1]: {cy}",
            severity="error",
        ))
    if not (0.0 < w <= 1.0):
        issues.append(LabelIssue(
            path=str(label_path), line_no=line_no,
            issue=f"width out of (0,1]: {w}",
            severity="error",
        ))
    if not (0.0 < h <= 1.0):
        issues.append(LabelIssue(
            path=str(label_path), line_no=line_no,
            issue=f"height out of (0,1]: {h}",
            severity="error",
        ))
    return issues


def _detect_layout(root: Path) -> Tuple[bool, List[str]]:
    """Detect whether the dataset has predefined train/valid/test splits.

    Returns (has_predefined_splits, split_names).
    """
    split_names: List[str] = []
    for candidate in ("train", "valid", "val", "test"):
        if (root / candidate / "images").is_dir():
            split_names.append(candidate)
    return len(split_names) > 0, split_names


def inspect_dataset(
    config_path: str | Path = "config.yaml",
    output_dir: str | Path = "data/metadata",
) -> InspectionReport:
    """Run a full inspection of the dataset in data/raw/.

    Args:
        config_path: Path to config.yaml.
        output_dir: Directory to write the JSON report and plots.

    Returns:
        InspectionReport with all findings.
    """
    config = load_config(config_path)
    ds_cfg = config["dataset"]
    root = Path(config["paths"]["data_raw"])
    class_map: Dict[int, str] = ds_cfg.get("class_map", {})
    img_exts = tuple(ds_cfg.get("image_extensions", (".jpg", ".jpeg", ".png")))
    lbl_exts = tuple(ds_cfg.get("label_extensions", (".txt",)))

    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    report = InspectionReport(
        dataset_root=str(root),
        class_names=dict(class_map),
        annotation_format_detected=ds_cfg.get("annotation_format", "unknown"),
    )

    has_splits, split_names = _detect_layout(root)
    report.has_predefined_splits = has_splits

    if not has_splits:
        # Treat the whole root as a single "all" split
        split_names = ["all"]

    all_image_stems: List[str] = []
    seen_stems: Dict[str, str] = {}  # stem -> first path

    for split in split_names:
        split_report: Dict[str, Any] = {}
        images_dir = root / split / "images"
        labels_dir = root / split / "labels"

        images = list_images(images_dir, img_exts) if images_dir.exists() else []
        labels = list_labels(labels_dir, lbl_exts) if labels_dir.exists() else []

        split_report["num_images"] = len(images)
        split_report["num_labels"] = len(labels)
        split_report["images_dir"] = str(images_dir) if images_dir.exists() else None
        split_report["labels_dir"] = str(labels_dir) if labels_dir.exists() else None

        # Build stem sets
        image_stems = {stem(p): p for p in images}
        label_stems = {stem(p): p for p in labels}

        # Missing labels / missing images
        missing_labels = [str(image_stems[s]) for s in image_stems if s not in label_stems]
        missing_images = [str(label_stems[s]) for s in label_stems if s not in image_stems]
        split_report["missing_labels"] = missing_labels
        split_report["missing_images"] = missing_images

        report.missing_labels.extend(missing_labels)
        report.missing_images.extend(missing_images)

        # Image integrity checks
        image_issues: List[ImageIssue] = []
        dims: List[Tuple[str, int, int]] = []
        for img_path in images:
            dim = image_dimensions(img_path)
            if dim is None:
                image_issues.append(ImageIssue(
                    path=str(img_path), issue="Unreadable or corrupt image",
                    severity="error",
                ))
                continue
            w, h = dim
            dims.append((str(img_path), w, h))
            all_image_stems.append(stem(img_path))
            if stem(img_path) in seen_stems:
                report.duplicates.append((seen_stems[stem(img_path)], str(img_path)))
            else:
                seen_stems[stem(img_path)] = str(img_path)
        split_report["image_issues"] = [i.__dict__ for i in image_issues]
        report.image_issues.extend(image_issues)

        # Dimension summary
        if dims:
            ws = [d[1] for d in dims]
            hs = [d[2] for d in dims]
            split_report["image_widths"] = {"min": min(ws), "max": max(ws), "mean": round(np.mean(ws), 1)}
            split_report["image_heights"] = {"min": min(hs), "max": max(hs), "mean": round(np.mean(hs), 1)}

        # Label validation + class distribution
        label_issues: List[LabelIssue] = []
        class_counts: Counter = Counter()
        total_boxes = 0
        for lbl_path in labels:
            try:
                with open(lbl_path, "r", encoding="utf-8") as f:
                    lines = f.readlines()
            except Exception as exc:
                label_issues.append(LabelIssue(
                    path=str(lbl_path), line_no=None,
                    issue=f"Cannot read file: {exc}", severity="error",
                ))
                continue
            if not any(l.strip() for l in lines):
                # Empty label file - valid (image with no objects) but worth noting
                pass
            for line_no, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                issues = _parse_yolo_line(line, line_no, lbl_path)
                label_issues.extend(issues)
                # Parse class id for distribution (only if line is well-formed)
                parts = line.strip().split()
                if len(parts) == 5:
                    try:
                        cls_id = int(parts[0])
                        class_counts[cls_id] += 1
                        total_boxes += 1
                    except ValueError:
                        pass

        split_report["label_issues"] = [i.__dict__ for i in label_issues]
        split_report["class_distribution"] = dict(class_counts)
        split_report["total_boxes"] = total_boxes
        report.label_issues.extend(label_issues)
        report.total_boxes += total_boxes

        # Store split report (use "val" alias for "valid")
        report.splits[split] = split_report

    report.total_images = len(all_image_stems)
    report.total_labels = report.total_images  # will be corrected below if mismatch
    # Count actual label files across splits
    label_file_count = sum(
        1 for split in split_names
        for _ in list_labels(root / split / "labels", lbl_exts)
        if (root / split / "labels").exists()
    )
    report.total_labels = label_file_count

    # Aggregate class distribution across all splits
    agg: Counter = Counter()
    for split_report in report.splits.values():
        for cls_id, count in split_report.get("class_distribution", {}).items():
            agg[int(cls_id)] += count
    report.class_distribution = dict(agg)

    # Save JSON report
    report_path = output_dir / "inspection_report.json"
    save_json({
        "dataset_root": report.dataset_root,
        "annotation_format_detected": report.annotation_format_detected,
        "has_predefined_splits": report.has_predefined_splits,
        "splits": report.splits,
        "total_images": report.total_images,
        "total_labels": report.total_labels,
        "total_boxes": report.total_boxes,
        "class_distribution": report.class_distribution,
        "class_names": report.class_names,
        "num_image_issues": len(report.image_issues),
        "num_label_issues": len(report.label_issues),
        "missing_labels": report.missing_labels,
        "missing_images": report.missing_images,
        "duplicates": report.duplicates,
    }, report_path)
    logger.info("Inspection report saved to %s", report_path)

    # Generate visualizations
    _plot_class_distribution(report, output_dir)
    _plot_split_summary(report, output_dir)

    return report


def _plot_class_distribution(report: InspectionReport, output_dir: Path) -> None:
    """Plot class distribution bar chart."""
    if not report.class_distribution:
        return
    class_ids = sorted(report.class_distribution.keys())
    counts = [report.class_distribution[cid] for cid in class_ids]
    names = [report.class_names.get(cid, f"class_{cid}") for cid in class_ids]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, counts, color="#4c78a8", edgecolor="black")
    ax.set_ylabel("Number of bounding boxes")
    ax.set_xlabel("Class")
    ax.set_title("Class Distribution (All Splits)")
    ax.tick_params(axis="x", rotation=30)
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                str(cnt), ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    save_plot(fig, output_dir / "class_distribution.png")


def _plot_split_summary(report: InspectionReport, output_dir: Path) -> None:
    """Plot images per split."""
    splits = list(report.splits.keys())
    img_counts = [report.splits[s].get("num_images", 0) for s in splits]
    lbl_counts = [report.splits[s].get("num_labels", 0) for s in splits]

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(splits))
    width = 0.35
    ax.bar(x - width / 2, img_counts, width, label="Images", color="#4c78a8")
    ax.bar(x + width / 2, lbl_counts, width, label="Labels", color="#f58518")
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylabel("Count")
    ax.set_title("Images and Labels per Split")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    save_plot(fig, output_dir / "split_summary.png")


def print_summary(report: InspectionReport) -> None:
    """Print a human-readable summary of the inspection report."""
    print("\n" + "=" * 60)
    print("DATASET INSPECTION SUMMARY")
    print("=" * 60)
    print(f"Dataset root: {report.dataset_root}")
    print(f"Annotation format: {report.annotation_format_detected}")
    print(f"Predefined splits: {report.has_predefined_splits}")
    print(f"Total images: {report.total_images}")
    print(f"Total label files: {report.total_labels}")
    print(f"Total bounding boxes: {report.total_boxes}")
    print()
    print("Per-split summary:")
    for split, sr in report.splits.items():
        print(f"  {split}: {sr.get('num_images', 0)} images, "
              f"{sr.get('num_labels', 0)} labels, {sr.get('total_boxes', 0)} boxes")
    print()
    print("Class distribution:")
    for cid in sorted(report.class_distribution.keys()):
        name = report.class_names.get(cid, f"class_{cid}")
        print(f"  [{cid}] {name}: {report.class_distribution[cid]} boxes")
    print()
    print("Issues:")
    print(f"  Image issues: {len(report.image_issues)}")
    print(f"  Label issues: {len(report.label_issues)}")
    print(f"  Missing labels: {len(report.missing_labels)}")
    print(f"  Missing images: {len(report.missing_images)}")
    print(f"  Duplicate images: {len(report.duplicates)}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    import sys

    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    report = inspect_dataset(config_path=config_path)
    print_summary(report)
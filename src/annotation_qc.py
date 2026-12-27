"""Annotation quality control for YOLO-format bounding boxes.

Validates normalized coordinates, class id ranges, line formatting, and cross-checks
annotations against the declared class map. Does not modify any original files.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .utils import ensure_dir, list_labels, load_config, save_json, setup_logging

logger = setup_logging()


@dataclass
class AnnotationIssue:
    """A single annotation quality issue."""
    label_path: str
    line_no: int
    class_id: Optional[int]
    issue_type: str
    description: str
    severity: str  # "error" or "warning"


@dataclass
class AnnotationQCReport:
    """Result of annotation quality control."""
    label_files_checked: int = 0
    total_annotations: int = 0
    valid_annotations: int = 0
    issues: List[AnnotationIssue] = field(default_factory=list)
    class_ids_seen: Dict[int, int] = field(default_factory=dict)
    empty_label_files: List[str] = field(default_factory=list)
    pass_qc: bool = True


def validate_label_file(
    label_path: Path,
    class_map: Dict[int, str],
) -> Tuple[int, int, List[AnnotationIssue]]:
    """Validate a single YOLO label file.

    Returns:
        (num_annotations, num_valid, issues)
    """
    issues: List[AnnotationIssue] = []
    num_ann = 0
    num_valid = 0

    try:
        with open(label_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception as exc:
        issues.append(AnnotationIssue(
            label_path=str(label_path), line_no=0, class_id=None,
            issue_type="file_read_error",
            description=f"Cannot read file: {exc}", severity="error",
        ))
        return 0, 0, issues

    if not any(line.strip() for line in lines):
        return 0, 0, issues  # Empty label file is valid (no objects)

    for line_no, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        num_ann += 1

        if len(parts) != 5:
            issues.append(AnnotationIssue(
                label_path=str(label_path), line_no=line_no, class_id=None,
                issue_type="malformed_line",
                description=f"Expected 5 values, got {len(parts)}",
                severity="error",
            ))
            continue

        try:
            cls_id = int(parts[0])
            cx, cy, w, h = (float(p) for p in parts[1:])
        except ValueError:
            issues.append(AnnotationIssue(
                label_path=str(label_path), line_no=line_no, class_id=None,
                issue_type="non_numeric",
                description="Non-numeric values in annotation line",
                severity="error",
            ))
            continue

        # Track class ids seen
        valid_so_far = True

        if cls_id < 0 or cls_id not in class_map:
            issues.append(AnnotationIssue(
                label_path=str(label_path), line_no=line_no, class_id=cls_id,
                issue_type="invalid_class_id",
                description=f"Class id {cls_id} not in class map {sorted(class_map.keys())}",
                severity="error",
            ))
            valid_so_far = False

        if not (0.0 <= cx <= 1.0):
            issues.append(AnnotationIssue(
                label_path=str(label_path), line_no=line_no, class_id=cls_id,
                issue_type="coordinate_out_of_range",
                description=f"x_center={cx} outside [0,1]",
                severity="error",
            ))
            valid_so_far = False
        if not (0.0 <= cy <= 1.0):
            issues.append(AnnotationIssue(
                label_path=str(label_path), line_no=line_no, class_id=cls_id,
                issue_type="coordinate_out_of_range",
                description=f"y_center={cy} outside [0,1]",
                severity="error",
            ))
            valid_so_far = False
        if not (0.0 < w <= 1.0):
            issues.append(AnnotationIssue(
                label_path=str(label_path), line_no=line_no, class_id=cls_id,
                issue_type="coordinate_out_of_range",
                description=f"width={w} outside (0,1]",
                severity="error",
            ))
            valid_so_far = False
        if not (0.0 < h <= 1.0):
            issues.append(AnnotationIssue(
                label_path=str(label_path), line_no=line_no, class_id=cls_id,
                issue_type="coordinate_out_of_range",
                description=f"height={h} outside (0,1]",
                severity="error",
            ))
            valid_so_far = False

        if valid_so_far:
            num_valid += 1

    return num_ann, num_valid, issues


def run_annotation_qc(
    config_path: str | Path = "config.yaml",
    output_dir: str | Path = "data/metadata",
) -> AnnotationQCReport:
    """Run annotation quality control across all label files in data/raw/.

    Args:
        config_path: Path to config.yaml.
        output_dir: Directory to write the QC report JSON.

    Returns:
        AnnotationQCReport with all findings.
    """
    config = load_config(config_path)
    ds_cfg = config["dataset"]
    root = Path(config["paths"]["data_raw"])
    class_map = ds_cfg.get("class_map", {})
    lbl_exts = tuple(ds_cfg.get("label_extensions", (".txt",)))

    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    report = AnnotationQCReport()

    # Collect all label files across all possible split folders
    label_files: List[Path] = []
    for split in ("train", "valid", "val", "test"):
        labels_dir = root / split / "labels"
        if labels_dir.exists():
            label_files.extend(list_labels(labels_dir, lbl_exts))
    # Also check root-level labels folder (flat layout)
    root_labels = root / "labels"
    if root_labels.exists():
        label_files.extend(list_labels(root_labels, lbl_exts))

    # De-duplicate
    seen = set()
    unique_labels = []
    for lf in label_files:
        if lf not in seen:
            seen.add(lf)
            unique_labels.append(lf)

    report.label_files_checked = len(unique_labels)

    for label_path in unique_labels:
        num_ann, num_valid, issues = validate_label_file(label_path, class_map)
        report.total_annotations += num_ann
        report.valid_annotations += num_valid
        report.issues.extend(issues)

        # Track class ids
        try:
            with open(label_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        try:
                            cid = int(parts[0])
                            report.class_ids_seen[cid] = report.class_ids_seen.get(cid, 0) + 1
                        except ValueError:
                            pass
        except Exception:
            pass

    report.pass_qc = (len(report.issues) == 0)

    # Save report
    save_json({
        "label_files_checked": report.label_files_checked,
        "total_annotations": report.total_annotations,
        "valid_annotations": report.valid_annotations,
        "invalid_annotations": report.total_annotations - report.valid_annotations,
        "pass_qc": report.pass_qc,
        "class_ids_seen": report.class_ids_seen,
        "empty_label_files": report.empty_label_files,
        "issues": [
            {
                "label_path": i.label_path,
                "line_no": i.line_no,
                "class_id": i.class_id,
                "issue_type": i.issue_type,
                "description": i.description,
                "severity": i.severity,
            }
            for i in report.issues
        ],
    }, output_dir / "annotation_qc_report.json")

    logger.info("Annotation QC complete: %d/%d annotations valid, %d issues",
                report.valid_annotations, report.total_annotations, len(report.issues))
    return report


def print_qc_summary(report: AnnotationQCReport) -> None:
    """Print a human-readable QC summary."""
    print("\n" + "=" * 60)
    print("ANNOTATION QUALITY CONTROL REPORT")
    print("=" * 60)
    print(f"Label files checked: {report.label_files_checked}")
    print(f"Total annotations: {report.total_annotations}")
    print(f"Valid annotations: {report.valid_annotations}")
    print(f"Invalid annotations: {report.total_annotations - report.valid_annotations}")
    print(f"Pass QC: {report.pass_qc}")
    print(f"Class ids seen: {dict(sorted(report.class_ids_seen.items()))}")
    print(f"Total issues: {len(report.issues)}")
    if report.issues:
        print("\nFirst 10 issues:")
        for i in report.issues[:10]:
            print(f"  {i.label_path}:{i.line_no} | {i.issue_type} | {i.description}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    import sys

    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    report = run_annotation_qc(config_path=config_path)
    print_qc_summary(report)
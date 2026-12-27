"""Experimental analysis: answer research questions from measured results.

Compares baseline vs fine-tuned performance, analyzes class difficulty, class
imbalance effects, and failure modes. All conclusions are drawn from actual
evaluation metrics — no fabricated results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt

from .utils import ensure_dir, load_config, save_json, setup_logging

logger = setup_logging()


def run_analysis(
    config_path: str | Path = "config.yaml",
    baseline_metrics_path: str | Path = "outputs/baseline/baseline_metrics.json",
    evaluation_metrics_path: str | Path = "outputs/evaluation/evaluation_metrics.json",
    output_dir: str | Path = "outputs/analysis",
) -> Dict[str, Any]:
    """Run experimental analysis comparing baseline vs fine-tuned results.

    Args:
        config_path: Path to config.yaml.
        baseline_metrics_path: Path to baseline metrics JSON.
        evaluation_metrics_path: Path to fine-tuned evaluation metrics JSON.
        output_dir: Directory to save analysis outputs.

    Returns:
        Dictionary with answers to research questions.
    """
    config = load_config(config_path)
    class_map = config.get("dataset", {}).get("class_map", {})

    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    # Load metrics (handle missing files gracefully)
    baseline = _load_json_optional(baseline_metrics_path)
    fine_tuned = _load_json_optional(evaluation_metrics_path)

    analysis: Dict[str, Any] = {
        "questions": {},
        "comparison": {},
    }

    # Q1: How does fine-tuning affect detection performance?
    if baseline and fine_tuned:
        b_micro = baseline.get("micro", {})
        f_metrics = fine_tuned.get("metrics", {})
        analysis["comparison"]["baseline_micro_f1"] = b_micro.get("f1")
        analysis["comparison"]["finetuned_f1"] = f_metrics.get("f1")
        analysis["comparison"]["baseline_map50"] = None  # baseline script computes P/R/F1, not mAP
        analysis["comparison"]["finetuned_map50"] = f_metrics.get("map50")
        analysis["comparison"]["finetuned_map50_95"] = f_metrics.get("map50_95")

        f1_change = None
        if b_micro.get("f1") is not None and f_metrics.get("f1") is not None:
            f1_change = round(f_metrics["f1"] - b_micro["f1"], 4)
        analysis["comparison"]["f1_change"] = f1_change

        # Per-class comparison
        b_per_class = baseline.get("per_class", {})
        f_per_class = f_metrics.get("per_class", {})
        class_comparison: Dict[str, Dict[str, Any]] = {}
        for cid in sorted(class_map.keys()):
            name = class_map.get(cid, f"class_{cid}")
            b = b_per_class.get(name, {})
            f = f_per_class.get(name, {})
            class_comparison[name] = {
                "baseline_f1": b.get("f1"),
                "finetuned_ap50": f.get("ap50"),
                "finetuned_ap50_95": f.get("ap50_95"),
            }
        analysis["comparison"]["per_class"] = class_comparison

    # Q2: Which vehicle classes are harder to detect?
    if fine_tuned:
        per_class = fine_tuned.get("metrics", {}).get("per_class", {})
        class_difficulty: List[Dict[str, Any]] = []
        for name, m in per_class.items():
            class_difficulty.append(
                {
                    "class": name,
                    "ap50": m.get("ap50", 0.0),
                    "ap50_95": m.get("ap50_95", 0.0),
                }
            )
        class_difficulty.sort(key=lambda x: x["ap50"])
        analysis["questions"]["hardest_classes"] = class_difficulty

    # Q3: How does class imbalance influence detection performance?
    # Load class distribution from inspection report
    import json

    inspection_path = Path("data/metadata/inspection_report.json")
    if inspection_path.exists():
        with open(inspection_path, "r", encoding="utf-8") as f:
            inspection = json.load(f)
        dist = inspection.get("class_distribution", {})
        class_names = inspection.get("class_names", {})
        imbalance_analysis: List[Dict[str, Any]] = []
        for cid_str, count in dist.items():
            cid = int(cid_str)
            name = class_names.get(cid_str, f"class_{cid}")
            imbalance_analysis.append(
                {
                    "class": name,
                    "num_boxes": count,
                }
            )
        imbalance_analysis.sort(key=lambda x: x["num_boxes"], reverse=True)
        analysis["questions"]["class_imbalance"] = imbalance_analysis

    # Q4/Q5: Failure modes from error analysis
    if fine_tuned:
        ea = fine_tuned.get("error_analysis", {})
        analysis["questions"]["failure_modes"] = {
            "false_positives_total": ea.get("false_positives", {}).get("total"),
            "false_negatives_total": ea.get("false_negatives", {}).get("total"),
            "fp_by_class": ea.get("false_positives", {}).get("by_class"),
            "fn_by_class": ea.get("false_negatives", {}).get("by_class"),
            "fn_in_crowded_scenes": ea.get("crowded_scenes", {}).get("fn_in_crowded"),
            "fp_in_crowded_scenes": ea.get("crowded_scenes", {}).get("fp_in_crowded"),
            "small_object_count": ea.get("small_objects", {}).get("count"),
            "small_object_avg_iou": ea.get("small_objects", {}).get("avg_iou"),
        }

    save_json(analysis, output_dir / "experimental_analysis.json")
    _plot_analysis(analysis, output_dir)

    logger.info("Experimental analysis saved to %s", output_dir)
    return analysis


def _load_json_optional(path: str | Path) -> Optional[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        logger.warning("Metrics file not found: %s", p)
        return None
    import json

    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _plot_analysis(analysis: Dict[str, Any], output_dir: Path) -> None:
    """Plot class difficulty ranking."""
    hardest = analysis.get("questions", {}).get("hardest_classes", [])
    if not hardest:
        return

    classes = [c["class"] for c in hardest]
    ap50 = [c["ap50"] for c in hardest]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(classes, ap50, color="#e45756")
    ax.set_xlabel("AP@50")
    ax.set_title("Class Difficulty Ranking (lower AP@50 = harder to detect)")
    ax.grid(axis="x", alpha=0.3)
    save_plot(fig, output_dir / "class_difficulty.png")
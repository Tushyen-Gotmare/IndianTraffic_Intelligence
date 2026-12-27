"""Data preparation: create reproducible train/val/test splits and Ultralytics data.yaml.

Respects predefined splits when present; otherwise creates deterministic splits
with a fixed seed to prevent data leakage. Original images/annotations are never
modified; outputs are written to data/processed/.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from .utils import ensure_dir, list_images, list_labels, load_config, save_json, setup_logging, stem

logger = setup_logging()


def _copy_pair(
    img_path: Path,
    lbl_path: Optional[Path],
    dst_img_dir: Path,
    dst_lbl_dir: Path,
) -> None:
    """Copy an image and its label to destination directories."""
    ensure_dir(dst_img_dir)
    ensure_dir(dst_lbl_dir)
    shutil.copy2(img_path, dst_img_dir / img_path.name)
    if lbl_path is not None and lbl_path.exists():
        shutil.copy2(lbl_path, dst_lbl_dir / lbl_path.name)
    else:
        # Write an empty label file so Ultralytics finds a matching .txt
        (dst_lbl_dir / f"{stem(img_path)}.txt").write_text("", encoding="utf-8")


def prepare_dataset(
    config_path: str | Path = "config.yaml",
    output_dir: str | Path = "data/processed",
) -> Dict[str, Any]:
    """Prepare the dataset for YOLO training.

    If the dataset already has train/valid/test splits, they are copied as-is to
    data/processed/ (preserving the original split to avoid leakage). Otherwise,
    a deterministic split is created.

    Returns:
        Dictionary with split sizes and the path to the generated data.yaml.
    """
    config = load_config(config_path)
    ds_cfg = config["dataset"]
    train_cfg = config["training"]
    root = Path(config["paths"]["data_raw"])
    out = Path(output_dir)

    img_exts = tuple(ds_cfg.get("image_extensions", (".jpg", ".jpeg", ".png")))
    lbl_exts = tuple(ds_cfg.get("label_extensions", (".txt",)))
    class_map = ds_cfg.get("class_map", {})
    has_splits = ds_cfg.get("has_predefined_splits", True)
    seed = train_cfg.get("seed", 42)

    ensure_dir(out)

    result: Dict[str, Any] = {
        "output_dir": str(out),
        "splits": {},
        "data_yaml": "",
        "num_classes": len(class_map),
        "class_map": class_map,
    }

    if has_splits:
        # Use predefined splits; copy them verbatim
        for split in ("train", "valid", "val", "test"):
            src_img_dir = root / split / "images"
            src_lbl_dir = root / split / "labels"
            if not src_img_dir.exists():
                continue
            # Normalize split name: "valid" -> "val" for Ultralytics compatibility
            dst_split = "val" if split == "valid" else split
            images = list_images(src_img_dir, img_exts)
            for img_path in images:
                lbl_name = stem(img_path) + ".txt"
                lbl_path = src_lbl_dir / lbl_name
                _copy_pair(
                    img_path,
                    lbl_path if lbl_path.exists() else None,
                    out / dst_split / "images",
                    out / dst_split / "labels",
                )
            result["splits"][dst_split] = len(images)
            logger.info("Copied %d images to %s/", len(images), dst_split)
    else:
        # Create deterministic splits from all images
        all_images = list_images(root, img_exts)
        rng = __import__("random").Random(seed)
        rng.shuffle(all_images)
        n = len(all_images)
        n_test = int(n * train_cfg.get("test_split", 0.1))
        n_val = int(n * train_cfg.get("val_split", 0.2))
        n_train = n - n_test - n_val

        splits = {
            "train": all_images[:n_train],
            "val": all_images[n_train:n_train + n_val],
            "test": all_images[n_train + n_val:],
        }
        for split_name, imgs in splits.items():
            for img_path in imgs:
                lbl_name = stem(img_path) + ".txt"
                # Search for label in root labels folder
                lbl_path = None
                for cand in (root / "labels", root):
                    p = cand / lbl_name
                    if p.exists():
                        lbl_path = p
                        break
                _copy_pair(
                    img_path, lbl_path,
                    out / split_name / "images",
                    out / split_name / "labels",
                )
            result["splits"][split_name] = len(imgs)
            logger.info("Created %s split with %d images", split_name, len(imgs))

    # Write Ultralytics data.yaml
    # Use relative paths so the file works on any machine (including Colab)
    names = [class_map[i] for i in sorted(class_map.keys())]
    data_yaml = {
        "train": "train/images",
        "val": "val/images",
        "test": "test/images" if (out / "test" / "images").exists() else "",
        "nc": len(names),
        "names": names,
    }
    data_yaml_path = out / "data.yaml"
    with open(data_yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data_yaml, f, default_flow_style=False, sort_keys=False)
    result["data_yaml"] = str(data_yaml_path)
    logger.info("Wrote data.yaml to %s", data_yaml_path)

    save_json(result, out / "prep_report.json")
    return result


def verify_prepared_dataset(
    data_yaml_path: str | Path = "data/processed/data.yaml",
) -> Dict[str, Any]:
    """Verify that the prepared dataset is consistent (images <-> labels match)."""
    import yaml

    with open(data_yaml_path, "r", encoding="utf-8") as f:
        dy = yaml.safe_load(f)

    report: Dict[str, Any] = {"consistent": True, "splits": {}}

    # Base directory for resolving relative paths in data.yaml
    yaml_dir = Path(data_yaml_path).resolve().parent

    for split in ("train", "val", "test"):
        rel_path = dy.get(split) if dy.get(split) else None
        if not rel_path:
            continue
        # Resolve relative to data.yaml location
        img_dir = (yaml_dir / rel_path).resolve()
        if not img_dir.exists():
            continue
        lbl_dir = img_dir.parent / "labels"
        images = list_images(img_dir, (".jpg", ".jpeg", ".png"))
        missing_lbl = []
        for img in images:
            lbl = lbl_dir / (stem(img) + ".txt")
            if not lbl.exists():
                missing_lbl.append(str(img))
        report["splits"][split] = {
            "num_images": len(images),
            "num_labels": len(list_labels(lbl_dir, (".txt",))) if lbl_dir.exists() else 0,
            "missing_labels": missing_lbl,
        }
        if missing_lbl:
            report["consistent"] = False

    return report


if __name__ == "__main__":
    import sys
    import json

    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    result = prepare_dataset(config_path=config_path)
    print(json.dumps(result, indent=2))
    # Verify
    v = verify_prepared_dataset(result["data_yaml"])
    print("\nVerification:", json.dumps(v, indent=2))
# modules/vision/labels.py
"""
Label utilities & drift checks for the vision classifier.

Why this module exists
----------------------
- Single source of truth for mapping class *indices* ↔ class *labels*
  using Phase-1's `data/labels.txt`.
- Provides tiny helpers to split a label into (crop, disease).
- Exposes a **drift check** you can call after loading the ONNX model
  (compare model's output class count vs labels.txt length).

Design constraints
------------------
- Pure stdlib; depends only on our own core modules.
- No ONNX session here (that lives in `vision/infer.py`). We accept
  a `num_classes` integer for drift checks.

Public API
----------
- get_labels(settings: Settings | None = None) -> list[str]
- label_to_index(label: str, settings: Settings | None = None) -> int
- index_to_label(idx: int, settings: Settings | None = None) -> str
- split_label(label: str) -> tuple[str, str]
- sanity_check_against_model(num_classes: int, settings: Settings | None = None) -> list[str]
  (returns a list of WARNINGS; raises on hard mismatch if you want)

CLI
---
# print labels with indices
python -m modules.vision.labels --print

# check the number of model classes (pass a number for now)
python -m modules.vision.labels --check-classes 6

# convert label ↔ index
python -m modules.vision.labels --to-index 'tomato|late_blight'
python -m modules.vision.labels --to-label 3
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple, Optional

from modules.core.config import get_settings, Settings
from modules.core.io import load_labels
from modules.core.logging import get_logger


# ---------- Core helpers ----------

def get_labels(settings: Optional[Settings] = None) -> List[str]:
    """
    Load labels.txt as an ordered list.
    Raises SchemaError if the file is missing/invalid (enforced by core.io).
    """
    s = settings or get_settings()
    return load_labels(s.paths.labels_txt)


def split_label(label: str) -> Tuple[str, str]:
    """
    Split a 'crop|disease' label into ('crop','disease').
    """
    if "|" not in label:
        raise ValueError(f"Invalid label (missing '|'): {label}")
    crop, disease = label.split("|", 1)
    return crop, disease


def label_to_index(label: str, settings: Optional[Settings] = None) -> int:
    """
    Convert a canonical label (e.g., 'tomato|early_blight') to its 0-based class index.
    Raises ValueError if the label does not exist.
    """
    labels = get_labels(settings)
    try:
        return labels.index(label)
    except ValueError as e:
        raise ValueError(f"Unknown label: '{label}'. Is labels.txt up to date?") from e


def index_to_label(idx: int, settings: Optional[Settings] = None) -> str:
    """
    Convert a 0-based class index to its canonical label string.
    Raises IndexError if out of range.
    """
    labels = get_labels(settings)
    try:
        return labels[idx]
    except IndexError as e:
        raise IndexError(f"Class index out of range: {idx} (0..{len(labels)-1})") from e


def sanity_check_against_model(num_classes: int, settings: Optional[Settings] = None) -> List[str]:
    """
    Compare labels.txt length against the model's output class count.

    Returns:
      List of warnings (strings). If counts differ, the first item explains the mismatch.

    Typical usage (in vision/infer.py after loading ONNX):
        from modules.vision.labels import sanity_check_against_model
        warns = sanity_check_against_model(model_num_classes, settings)
        for w in warns: logger.warning(w)
        if warns: show a UI card asking the user to update labels/model

    We *don't* raise here by default; we return warnings so the app can gracefully
    display a user-visible card. You can choose to raise if you prefer a hard fail.
    """
    log = get_logger()
    labels = get_labels(settings)
    warnings: List[str] = []

    if num_classes != len(labels):
        warnings.append(
            f"Label drift detected: model has {num_classes} classes but labels.txt has {len(labels)}."
        )
        warnings.append("Fix either the ONNX export or the labels file order/count.")
        log.warning(warnings[0])

    # Optional: check for duplicate crop/disease pairs (shouldn’t happen because core.io validates uniqueness)
    # Keeping this here in case labels.txt is edited outside the validator.
    if len(set(labels)) != len(labels):
        warnings.append("Duplicate label(s) found in labels.txt. Ensure all lines are unique.")

    return warnings


# ---------- CLI ----------

def _build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="labels.txt utilities & drift checks")
    ap.add_argument("--print", dest="do_print", action="store_true", help="Print labels with indices")
    ap.add_argument("--check-classes", type=int, help="Compare labels.txt length to this number")
    ap.add_argument("--to-index", type=str, help="Convert label → index")
    ap.add_argument("--to-label", type=int, help="Convert index → label")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_argparser().parse_args(argv)
    logger = get_logger()

    # default action: print labels
    if not (args.do_print or args.check_classes is not None or args.to_index or args.to_label is not None):
        args.do_print = True

    try:
        if args.do_print:
            labels = get_labels()
            for i, lab in enumerate(labels):
                print(f"{i:2d}: {lab}")
            return 0

        if args.check_classes is not None:
            warns = sanity_check_against_model(args.check_classes)
            if warns:
                print("\n".join(warns))
                return 2
            print("No label drift: counts match.")
            return 0

        if args.to_index:
            idx = label_to_index(args.to_index)
            print(idx)
            return 0

        if args.to_label is not None:
            lab = index_to_label(args.to_label)
            print(lab)
            return 0

        return 0
    except Exception as e:
        logger.error("labels CLI error: %s", e)
        print(f"[ERROR] {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

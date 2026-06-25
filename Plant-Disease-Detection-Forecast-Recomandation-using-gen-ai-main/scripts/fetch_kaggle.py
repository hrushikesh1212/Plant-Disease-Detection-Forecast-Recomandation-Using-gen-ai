#!/usr/bin/env python3
"""
Phase-1 utility: Fetch minimal class sets from Kaggle and generate data/labels.txt.

What it does
------------
1) Authenticates with Kaggle API (expects ~/.kaggle/kaggle.json).
2) Downloads two datasets:
   - alyeko/potato-tomato-dataset  (potato & tomato; early/late blight)
   - anshulm257/rice-disease-dataset (rice; leaf blast & sheath blight)
3) Locates class folders/files using robust, case-insensitive matching.
4) Writes data/labels.txt in a canonical order:
     tomato|early_blight
     tomato|late_blight
     potato|early_blight
     potato|late_blight
     rice|blast
     rice|sheath_blight
5) Copies one sample image per class into data/samples/ (optional, default on).
6) Emits a manifest at artifacts/dataset_manifest.json with exact sources.

Run
---
  python scripts/fetch_kaggle.py --download-dir ./.kaggle_dl --samples yes

Prereqs
-------
  pip install kaggle
  # and ensure ~/.kaggle/kaggle.json exists (Kaggle API token)

Notes
-----
- No static images are bundled; everything comes from Kaggle at run-time.
- If a class is missing upstream, the script fails with a clear message
  so we never proceed blindly.
"""

from __future__ import annotations
import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

try:
    from kaggle.api.kaggle_api_extended import KaggleApi
except Exception as e:
    print("[ERROR] Kaggle library not found. Install with: pip install kaggle", file=sys.stderr)
    raise

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SAMPLES_DIR = DATA_DIR / "samples"
ARTIFACTS_DIR = ROOT / "artifacts"

# --- Canonical label list (order matters for ONNX & UI chips) ---
CANONICAL_LABELS: List[str] = [
    "tomato|early_blight",
    "tomato|late_blight",
    "potato|early_blight",
    "potato|late_blight",
    "rice|blast",
    "rice|sheath_blight",
]

# --- Upstream sources & fuzzy class patterns per crop|disease ---
# We keep this declarative so you can swap datasets later without touching logic.
SOURCES = [
    {
        "slug": "alyeko/potato-tomato-dataset",  # potato & tomato early/late blight
        # Each entry maps a canonical label to a list of fuzzy patterns to match folder/file names.
       # for the potato + tomato dataset
# for the potato + tomato dataset
"class_patterns": {
    # Tomato
    "tomato|early_blight": [r"(?i)\btomato_early\b", r"(?i)tomato.*early"],
    "tomato|late_blight":  [r"(?i)\btomato_late\b",  r"(?i)tomato.*late"],
    # Potato
    "potato|early_blight": [r"(?i)\bpotato_early\b", r"(?i)potato.*early"],
    "potato|late_blight":  [r"(?i)\bpotato_late\b",  r"(?i)potato.*late"],
},


    },
    {
        "slug": "anshulm257/rice-disease-dataset",  # rice leaf diseases, includes blast & sheath blight
        "class_patterns": {
            "rice|blast":           [r"rice.*(leaf)?\s*blast"],
            "rice|sheath_blight":   [r"rice.*sheath.*blight"],
        },
    },
]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def require_kaggle_auth() -> KaggleApi:
    """Authenticate with Kaggle or die with a helpful message."""
    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as e:
        print(
            "[ERROR] Kaggle authentication failed.\n"
            "Ensure your API token is at ~/.kaggle/kaggle.json with 600 perms.\n"
            "Docs: https://github.com/Kaggle/kaggle-api",
            file=sys.stderr,
        )
        raise
    return api


def download_and_unzip(api: KaggleApi, slug: str, dst: Path) -> Path:
    """Download a Kaggle dataset and unzip to dst/slug_basename."""
    dst.mkdir(parents=True, exist_ok=True)
    base = slug.split("/")[-1]
    out_dir = dst / base
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"[INFO] Reusing existing dataset at {out_dir}")
        return out_dir
    print(f"[DL] {slug} -> {out_dir}")
    api.dataset_download_files(slug, path=str(out_dir), unzip=True, quiet=False)
    return out_dir


def find_class_files(root: Path, patterns: List[str], limit: int = 10) -> List[Path]:
    """
    Search under 'root' for image files whose parent folder (or file path)
    matches ANY of the case-insensitive regex patterns.
    """
    results: List[Path] = []
    rx_list = [re.compile(pat, re.IGNORECASE) for pat in patterns]
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            hay = str(p.parent).lower() + "/" + p.name.lower()
            if any(rx.search(hay) for rx in rx_list):
                results.append(p)
                if len(results) >= limit:
                    break
    return results


def write_labels_txt(labels: List[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for lab in labels:
            f.write(lab + "\n")
    print(f"[WRITE] {path}  ({len(labels)} classes)")


def main():
    ap = argparse.ArgumentParser(description="Fetch minimal Kaggle classes and create data/labels.txt")
    ap.add_argument("--download-dir", type=Path, default=ROOT / ".kaggle_dl",
                    help="Where to download & unzip Kaggle datasets")
    ap.add_argument("--samples", choices=["yes", "no"], default="yes",
                    help="Copy 1 sample image per class into data/samples/")
    args = ap.parse_args()

    api = require_kaggle_auth()
    args.download_dir.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = {
        "sources": [],
        "classes": [],
    }

    # For each canonical label, try to find at least one matching file across sources.
    class_to_sample: Dict[str, Path] = {lab: None for lab in CANONICAL_LABELS}  # type: ignore

    for src in SOURCES:
        slug = src["slug"]
        root = download_and_unzip(api, slug, args.download_dir)
        used = []
        for label, patterns in src["class_patterns"].items():
            if class_to_sample[label] is not None:
                continue  # already satisfied by an earlier source
            files = find_class_files(root, patterns, limit=5)
            if files:
                class_to_sample[label] = files[0]
                used.append({"label": label, "matched": str(files[0].relative_to(root))})
        manifest["sources"].append({"slug": slug, "root": str(root), "used": used})

    # Validate coverage
    missing = [lab for lab, p in class_to_sample.items() if p is None]
    if missing:
        print("\n[FAIL] Missing required classes from Kaggle sources:\n  - " + "\n  - ".join(missing), file=sys.stderr)
        print("Tip: update SOURCES.class_patterns to match the dataset's folder names.", file=sys.stderr)
        sys.exit(1)

    # Write labels.txt in canonical order
    write_labels_txt(CANONICAL_LABELS, DATA_DIR / "labels.txt")

    # Optionally copy one sample per class for offline demo
    if args.samples == "yes":
        for lab, src_path in class_to_sample.items():
            crop, disease = lab.split("|", 1)
            dst = SAMPLES_DIR / f"{crop}_{disease}_sample{src_path.suffix.lower()}"
            shutil.copy2(src_path, dst)
        print(f"[SAMPLES] Copied {len(class_to_sample)} images into {SAMPLES_DIR}")

    # Write manifest for traceability
    manifest["classes"] = [
        {"label": lab, "sample": str(class_to_sample[lab]) if class_to_sample[lab] else None}
        for lab in CANONICAL_LABELS
    ]
    with (ARTIFACTS_DIR / "dataset_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[WRITE] {ARTIFACTS_DIR / 'dataset_manifest.json'}")
    print("\n[OK] Kaggle fetch complete. labels.txt generated. Phase-1 can proceed.")
    

if __name__ == "__main__":
    main()

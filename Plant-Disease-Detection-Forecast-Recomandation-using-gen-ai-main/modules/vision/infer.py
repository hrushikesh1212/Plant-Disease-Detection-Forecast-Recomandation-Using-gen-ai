# modules/vision/infer.py
"""
ONNX inference wrapper (CPU-only) for leaf disease classifier.

Public API
----------
load_model() -> dict
    Loads ONNX Runtime session + normalization config and returns a handle
    (safe to cache in Streamlit).

predict(image_bytes: bytes, topk: int = 2) -> dict
    Runs inference on raw image bytes and returns:
    {
      "label": str,
      "confidence": float,               # top-1 prob
      "top2": [(label, prob), ...]       # top-k sorted pairs
    }

sanity_check() -> list[str]
    Verifies labels length vs model output classes; returns warnings (if any).

CLI
---
python -m modules.vision.infer --print-info
python -m modules.vision.infer --image path/to/img.jpg --topk 3
"""

from __future__ import annotations

import argparse
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

import onnxruntime as ort

from modules.core.config import get_settings
from modules.core.io import load_labels


@dataclass
class _ModelHandle:
    session: ort.InferenceSession
    input_name: str
    output_name: str
    input_size: int
    mean: np.ndarray
    std: np.ndarray
    color_order: str
    labels: List[str]


# ---------- internals ----------

def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def _load_norm(norm_path: Path) -> Tuple[int, np.ndarray, np.ndarray, str]:
    cfg = json.loads(norm_path.read_text(encoding="utf-8"))
    size = int(cfg.get("input_size", 224))
    mean = np.array(cfg.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32).reshape(3, 1, 1)
    std = np.array(cfg.get("std", [0.229, 0.224, 0.225]), dtype=np.float32).reshape(3, 1, 1)
    color = str(cfg.get("color_order", "RGB")).upper()
    return size, mean, std, color


def _preprocess(image_bytes: bytes, size: int, mean: np.ndarray, std: np.ndarray, color: str) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    if color == "BGR":
        # If the model expected BGR normalization, swap channels after RGB
        r, g, b = img.split()
        img = Image.merge("RGB", (b, g, r))
    img = img.resize((size, size), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0  # HWC, [0,1]
    x = np.transpose(x, (2, 0, 1))                 # CHW
    x = (x - mean) / std
    x = np.expand_dims(x, 0)                       # NCHW
    return x


# ---------- public API ----------

def load_model() -> _ModelHandle:
    """
    Load ONNX model + labels + normalization settings. CPU providers only.
    """
    s = get_settings()
    onnx_path = s.paths.onnx_file
    norm_path = s.paths.normalization_json
    labels = load_labels()  # from data/labels.txt

    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")
    if not norm_path.exists():
        raise FileNotFoundError(f"Normalization JSON not found: {norm_path}")

    sess_opts = ort.SessionOptions()
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    size, mean, std, color = _load_norm(norm_path)

    return _ModelHandle(
        session=session,
        input_name=input_name,
        output_name=output_name,
        input_size=size,
        mean=mean,
        std=std,
        color_order=color,
        labels=labels,
    )


def predict(image_bytes: bytes, topk: int = 2) -> Dict[str, Any]:
    """
    Run a forward pass and return top-1 and top-k results.
    """
    mh = load_model()  # in Streamlit we cache this via st.cache_resource
    x = _preprocess(image_bytes, mh.input_size, mh.mean, mh.std, mh.color_order)

    logits = mh.session.run([mh.output_name], {mh.input_name: x})[0]  # (1, C)
    probs = _softmax(logits)[0]  # (C,)

    # top-k
    k = int(max(1, min(topk, len(mh.labels))))
    idxs = np.argsort(-probs)[:k]
    top_pairs = [(mh.labels[i], float(probs[i])) for i in idxs]

    top_label, top_prob = top_pairs[0]
    return {"label": top_label, "confidence": float(top_prob), "top2": top_pairs}


def sanity_check() -> List[str]:
    """
    Check labels length matches model output classes; return warnings list.
    """
    s = get_settings()
    if not s.paths.onnx_file.exists():
        return [f"Model not found: {s.paths.onnx_file}"]
    if not s.paths.normalization_json.exists():
        return [f"Normalization not found: {s.paths.normalization_json}"]

    labels = load_labels()
    sess = ort.InferenceSession(str(s.paths.onnx_file), providers=["CPUExecutionProvider"])
    out = sess.get_outputs()[0]
    # Handle dynamic shape; last dim is classes
    shape = out.shape
    classes = int(shape[-1]) if isinstance(shape, (list, tuple)) and shape[-1] is not None else len(labels)

    warns: List[str] = []
    if classes != len(labels):
        warns.append(f"Label count ({len(labels)}) != model classes ({classes}). Check data/labels.txt.")
    return warns


# ---------- CLI ----------

def _build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="ONNX inference CLI")
    ap.add_argument("--print-info", action="store_true", help="Print model IO names and labels count")
    ap.add_argument("--image", type=str, help="Path to an image to predict")
    ap.add_argument("--topk", type=int, default=3)
    return ap


def main(argv: List[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    if args.print_info:
        mh = load_model()
        print(f"labels={len(mh.labels)} input={mh.input_name} output={mh.output_name} size={mh.input_size}")
        return 0
    if args.image:
        p = Path(args.image)
        raw = p.read_bytes()
        out = predict(raw, topk=args.topk)
        print(f"label={out['label']}  p={out['confidence']:.3f}")
        for lab, p in out["top2"]:
            print(f"  - {lab}: {p:.3f}")
        return 0
    _build_argparser().print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

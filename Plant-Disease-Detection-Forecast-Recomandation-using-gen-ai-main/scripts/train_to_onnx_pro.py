#!/usr/bin/env python3
"""
Phase-2.5 (Pro): GPU fine-tune → ONNX export (6 classes)

• Uses your canonical class order from data/labels.txt (this defines ONNX class indices).
• Robustly matches your folder names:
    - potato-tomato-dataset:  tomato_early, tomato_late, potato_early, potato_late
    - rice-disease-dataset:   Leaf Blast, Sheath Blight  (others are ignored)
• Strong augmentations, mixed precision (AMP), cosine LR, early stopping.
• Warmup trains only the classifier head, then full fine-tuning.
• Exports: models/cnn.onnx  +  models/normalization.json

Install (GPU env):
  pip install --upgrade onnx onnxruntime pillow numpy tqdm
  # torch/torchvision: use your CUDA build (env-specific), or conda

Run (example):
  python scripts/train_to_onnx_pro.py \
    --kaggle-root ./.kaggle_dl \
    --arch convnext_tiny \
    --epochs 30 --warmup-epochs 2 \
    --batch-size 32 --max-per-class 1200 \
    --val-split 0.15 --lr 3e-4 --weight-decay 1e-4 --patience 6

Notes:
- Set --max-per-class 0 to use **all** images per class (no cap).
- Script prints per-class image counts before training.
"""

from __future__ import annotations
import argparse, json, os, random, re, sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from tqdm import trange

import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

try:
    import onnxruntime as ort
except Exception:
    ort = None

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
LABELS_TXT = DATA_DIR / "labels.txt"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# —— your dataset patterns (matches what you showed) ——
PATTERNS: Dict[str, List[str]] = {
    # Tomato
    "tomato|early_blight": [r"(?i)\btomato_early\b", r"(?i)tomato.*early", r"(?i)tomato.*early.*blight"],
    "tomato|late_blight":  [r"(?i)\btomato_late\b",  r"(?i)tomato.*late",  r"(?i)tomato.*late.*blight"],
    # Potato
    "potato|early_blight": [r"(?i)\bpotato_early\b", r"(?i)potato.*early", r"(?i)potato.*early.*blight"],
    "potato|late_blight":  [r"(?i)\bpotato_late\b",  r"(?i)potato.*late",  r"(?i)potato.*late.*blight"],
    # Rice (your folders: 'Leaf Blast', 'Sheath Blight')
    "rice|blast":          [r"(?i)\bleaf[_ ]?blast\b", r"(?i)\brice.*blast\b"],
    "rice|sheath_blight":  [r"(?i)\bsheath[_ ]?blight\b", r"(?i)\brice.*sheath.*blight\b"],
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
INPUT_SIZE = 224


# ---------------- utils ----------------

def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load_labels(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"Missing labels.txt at {path}")
    labs = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(set(labs)) != len(labs):
        raise RuntimeError("Duplicate labels in labels.txt")
    return labs


def _match_any(regexes: List[re.Pattern], s: str) -> bool:
    return any(rx.search(s) for rx in regexes)


def find_images_for_label(kaggle_root: Path, label: str, limit: int | None = None) -> List[Path]:
    rx = [re.compile(p, re.IGNORECASE) for p in PATTERNS[label]]
    out: List[Path] = []
    for p in kaggle_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            s = (str(p.parent) + "/" + p.name).lower()
            if _match_any(rx, s):
                out.append(p)
                if limit and len(out) >= limit:
                    break
    return out


@dataclass
class Sample:
    path: Path
    label_idx: int


class PlantLeaves(Dataset):
    def __init__(self, samples: List[Sample], train: bool):
        self.samples = samples
        if train:
            self.tf = transforms.Compose([
                transforms.RandomResizedCrop(INPUT_SIZE, scale=(0.7, 1.0), ratio=(0.8, 1.25)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(p=0.1),
                transforms.RandomApply([transforms.ColorJitter(0.2,0.2,0.2,0.1)], p=0.7),
                transforms.RandomGrayscale(p=0.05),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize(int(INPUT_SIZE * 1.15)),
                transforms.CenterCrop(INPUT_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        with Image.open(s.path) as im:
            im = im.convert("RGB")
            x = self.tf(im)
        return x, s.label_idx


def build_dataset(kaggle_root: Path, labels: List[str], max_per_class: int, val_split: float, seed: int
                  ) -> tuple[PlantLeaves, PlantLeaves, Dict[str,int]]:
    rng = random.Random(seed)
    train_samples: List[Sample] = []
    val_samples: List[Sample] = []
    missing: List[str] = []
    class_counts: Dict[str,int] = {}

    for idx, lab in enumerate(labels):
        imgs = find_images_for_label(kaggle_root, lab, limit=None)
        if not imgs:
            missing.append(lab); continue
        rng.shuffle(imgs)
        if max_per_class and max_per_class > 0:
            imgs = imgs[:max_per_class]
        n = len(imgs)
        class_counts[lab] = n
        n_val = max(8, int(round(n * val_split)))
        n_train = max(1, n - n_val)
        train_samples += [Sample(p, idx) for p in imgs[:n_train]]
        val_samples   += [Sample(p, idx) for p in imgs[n_train:]]

    if missing:
        raise RuntimeError("Missing classes in Kaggle root:\n  - " + "\n  - ".join(missing))
    if not train_samples or not val_samples:
        raise RuntimeError("Dataset too small. Increase --max-per-class or check Kaggle path.")

    return PlantLeaves(train_samples, train=True), PlantLeaves(val_samples, train=False), class_counts


def build_model(arch: str, n_classes: int) -> nn.Module:
    arch = arch.lower()
    if arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    elif arch == "convnext_tiny":
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    else:
        raise ValueError(f"Unknown arch: {arch}")
    return m


def get_head_params(model: nn.Module):
    """Return parameters of the final classifier layer for warmup."""
    if hasattr(model, "fc"):  # resnet*
        return list(model.fc.parameters())
    if hasattr(model, "classifier"):  # convnext/efficientnet
        try:
            return list(model.classifier[-1].parameters())
        except Exception:
            pass
    return []


def train(
    model: nn.Module,
    train_ds: Dataset,
    val_ds: Dataset,
    device: torch.device,
    *,
    epochs: int,
    warmup_epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    patience: int,
) -> None:
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=pin)
    val_loader   = DataLoader(val_ds,   batch_size=max(64, batch_size), shuffle=False, num_workers=4, pin_memory=pin)

    # Warmup: head-only
    head_params = get_head_params(model)
    if not head_params:
        raise RuntimeError("Could not identify head parameters for warmup; check architecture.")

    for p in model.parameters(): p.requires_grad_(False)
    for p in head_params: p.requires_grad_(True)

    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    opt = optim.AdamW(head_params, lr=lr, weight_decay=weight_decay)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, warmup_epochs))

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    def run_epoch(train_mode: bool, opt_: optim.Optimizer | None):
        model.train(train_mode)
        loader = train_loader if train_mode else val_loader
        total, correct, running = 0, 0, 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            if train_mode:
                opt_.zero_grad(set_to_none=True)  # type: ignore
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(xb)
                loss = loss_fn(logits, yb)
            if train_mode:
                scaler.scale(loss).backward()
                scaler.step(opt_)  # type: ignore
                scaler.update()
            running += loss.item() * xb.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == yb).sum().item()
            total += yb.numel()
        return running / max(1,total), correct / max(1,total)

    for ep in range(1, warmup_epochs + 1):
        tr_loss, tr_acc = run_epoch(True, opt)
        vl_loss, vl_acc = run_epoch(False, None)
        sched.step()
        print(f"[WARMUP {ep}/{warmup_epochs}] train_loss={tr_loss:.4f} acc={tr_acc:.3f} | val_loss={vl_loss:.4f} acc={vl_acc:.3f}")

    # Full fine-tune
    for p in model.parameters(): p.requires_grad_(True)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    best = {"acc": -1.0, "state": None}
    strike = 0

    for ep in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(True, opt)
        vl_loss, vl_acc = run_epoch(False, None)
        sched.step()
        print(f"[EPOCH {ep}/{epochs}] train_loss={tr_loss:.4f} acc={tr_acc:.3f} | val_loss={vl_loss:.4f} acc={vl_acc:.3f}")
        improved = vl_acc > best["acc"] + 1e-4
        if improved:
            best["acc"] = vl_acc
            best["state"] = {k: v.cpu() for k,v in model.state_dict().items()}
            strike = 0
        else:
            strike += 1
            if strike >= patience:
                print(f"[EARLY STOP] no val acc improvement for {patience} epochs.")
                break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
        print(f"[BEST] val_acc={best['acc']:.3f}")


def export_onnx(model: nn.Module, out_path: Path) -> None:
    # Move to CPU for a clean export and match dummy tensor device/dtype
    model = model.to("cpu").eval()
    with torch.no_grad():
        dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32)
        torch.onnx.export(
            model, dummy, str(out_path),
            input_names=["input"], output_names=["logits"],
            opset_version=13, do_constant_folding=True,
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            # If you want to try the new exporter later: add dynamo=True
        )
    print(f"[ONNX] wrote → {out_path}")



def save_normalization_json(path: Path) -> None:
    j = {"input_size": INPUT_SIZE, "mean": IMAGENET_MEAN, "std": IMAGENET_STD, "color_order": "RGB"}
    path.write_text(json.dumps(j, indent=2), encoding="utf-8")
    print(f"[WRITE] normalization → {path}")


def validate_onnx(onnx_path: Path, n_classes: int) -> None:
    if ort is None:
        print("[WARN] onnxruntime not installed; skipping runtime validation.")
        return
    providers = ["CUDAExecutionProvider","CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    out = sess.get_outputs()[0]
    shape = out.shape
    try:
        c = int(shape[-1])
        if c != n_classes:
            print(f"[WARN] ONNX output dim={c} but labels={n_classes}")
        else:
            print(f"[OK] ONNX outputs {c} classes (matches labels)")
    except Exception:
        print(f"[WARN] dynamic output shape {shape}; cannot verify class dim statically.")


def quick_sanity_predict(onnx_path: Path, labels: List[str], sample_img: Path | None) -> None:
    if ort is None or sample_img is None or not sample_img.exists():
        return
    providers = ["CUDAExecutionProvider","CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    tf = transforms.Compose([
        transforms.Resize(int(INPUT_SIZE * 1.15)),
        transforms.CenterCrop(INPUT_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    x = tf(Image.open(sample_img).convert("RGB")).unsqueeze(0).numpy()
    logits = sess.run(["logits"], {"input": x})[0].squeeze().astype(np.float32)
    probs = (np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()).tolist()
    top = sorted(list(enumerate(probs)), key=lambda kv: -kv[1])[:3]
    print("[SANITY] top-3:")
    for i, p in top:
        print(f"  {labels[i]}: {p:.3f}")


def parse_args():
    ap = argparse.ArgumentParser(description="GPU fine-tune & export ONNX (6 classes)")
    ap.add_argument("--kaggle-root", type=Path, default=ROOT / ".kaggle_dl")
    ap.add_argument("--arch", type=str, default="convnext_tiny",
                    choices=["convnext_tiny","resnet50","efficientnet_b0"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-per-class", type=int, default=1200, help="Set 0 to use ALL images per class")
    ap.add_argument("--val-split", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="Only build dataset and print per-class counts")
    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device.type}")

    labels = load_labels(LABELS_TXT)
    n_classes = len(labels)

    kaggle_root = args.kaggle_root
    if not kaggle_root.exists():
        print(f"[ERROR] Kaggle root not found: {kaggle_root}. Run scripts/fetch_kaggle.py first.", file=sys.stderr)
        sys.exit(2)

    train_ds, val_ds, class_counts = build_dataset(kaggle_root, labels, args.max_per_class, args.val_split, args.seed)
    print("[COUNTS]")
    for lab in labels:
        print(f"  {lab}: {class_counts.get(lab, 0)} images")

    print(f"[DATA] train={len(train_ds)}  val={len(val_ds)}  classes={n_classes}")

    if args.dry_run:
        print("[DRY RUN] exiting before training/export.")
        return

    model = build_model(args.arch, n_classes).to(device)

    train(
        model, train_ds, val_ds, device,
        epochs=args.epochs, warmup_epochs=args.warmup_epochs,
        lr=args.lr, weight_decay=args.weight_decay,
        batch_size=args.batch_size, patience=args.patience,
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = MODELS_DIR / "cnn.onnx"
    export_onnx(model, onnx_path)
    save_normalization_json(MODELS_DIR / "normalization.json")
    validate_onnx(onnx_path, n_classes)

    # sample sanity
    sample_img = val_ds.samples[0].path if len(val_ds.samples) > 0 else None  # type: ignore[attr-defined]
    quick_sanity_predict(onnx_path, labels, sample_img)

    print("\n[DONE] Model ready:")
    print(f"  - {onnx_path}")
    print(f"  - {MODELS_DIR / 'normalization.json'}")


if __name__ == "__main__":
    main()

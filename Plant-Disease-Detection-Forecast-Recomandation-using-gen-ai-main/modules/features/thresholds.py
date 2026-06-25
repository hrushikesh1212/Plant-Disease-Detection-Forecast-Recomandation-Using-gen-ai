# modules/features/thresholds.py
"""
Phase-2: Threshold bands loader (CSV + optional YAML overrides)

Purpose
-------
Provide per-(crop,disease) "favorable weather" bands for use by signals:
  - temperature (°C)  : [temp_min, temp_max]
  - relative humidity (%): [rh_min, rh_max]
  - rain hours (h)    : [rain_hours_min, rain_hours_max]

Data contracts
--------------
CSV: data/thresholds.csv
  columns: crop, disease, var, value
  where var ∈ {temp_min, temp_max, rh_min, rh_max, rain_hours_min, rain_hours_max}

Optional overrides: config/diseases.yaml
  example:
    overrides:
      - crop: "tomato"
        disease: "early_blight"
        temp_min: 16
        temp_max: 28
        rh_min: 65
        rh_max: 95
        rain_hours_min: 0
        rain_hours_max: 3

Public API
----------
- load_threshold_table(settings: Settings | None = None) -> dict[(crop,disease)] -> bands_dict
- get_bands(crop: str, disease: str, settings: Settings | None = None) -> bands_dict
  where bands_dict = {"temp": (min, max), "rh": (min, max), "rain_hours": (min, max)}

CLI
---
python -m modules.features.thresholds --print tomato early_blight
python -m modules.features.thresholds --validate
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Optional, Any

try:
    import yaml  # PyYAML
except Exception:
    yaml = None  # YAML overrides optional

from modules.core.config import get_settings, Settings
from modules.vision.labels import get_labels, split_label


@dataclass(frozen=True)
class Bands:
    temp: Tuple[float, float]
    rh: Tuple[float, float]
    rain_hours: Tuple[float, float]

    def to_dict(self) -> Dict[str, Tuple[float, float]]:
        return {"temp": self.temp, "rh": self.rh, "rain_hours": self.rain_hours}


_VALID_VARS = {
    "temp_min", "temp_max",
    "rh_min", "rh_max",
    "rain_hours_min", "rain_hours_max",
}


def _read_csv_thresholds(path: Path) -> Dict[Tuple[str, str], Dict[str, float]]:
    if not path.exists():
        raise FileNotFoundError(f"Thresholds CSV not found: {path}")

    tbl: Dict[Tuple[str, str], Dict[str, float]] = {}
    with path.open("r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        required = {"crop", "disease", "var", "value"}
        if set(rdr.fieldnames or []) != required:
            missing = required - set(rdr.fieldnames or [])
            extra = set(rdr.fieldnames or []) - required
            raise ValueError(f"{path}: header must be exactly {sorted(required)} (missing={missing}, extra={extra})")
        for i, row in enumerate(rdr, start=2):
            crop = (row["crop"] or "").strip()
            disease = (row["disease"] or "").strip()
            var = (row["var"] or "").strip()
            val_raw = (row["value"] or "").strip()
            if not crop or not disease or not var:
                raise ValueError(f"{path}:{i} blank crop/disease/var")
            if var not in _VALID_VARS:
                raise ValueError(f"{path}:{i} invalid var '{var}' (expected one of {_VALID_VARS})")
            try:
                val = float(val_raw)
            except Exception:
                raise ValueError(f"{path}:{i} value not a number: '{val_raw}'")
            key = (crop, disease)
            tbl.setdefault(key, {})
            tbl[key][var] = val
    return tbl


def _apply_yaml_overrides(base: Dict[Tuple[str, str], Dict[str, float]], yaml_path: Path) -> None:
    if not yaml or not yaml_path.exists():
        return
    doc = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    items = (doc.get("overrides") or []) if isinstance(doc, dict) else []
    if not isinstance(items, list):
        return
    for i, ov in enumerate(items, start=1):
        if not isinstance(ov, dict):
            continue
        crop = str(ov.get("crop", "")).strip()
        disease = str(ov.get("disease", "")).strip()
        if not crop or not disease:
            continue
        key = (crop, disease)
        base.setdefault(key, {})
        for k in _VALID_VARS:
            if k in ov and ov[k] is not None:
                try:
                    base[key][k] = float(ov[k])
                except Exception:
                    raise ValueError(f"{yaml_path} override #{i} has non-numeric '{k}': {ov[k]!r}")


def _row_to_bands(row: Dict[str, float]) -> Bands:
    required = [
        "temp_min", "temp_max",
        "rh_min", "rh_max",
        "rain_hours_min", "rain_hours_max",
    ]
    missing = [k for k in required if k not in row]
    if missing:
        raise ValueError(f"Missing thresholds for variables: {missing}")
    return Bands(
        temp=(float(row["temp_min"]), float(row["temp_max"])),
        rh=(float(row["rh_min"]), float(row["rh_max"])),
        rain_hours=(float(row["rain_hours_min"]), float(row["rain_hours_max"])),
    )


def load_threshold_table(settings: Optional[Settings] = None) -> Dict[Tuple[str, str], Bands]:
    """
    Load thresholds.csv and apply optional YAML overrides.
    Returns mapping (crop,disease) -> Bands dataclass.
    """
    s = settings or get_settings()
    raw = _read_csv_thresholds(s.paths.thresholds_csv)
    _apply_yaml_overrides(raw, s.paths.root / "config" / "diseases.yaml")
    out: Dict[Tuple[str, str], Bands] = {}
    for key, row in raw.items():
        out[key] = _row_to_bands(row)
    return out


def get_bands(crop: str, disease: str, settings: Optional[Settings] = None) -> Bands:
    table = load_threshold_table(settings)
    key = (crop, disease)
    if key not in table:
        raise KeyError(f"No thresholds for ({crop}, {disease}). Add a row to data/thresholds.csv or an override in config/diseases.yaml.")
    return table[key]


# --------------- CLI --------------- #

def _build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Load disease weather thresholds (CSV + YAML overrides)")
    ap.add_argument("--print", nargs=2, metavar=("CROP", "DISEASE"), help="Print bands for crop,disease")
    ap.add_argument("--validate", action="store_true", help="Ensure every label in labels.txt has some thresholds row")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_argparser()
    args = ap.parse_args(argv)

    if args.print:
        crop, disease = args.print
        b = get_bands(crop, disease)
        print(b.to_dict())
        return 0

    if args.validate:
        table = load_threshold_table()
        labels = get_labels()
        missing = []
        for lab in labels:
            c, d = split_label(lab)
            if (c, d) not in table:
                missing.append(lab)
        if missing:
            print("[MISSING] thresholds for:")
            for m in missing:
                print("  -", m)
            return 3
        print("[OK] thresholds present for all labels.")
        return 0

    # default action: just validate
    return main(["--validate"])


if __name__ == "__main__":
    raise SystemExit(main())

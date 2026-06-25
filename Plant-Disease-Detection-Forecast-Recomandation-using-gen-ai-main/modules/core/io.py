# modules/core/io.py
"""
Core IO & Schema Validation Utilities (Phase-2)

This module is the single place where we READ and VALIDATE all local data
contracts defined in Phase-1:

  • data/labels.txt
  • data/kb_advice.csv
  • data/regions.csv
  • data/calendars.csv
  • data/thresholds.csv
  • data/samples/weather_sample.json  (normalization sanity only if asked)

Design goals
------------
- Fail fast with clear, line-numbered error messages (never proceed blindly).
- Enforce exact headers and value types where known.
- Provide small, composable loaders that return Python-native types.
- No external dependencies; only Python stdlib.

Public functions (used by app bootstrap later)
----------------------------------------------
- load_labels(path: Path) -> list[str]
- load_csv_header_exact(path: Path, expected_header: list[str]) -> None
- load_kb_advice(path: Path) -> list[dict]
- load_regions(path: Path) -> list[dict]
- load_calendars(path: Path) -> list[dict]
- load_thresholds(path: Path) -> dict[tuple[str, str], dict[str, float]]

CLI (for manual checks during Phase-2)
--------------------------------------
python -m modules.core.io --check-all
python -m modules.core.io --root /path/to/repo
python -m modules.core.io --check-file data/thresholds.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


# ---------- Paths & Contracts ----------

# repo root: agri-assist/
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"

LABELS_TXT = DATA_DIR / "labels.txt"
KB_ADVICE_CSV = DATA_DIR / "kb_advice.csv"
REGIONS_CSV = DATA_DIR / "regions.csv"
CALENDARS_CSV = DATA_DIR / "calendars.csv"
THRESHOLDS_CSV = DATA_DIR / "thresholds.csv"
WEATHER_SAMPLE_JSON = DATA_DIR / "samples" / "weather_sample.json"

KB_ADVICE_HEADER = [
    "crop",
    "disease",
    "stage",
    "advice_text",
    "safety_note",
    "phi_days",
    "wh_days",
    "dose_min",
    "dose_max",
    "unit",
    "source_url",
    "locale",
]
REGIONS_HEADER = ["region_name", "lat", "lon", "timezone"]
CALENDARS_HEADER = [
    "region",
    "crop",
    "season",
    "sow_start",
    "sow_end",
    "harvest_start",
    "harvest_end",
    "source_note",
]
THRESHOLDS_HEADER = ["crop", "disease", "var", "value"]

ALLOWED_VARS = {
    "temp_min",
    "temp_max",
    "rh_min",
    "rh_max",
    "rain_hours_min",
    "rain_hours_max",
}

LABEL_RE = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*\|[a-z0-9]+(?:_[a-z0-9]+)*$")


# ---------- Errors ----------


class SchemaError(Exception):
    """Raised when a file fails schema validation."""


# ---------- Small helpers ----------


def _require_exists(path: Path) -> None:
    if not path.exists():
        raise SchemaError(f"Missing required file: {path}")


def _read_csv_dicts(path: Path) -> Tuple[List[str], List[dict]]:
    """Read a CSV into list-of-dicts with UTF-8 (tolerate UTF-8 BOM)."""
    _require_exists(path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise SchemaError(f"{path}: Empty CSV or missing header row.")
        header = [h.strip() if h else "" for h in reader.fieldnames]
        rows = [dict((k.strip(), v.strip()) for k, v in row.items()) for row in reader]
    return header, rows


def load_csv_header_exact(path: Path, expected_header: List[str]) -> None:
    """
    Ensure a CSV has exactly the expected header (order and names).
    Useful for header-only Phase-1 files.
    """
    header, _ = _read_csv_dicts(path)
    if header != expected_header:
        raise SchemaError(
            f"{path}: Header mismatch.\n"
            f"  Expected: {expected_header}\n"
            f"  Found:    {header}"
        )


def _parse_float(val: str, path: Path, line_no: int, field: str) -> float:
    try:
        return float(val)
    except Exception:
        raise SchemaError(f"{path}:{line_no} field '{field}' expects a number, got '{val}'")


def _parse_int(val: str, path: Path, line_no: int, field: str) -> int:
    try:
        return int(val)
    except Exception:
        raise SchemaError(f"{path}:{line_no} field '{field}' expects an integer, got '{val}'")


def _parse_date_iso(val: str, path: Path, line_no: int, field: str) -> datetime:
    try:
        return datetime.strptime(val, "%Y-%m-%d")
    except Exception:
        raise SchemaError(
            f"{path}:{line_no} field '{field}' expects ISO date 'YYYY-MM-DD', got '{val}'"
        )


def _non_empty(val: str, path: Path, line_no: int, field: str) -> str:
    if val == "":
        raise SchemaError(f"{path}:{line_no} field '{field}' must be non-empty")
    return val


# ---------- Loaders ----------


def load_labels(path: Path = LABELS_TXT) -> List[str]:
    """
    Load labels.txt as an ordered list of 'crop|disease'.
    Validations:
      - file exists, non-empty
      - no empty lines
      - unique lines
      - each line matches ^crop|disease$ with lowercase snake_case
    """
    _require_exists(path)
    with path.open("r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f.readlines()]
    if not lines:
        raise SchemaError(f"{path}: File is empty.")
    if any(ln == "" for ln in lines):
        idxs = [i + 1 for i, ln in enumerate(lines) if ln == ""]
        raise SchemaError(f"{path}: Empty line(s) at {idxs}. Remove blank lines.")
    if len(set(lines)) != len(lines):
        raise SchemaError(f"{path}: Duplicate labels found. Labels must be unique.")
    for i, lab in enumerate(lines, start=1):
        if not LABEL_RE.match(lab):
            raise SchemaError(
                f"{path}:{i} Invalid label '{lab}'. Expected 'crop|disease' in lowercase snake_case."
            )
    return lines


def load_kb_advice(path: Path = KB_ADVICE_CSV) -> List[dict]:
    """
    Load kb_advice.csv. Enforce exact header and validate rows if any present.
    Row validations (when rows exist):
      - crop,disease non-empty strings (lowercase recommended)
      - phi_days, wh_days: integers >= 0
      - dose_min, dose_max: floats and dose_min <= dose_max
      - unit: non-empty
      - source_url: non-empty (basic presence; deep URL validation is deferred)
      - locale: non-empty (e.g., 'en', 'te')
    """
    header, rows = _read_csv_dicts(path)
    if header != KB_ADVICE_HEADER:
        raise SchemaError(f"{path}: Header mismatch.\n  Expected: {KB_ADVICE_HEADER}\n  Found:    {header}")

    # If header-only (Phase-1), allow empty rows
    for idx, row in enumerate(rows, start=2):
        # Note: line numbers start at 1; +1 for header, so first data row = 2.
        _non_empty(row["crop"], path, idx, "crop")
        _non_empty(row["disease"], path, idx, "disease")
        _non_empty(row["stage"], path, idx, "stage")
        _non_empty(row["advice_text"], path, idx, "advice_text")
        _non_empty(row["safety_note"], path, idx, "safety_note")
        phi = _parse_int(row["phi_days"], path, idx, "phi_days")
        wh = _parse_int(row["wh_days"], path, idx, "wh_days")
        if phi < 0 or wh < 0:
            raise SchemaError(f"{path}:{idx} phi_days/wh_days must be >= 0")
        dmin = _parse_float(row["dose_min"], path, idx, "dose_min")
        dmax = _parse_float(row["dose_max"], path, idx, "dose_max")
        if dmin > dmax:
            raise SchemaError(f"{path}:{idx} dose_min ({dmin}) cannot exceed dose_max ({dmax})")
        _non_empty(row["unit"], path, idx, "unit")
        _non_empty(row["source_url"], path, idx, "source_url")
        _non_empty(row["locale"], path, idx, "locale")

    return rows


def load_regions(path: Path = REGIONS_CSV) -> List[dict]:
    """
    Load regions.csv. Enforce exact header and validate rows if any present.
    Row validations:
      - region_name: non-empty
      - lat, lon: float, in valid geographic ranges
      - timezone: non-empty (IANA string; deep tzdb validation is deferred)
    """
    header, rows = _read_csv_dicts(path)
    if header != REGIONS_HEADER:
        raise SchemaError(f"{path}: Header mismatch.\n  Expected: {REGIONS_HEADER}\n  Found:    {header}")

    for idx, row in enumerate(rows, start=2):
        _non_empty(row["region_name"], path, idx, "region_name")
        lat = _parse_float(row["lat"], path, idx, "lat")
        lon = _parse_float(row["lon"], path, idx, "lon")
        if not (-90.0 <= lat <= 90.0):
            raise SchemaError(f"{path}:{idx} lat must be within [-90, 90], got {lat}")
        if not (-180.0 <= lon <= 180.0):
            raise SchemaError(f"{path}:{idx} lon must be within [-180, 180], got {lon}")
        _non_empty(row["timezone"], path, idx, "timezone")

    return rows


def load_calendars(path: Path = CALENDARS_CSV) -> List[dict]:
    """
    Load calendars.csv. Enforce exact header and validate rows if any present.
    Row validations:
      - region, crop, season: non-empty
      - dates: ISO 'YYYY-MM-DD'
      - date ordering: sow_start <= sow_end <= harvest_end (harvest_start between sow_end and harvest_end)
    """
    header, rows = _read_csv_dicts(path)
    if header != CALENDARS_HEADER:
        raise SchemaError(f"{path}: Header mismatch.\n  Expected: {CALENDARS_HEADER}\n  Found:    {header}")

    for idx, row in enumerate(rows, start=2):
        _non_empty(row["region"], path, idx, "region")
        _non_empty(row["crop"], path, idx, "crop")
        _non_empty(row["season"], path, idx, "season")
        ds = _parse_date_iso(row["sow_start"], path, idx, "sow_start")
        de = _parse_date_iso(row["sow_end"], path, idx, "sow_end")
        hs = _parse_date_iso(row["harvest_start"], path, idx, "harvest_start")
        he = _parse_date_iso(row["harvest_end"], path, idx, "harvest_end")

        if ds > de:
            raise SchemaError(f"{path}:{idx} sow_start must be <= sow_end")
        if hs > he:
            raise SchemaError(f"{path}:{idx} harvest_start must be <= harvest_end")
        if de > he:
            raise SchemaError(f"{path}:{idx} sow_end should not be after harvest_end")

        _non_empty(row["source_note"], path, idx, "source_note")

    return rows


def load_thresholds(path: Path = THRESHOLDS_CSV) -> Dict[Tuple[str, str], Dict[str, float]]:
    """
    Load thresholds.csv. Enforce exact header and validate rows if any present.
    Row validations:
      - crop, disease: non-empty
      - var ∈ {temp_min, temp_max, rh_min, rh_max, rain_hours_min, rain_hours_max}
      - value: float
    Returns:
      dict keyed by (crop, disease) -> dict[var] = float(value)
    """
    header, rows = _read_csv_dicts(path)
    if header != THRESHOLDS_HEADER:
        raise SchemaError(f"{path}: Header mismatch.\n  Expected: {THRESHOLDS_HEADER}\n  Found:    {header}")

    out: Dict[Tuple[str, str], Dict[str, float]] = {}
    for idx, row in enumerate(rows, start=2):
        crop = _non_empty(row["crop"], path, idx, "crop")
        disease = _non_empty(row["disease"], path, idx, "disease")
        var = _non_empty(row["var"], path, idx, "var")
        if var not in ALLOWED_VARS:
            raise SchemaError(f"{path}:{idx} var must be one of {sorted(ALLOWED_VARS)}, got '{var}'")
        value = _parse_float(row["value"], path, idx, "value")

        key = (crop, disease)
        bucket = out.setdefault(key, {})
        if var in bucket:
            raise SchemaError(f"{path}:{idx} duplicate var '{var}' for pair {key}")
        bucket[var] = value

    return out


# ---------- Optional weather cache normalization check ----------


def validate_weather_cache(path: Path = WEATHER_SAMPLE_JSON) -> dict:
    """
    Light validation of the weather cache file (if present).
    Ensures required top-level keys exist; does not validate lengths/units deeply.
    """
    _require_exists(path)
    with path.open("r", encoding="utf-8") as f:
        j = json.load(f)

    required = {"provider", "fetched_at", "lat", "lon", "daily", "hourly", "units", "ttl_minutes"}
    missing = required - set(j.keys())
    if missing:
        raise SchemaError(f"{path}: Missing keys: {sorted(missing)}")

    return j


# ---------- Composite "check-all" for CLI ----------


def check_all(root: Path = ROOT) -> None:
    """
    Validate that Phase-1 artifacts match contracts.
    - Always validates header correctness for CSVs.
    - Validates labels formatting and uniqueness.
    - Weather cache is optional but recommended; validate if exists.
    """
    print(f"[INFO] Repo root: {root}")
    # labels
    labs = load_labels(root / "data" / "labels.txt")
    print(f"[OK] labels.txt ({len(labs)} classes)")

    # exact headers
    load_csv_header_exact(root / "data" / "kb_advice.csv", KB_ADVICE_HEADER)
    print("[OK] kb_advice.csv header")

    load_csv_header_exact(root / "data" / "regions.csv", REGIONS_HEADER)
    print("[OK] regions.csv header")

    load_csv_header_exact(root / "data" / "calendars.csv", CALENDARS_HEADER)
    print("[OK] calendars.csv header")

    load_csv_header_exact(root / "data" / "thresholds.csv", THRESHOLDS_HEADER)
    print("[OK] thresholds.csv header")

    # optional deeper row validations (no-ops if files have no rows yet)
    _ = load_kb_advice(root / "data" / "kb_advice.csv")
    _ = load_regions(root / "data" / "regions.csv")
    _ = load_calendars(root / "data" / "calendars.csv")
    _ = load_thresholds(root / "data" / "thresholds.csv")
    print("[OK] CSVs row-level checks (0+ rows)")

    # optional weather cache
    wc = root / "data" / "samples" / "weather_sample.json"
    if wc.exists():
        validate_weather_cache(wc)
        print("[OK] weather_sample.json present and valid")
    else:
        print("[WARN] weather_sample.json not found (offline demo will still work later if artifacts/cache has entries)")


# ---------- CLI (main) ----------


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Schema & IO validators")
    p.add_argument("--root", type=Path, default=ROOT, help="Repo root (agri-assist/)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--check-all", action="store_true", help="Validate all Phase-1 artifacts")
    g.add_argument("--check-file", type=str, help="Validate a single file by relative path under --root")
    return p


def main(argv: List[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)

    try:
        if args.check_all:
            check_all(args.root)
        elif args.check_file:
            rel = args.check_file
            path = (args.root / rel).resolve()
            if rel.endswith("labels.txt"):
                load_labels(path)
                print(f"[OK] {rel}")
            elif rel.endswith("kb_advice.csv"):
                load_kb_advice(path)
                print(f"[OK] {rel}")
            elif rel.endswith("regions.csv"):
                load_regions(path)
                print(f"[OK] {rel}")
            elif rel.endswith("calendars.csv"):
                load_calendars(path)
                print(f"[OK] {rel}")
            elif rel.endswith("thresholds.csv"):
                load_thresholds(path)
                print(f"[OK] {rel}")
            elif rel.endswith(".json") and "weather" in rel:
                validate_weather_cache(path)
                print(f"[OK] {rel}")
            else:
                raise SchemaError(f"Unknown file for validation: {rel}")
        else:
            # default behavior if no flag is passed
            check_all(args.root)
        return 0
    except SchemaError as e:
        print(f"[SCHEMA ERROR] {e}", file=sys.stderr)
        return 2
    except FileNotFoundError as e:
        print(f"[MISSING] {e}", file=sys.stderr)
        return 3
    except Exception as e:
        print(f"[UNEXPECTED] {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

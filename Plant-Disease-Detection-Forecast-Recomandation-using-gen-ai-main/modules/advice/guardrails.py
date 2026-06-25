# modules/advice/guardrails.py
"""
Phase-2: Advice guardrails (safety checks before rendering advice)

What this module enforces
-------------------------
1) Dose range: if a numeric dose is present in a KB row, it must lie within
   [dose_min, dose_max] and the unit must be present.
2) PHI/WH presence: if the KB row prescribes a chemical/product (i.e., has a
   non-empty dose range), then 'phi_days' and 'wh_days' MUST be non-empty ints.
3) Source URL: if advice mentions a product/dose, a 'source_url' must be present.

Data contract: kb_advice.csv
----------------------------
crop, disease, stage, advice_text, safety_note, phi_days, wh_days,
dose_min, dose_max, unit, source_url, locale

Public API
----------
- validate_dose(kb_row: dict, *, planned_dose: float | None = None) -> list[str]
- validate_phi_wh(kb_row: dict) -> list[str]
- validate_sources(kb_row: dict) -> list[str]
- run_all(kb_row: dict, *, planned_dose: float | None = None) -> list[str]
  (returns a list of human-readable error strings; empty list means "OK")

CLI (schema smoke test)
-----------------------
python -m modules.advice.guardrails --check-kb
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Dict, Optional

from modules.core.config import get_settings


_NUM_FIELDS = {
    "phi_days": int,
    "wh_days": int,
    "dose_min": float,
    "dose_max": float,
}
_STR_FIELDS = {
    "crop", "disease", "stage", "advice_text", "safety_note", "unit", "source_url", "locale"
}
_EXPECT_HEADER = set(_STR_FIELDS) | set(_NUM_FIELDS.keys())


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except Exception:
        return False


def _has_dose(kb_row: Dict[str, str]) -> bool:
    return (kb_row.get("dose_min", "") != "" or kb_row.get("dose_max", "") != "")


def validate_dose(kb_row: Dict[str, str], *, planned_dose: Optional[float] = None) -> List[str]:
    """
    Ensure any dose value is within [dose_min, dose_max] and 'unit' is provided.
    If planned_dose is None, we only validate the presence/consistency of range.
    """
    errs: List[str] = []

    # If no range provided, nothing to validate here.
    if not _has_dose(kb_row):
        return errs

    dmin_s, dmax_s = kb_row.get("dose_min", "").strip(), kb_row.get("dose_max", "").strip()
    unit = (kb_row.get("unit") or "").strip()
    if not (dmin_s and dmax_s and _is_number(dmin_s) and _is_number(dmax_s)):
        errs.append("Dose range missing or non-numeric: ensure 'dose_min' and 'dose_max' are numbers.")
        return errs
    dmin, dmax = float(dmin_s), float(dmax_s)
    if dmin < 0 or dmax <= 0 or dmin > dmax:
        errs.append("Invalid dose range: must satisfy 0 ≤ dose_min ≤ dose_max.")
    if not unit:
        errs.append("Missing 'unit' for dose range.")
    if planned_dose is not None:
        if planned_dose < dmin or planned_dose > dmax:
            errs.append(f"Planned dose {planned_dose} is outside safe range [{dmin}, {dmax}] {unit}.")
    return errs


def validate_phi_wh(kb_row: Dict[str, str]) -> List[str]:
    """
    If a row prescribes a chemical (dose range present), PHI and WH must be non-empty integers.
    """
    errs: List[str] = []
    if not _has_dose(kb_row):
        return errs
    phi_s, wh_s = kb_row.get("phi_days", "").strip(), kb_row.get("wh_days", "").strip()
    if not (phi_s and phi_s.isdigit()):
        errs.append("Missing or non-integer 'phi_days' (required when dose range is provided).")
    if not (wh_s and wh_s.isdigit()):
        errs.append("Missing or non-integer 'wh_days' (required when dose range is provided).")
    return errs


def validate_sources(kb_row: Dict[str, str]) -> List[str]:
    """
    If advice mentions a product/dose (dose range present), a source_url must be present.
    """
    errs: List[str] = []
    if not _has_dose(kb_row):
        return errs
    url = (kb_row.get("source_url") or "").strip()
    if not url:
        errs.append("Missing 'source_url' (required when dose range is provided).")
    return errs


def run_all(kb_row: Dict[str, str], *, planned_dose: Optional[float] = None) -> List[str]:
    """
    Run all guardrails and return a list of error strings (empty list means OK).
    """
    errs: List[str] = []
    errs += validate_dose(kb_row, planned_dose=planned_dose)
    errs += validate_phi_wh(kb_row)
    errs += validate_sources(kb_row)
    return errs


# -------------- CLI: KB schema/row check -------------- #

def _check_kb_csv(path: Path) -> int:
    if not path.exists():
        print(f"[ERROR] kb_advice.csv not found at {path}")
        return 2

    with path.open("r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        header = set(rdr.fieldnames or [])
        missing = _EXPECT_HEADER - header
        extra = header - _EXPECT_HEADER
        if missing:
            print(f"[SCHEMA ERROR] Missing columns: {sorted(missing)}")
            return 3
        if extra:
            print(f"[WARN] Extra columns present (ignored by guardrails): {sorted(extra)}")

        count = 0
        for i, row in enumerate(rdr, start=2):
            count += 1
            # Coerce presence of required string fields
            for k in _STR_FIELDS:
                if k not in row:
                    print(f"[ROW {i}] Missing field '{k}'")
                    return 3
            # Validate number fields if non-empty
            for k, caster in _NUM_FIELDS.items():
                v = (row.get(k) or "").strip()
                if v != "":
                    try:
                        caster(v)
                    except Exception:
                        print(f"[ROW {i}] Non-numeric '{k}': {v!r}")
                        return 3

            # Run guardrails (with no planned_dose; checks consistency)
            errs = run_all(row)
            if errs:
                print(f"[ROW {i}] Guardrail violations:")
                for e in errs:
                    print(f"  - {e}")
                return 3

    print(f"[OK] kb_advice.csv schema valid; rows={count}")
    return 0


def _build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Guardrails for advisory KB (dose/PHI/WH/source)")
    ap.add_argument("--check-kb", action="store_true", help="Validate kb_advice.csv schema and rows")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    if args.check_kb:
        s = get_settings()
        return _check_kb_csv(s.paths.kb_advice_csv)
    _build_argparser().print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

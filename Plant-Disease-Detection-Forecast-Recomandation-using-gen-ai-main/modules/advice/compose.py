# modules/advice/compose.py
"""
Phase-2: Advice composer (templates + signals + guardrails)

Responsibilities
----------------
- Load advisory templates from kb_advice.csv (strict contract).
- Slot-fill a selected KB row using context (crop, disease, region, signals).
- Enforce guardrails (dose range, PHI/WH presence, source URL).
- Provide a neutral fallback when diagnosis is uncertain or KB is missing.

Public API
----------
build_context(crop, disease, stage, scores, region, *, planned_dose=None, locale='en', settings=None) -> dict
render_advice(ctx: dict) -> dict
fallback_uncertain() -> dict
compose_from_prediction(label, confidence, region, season, scores, stage='vegetative', planned_dose=None, settings=None) -> dict

Return shape (render_advice / fallback_uncertain / compose_from_prediction):
{
  "steps": [str, ...],            # 3–6 items when available
  "safety_note": str | None,
  "phi_wh": str | None,           # e.g., "PHI: 7 days | WH: 2 days"
  "source_url": str | None,
  "blocked": bool,                # True if guardrails failed
  "errors": [str, ...],           # guardrail messages or KB-missing reason
  "meta": {
      "crop": str, "disease": str, "stage": str, "region": str,
      "locale": str, "used_kb": bool
  }
}

CLI (smoke tests)
-----------------
# 1) Neutral fallback (no KB needed)
#    -> prints 3 generic steps
python -m modules.advice.compose --fallback

# 2) Try to render advice (will be blocked if kb_advice.csv has 0 rows)
python -m modules.advice.compose \
  --crop tomato --disease early_blight --stage vegetative --region Telangana \
  --pws 0.8 --risk 0.6
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Any

from modules.core.config import get_settings, Settings
from modules.advice.guardrails import run_all as guardrails_run_all
from modules.vision.labels import split_label


# --------- helpers ---------

class _SafeDict(dict):
    """format_map helper: leave unknown {placeholders} intact."""
    def __missing__(self, key):
        return "{" + key + "}"


def _safe_format(template: str, slots: Dict[str, Any]) -> str:
    return str(template).format_map(_SafeDict(slots))


def _split_steps(text: str) -> List[str]:
    """
    Split a template text into numbered steps using common delimiters.
    Priority: newline -> '|' -> ';;'. If none present, return single step.
    """
    raw = text.strip()
    if not raw:
        return []
    if "\n" in raw:
        parts = [p.strip(" -•\t") for p in raw.splitlines() if p.strip()]
    elif "|" in raw:
        parts = [p.strip() for p in raw.split("|") if p.strip()]
    elif ";;" in raw:
        parts = [p.strip() for p in raw.split(";;") if p.strip()]
    else:
        parts = [raw]
    # ensure each ends with an action verb punctuation (optional cosmetic)
    return parts[:6]  # cap to 6


def _advice_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


@dataclass
class _Scores:
    planting_window_score: float = 0.0
    disease_weather_risk: float = 0.0
    risk_badge: str = "green"  # expected: green/amber/red


# --------- CSV loader ---------

_EXPECT_HEADER = {
    "crop", "disease", "stage", "advice_text", "safety_note",
    "phi_days", "wh_days", "dose_min", "dose_max", "unit",
    "source_url", "locale"
}


def _load_kb(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        head = set(rdr.fieldnames or [])
        if not _EXPECT_HEADER.issubset(head):
            # Be explicit but non-fatal: return empty and let caller surface a clear error
            return []
        return [row for row in rdr]


def _select_kb_row(kb: List[dict], crop: str, disease: str, stage: str, locale: str) -> Optional[dict]:
    # strict match; fallback to any locale if 'locale' specific not found
    stage_l = stage.lower().strip()
    loc_l = locale.lower().strip()
    best = None
    for r in kb:
        if r.get("crop", "").strip().lower() != crop.lower():
            continue
        if r.get("disease", "").strip().lower() != disease.lower():
            continue
        if r.get("stage", "").strip().lower() != stage_l:
            continue
        if r.get("locale", "").strip().lower() == loc_l:
            return r
        best = r  # remember a non-locale-specific match
    return best


# --------- Public API ---------

def build_context(
    crop: str,
    disease: str,
    stage: str,
    scores: Dict[str, Any],
    region: str,
    *,
    planned_dose: Optional[float] = None,
    locale: str = "en",
    settings: Optional[Settings] = None,
) -> Dict[str, Any]:
    """
    Prepare all slots needed to render advice. Does NOT apply guardrails yet.
    """
    s = settings or get_settings()
    kb_rows = _load_kb(s.paths.kb_advice_csv)
    row = _select_kb_row(kb_rows, crop, disease, stage, locale)

    sc = _Scores(
        planting_window_score=float(scores.get("planting_window_score", 0.0) or 0.0),
        disease_weather_risk=float(scores.get("disease_weather_risk", 0.0) or 0.0),
        risk_badge=str(scores.get("risk_badge", "green") or "green"),
    )

    ctx = {
        "kb_row": row,                 # may be None
        "planned_dose": planned_dose,  # None allowed
        "slots": {
            "crop": crop,
            "disease": disease,
            "stage": stage,
            "region": region,
            "planting_window_score": sc.planting_window_score,
            "disease_weather_risk": sc.disease_weather_risk,
            "risk_badge": sc.risk_badge,
            "locale": locale,
        },
        "meta": {
            "crop": crop, "disease": disease, "stage": stage,
            "region": region, "locale": locale, "used_kb": row is not None,
        },
    }
    return ctx


def render_advice(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """
    Slot-fill advice_text and apply guardrails.
    If no KB row available, return a blocked output with a clear reason.
    """
    row = ctx.get("kb_row")
    slots = dict(ctx.get("slots") or {})
    planned_dose = ctx.get("planned_dose", None)

    if not row:
        return {
            "steps": [],
            "safety_note": None,
            "phi_wh": None,
            "source_url": None,
            "blocked": True,
            "errors": ["No matching advisory row in kb_advice.csv. Add a row for this crop/disease/stage."],
            "meta": dict(ctx.get("meta", {})),
        }

    advice_text = _safe_format(row.get("advice_text", ""), slots)
    steps = _split_steps(advice_text)

    # Guardrails
    errs = guardrails_run_all(row, planned_dose=planned_dose)
    blocked = len(errs) > 0

    # PHI/WH line (if present and numeric)
    phi = (row.get("phi_days") or "").strip()
    wh = (row.get("wh_days") or "").strip()
    phi_wh = None
    if phi.isdigit() or wh.isdigit():
        p = f"PHI: {phi} days" if phi.isdigit() else None
        w = f"WH: {wh} days" if wh.isdigit() else None
        phi_wh = " | ".join([x for x in [p, w] if x])

    out = {
        "steps": steps,
        "safety_note": row.get("safety_note") or None,
        "phi_wh": phi_wh,
        "source_url": (row.get("source_url") or "").strip() or None,
        "blocked": blocked,
        "errors": errs,
        "meta": dict(ctx.get("meta", {})),
    }

    # attach a short, stable hash for persistence/advice_hash usage
    joined = "\n".join(steps) + "\n" + (out["safety_note"] or "")
    out["meta"]["advice_hash"] = _advice_hash(joined)
    return out


def fallback_uncertain() -> Dict[str, Any]:
    """Neutral, chemical-free steps when diagnosis confidence is low or data missing."""
    steps = [
        "Isolate severely affected plants/leaves to reduce spread.",
        "Avoid overhead irrigation; water at the base in the morning.",
        "Improve airflow: prune crowded foliage and remove debris.",
        "Monitor daily; if symptoms worsen, consult a local expert.",
    ]
    return {
        "steps": steps,
        "safety_note": "This is general guidance; avoid chemicals until diagnosis is confirmed.",
        "phi_wh": None,
        "source_url": None,
        "blocked": False,
        "errors": [],
        "meta": {"used_kb": False},
    }


def compose_from_prediction(
    label: str,
    confidence: float,
    region: str,
    season: str,
    scores: Dict[str, Any],
    *,
    stage: str = "vegetative",
    planned_dose: Optional[float] = None,
    settings: Optional[Settings] = None,
) -> Dict[str, Any]:
    """
    High-level composition used by the UI: choose fallback if confidence is low,
    otherwise render KB-based advice for (crop,disease,stage).
    """
    s = settings or get_settings()
    threshold = float(s.confidence_threshold or 0.55)

    if confidence < threshold:
        out = fallback_uncertain()
        out["meta"].update({
            "crop": None, "disease": None, "stage": stage,
            "region": region, "season": season, "confidence": confidence,
            "reason": "uncertain",
        })
        return out

    crop, disease = split_label(label)
    ctx = build_context(
        crop=crop, disease=disease, stage=stage, scores=scores, region=region,
        planned_dose=planned_dose, locale=s.language or "en", settings=s
    )
    out = render_advice(ctx)
    out["meta"].update({
        "season": season, "confidence": confidence, "reason": "kb" if out["meta"]["used_kb"] else "no_kb",
    })
    return out


# --------- CLI (smoke) ---------

def _build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Advice composer (templates + signals + guardrails)")
    ap.add_argument("--fallback", action="store_true", help="Print neutral fallback advice")

    ap.add_argument("--crop", type=str)
    ap.add_argument("--disease", type=str)
    ap.add_argument("--stage", type=str, default="vegetative")
    ap.add_argument("--region", type=str, default="Telangana")
    ap.add_argument("--locale", type=str, default="en")
    ap.add_argument("--pws", type=float, default=0.0, help="Planting Window Score (0–1)")
    ap.add_argument("--risk", type=float, default=0.0, help="Disease–Weather Risk (0–1)")
    ap.add_argument("--badge", type=str, default="green", help="Risk badge: green|amber|red")
    ap.add_argument("--dose", type=float, default=None, help="Planned dose (optional)")

    return ap


def _print_out(out: Dict[str, Any]) -> None:
    print("blocked:", out["blocked"])
    if out["errors"]:
        for e in out["errors"]:
            print("  -", e)
    if out["steps"]:
        print("steps:")
        for i, s in enumerate(out["steps"], 1):
            print(f"  {i}. {s}")
    if out.get("safety_note"):
        print("safety:", out["safety_note"])
    if out.get("phi_wh"):
        print("phi_wh:", out["phi_wh"])
    if out.get("source_url"):
        print("source:", out["source_url"])
    print("meta:", out.get("meta", {}))


def main(argv: Optional[List[str]] = None) -> int:
    ap = _build_argparser()
    args = ap.parse_args(argv)

    if args.fallback:
        _print_out(fallback_uncertain())
        return 0

    if not (args.crop and args.disease and args.region):
        ap.print_help()
        return 2

    scores = {
        "planting_window_score": float(args.pws),
        "disease_weather_risk": float(args.risk),
        "risk_badge": args.badge,
    }
    ctx = build_context(
        crop=args.crop, disease=args.disease, stage=args.stage, scores=scores, region=args.region,
        planned_dose=args.dose, locale=args.locale
    )
    out = render_advice(ctx)
    _print_out(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

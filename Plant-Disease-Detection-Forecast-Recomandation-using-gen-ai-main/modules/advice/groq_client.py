"""
Groq-backed dynamic advice (Phase-2: LLM compose path)

- Calls Groq's OpenAI-compatible chat completions API:
    POST https://api.groq.com/openai/v1/chat/completions
    model: meta-llama/llama-4-scout-17b-16e-instruct

- Consumes our pipeline signals (planting_window_score, disease_weather_risk, badge)
  and context (crop, disease, region, season, stage), and asks the model to craft
  concise, actionable steps. Chemicals are ONLY allowed if the app's KB provides
  safe ranges (dose_min/max + PHI/WH); otherwise the LLM must stick to cultural
  practices. We still validate with guardrails before returning text.

- Offline-first: on fetch error / invalid JSON → returns fallback_uncertain().

CLI examples
------------
# 1) Compose with explicit scores you pass in:
python -m modules.advice.groq_client \
  --label 'tomato|early_blight' --region Telangana --season kharif --stage vegetative \
  --pws 0.50 --risk 0.88 --badge red

# 2) Compose using live/fresh-cache weather (computes risk for you):
python -m modules.advice.groq_client \
  --label 'tomato|early_blight' --region Telangana --season kharif --stage vegetative \
  --lat 17.385 --lon 78.487 --days 7

NOTE: Keep your API key out of version control.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Any, Optional, List, Tuple

import requests

from modules.core.config import get_settings, Settings
from modules.vision.labels import split_label
from modules.features.thresholds import get_bands
from modules.features.signals import disease_weather_risk, planting_window_score_for
from modules.weather.client import get_weather
from modules.advice.guardrails import run_all as guardrails_run_all
from modules.advice.compose import fallback_uncertain

# -------------------------
# HARD-CODED MODEL + KEY (per your request)
# -------------------------
GROQ_BASE = "https://api.groq.com/openai/v1"
GROQ_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"

# Set GROQ_API_KEY as an environment variable (e.g. in .env or shell export).
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")


def _build_messages(context: Dict[str, Any]) -> List[Dict[str, str]]:
    """
    Build system + user messages. We instruct the model to output STRICT JSON with:
      {
        "steps": [ "short action", ... ],              # 3-6 items, no chemicals unless allowed
        "needs_chemicals": false,                      # true only if allowed by KB safe ranges
        "chemical": { "name": "...", "dose": 0, "unit": "..." , "phi_days": 0, "wh_days": 0 } | null,
        "safety_note": "..."
      }
    """
    sys_rules = (
        "You are Agri-Assist, an agronomy copilot. "
        "Output STRICT JSON only. No markdown, no commentary. "
        "Keep steps short, imperative, and safe for smallholder farmers. "
        "Prioritize cultural practices first. "
        "Only include a 'chemical' object if 'chemicals_enabled' is true AND you can comply with 'dose_min/dose_max' and PHI/WH bounds given. "
        "If chemicals are not allowed, set 'needs_chemicals' to false and 'chemical' to null."
    )

    user_ctx = {
        "crop": context["crop"],
        "disease": context["disease"],
        "region": context["region"],
        "season": context["season"],
        "stage": context["stage"],
        "scores": {
            "planting_window_score": context["planting_window_score"],
            "disease_weather_risk": context["disease_weather_risk"],
            "risk_badge": context["risk_badge"],
        },
        "chemicals_enabled": bool(context.get("chemicals_enabled", False)),
        "safe_ranges": context.get("safe_ranges") or None,  # {dose_min,dose_max,unit,phi_days,wh_days} or None
        "style": {
            "target_steps": 5,
            "each_step_ends_with_verb": True,
            "avoid_jargon": True,
        },
        "output_contract": {
            "json_schema": {
                "steps": "list[str: 3-6 short actions]",
                "needs_chemicals": "bool",
                "chemical": "null or {name:str, dose:float, unit:str, phi_days:int, wh_days:int}",
                "safety_note": "str"
            }
        }
    }

    return [
        {"role": "system", "content": sys_rules},
        {"role": "user", "content": json.dumps(user_ctx, ensure_ascii=False)},
    ]


import re

def _coerce_json_str(s: str) -> str:
    """
    Accepts model text that may include code fences or pre/post text.
    Returns the first top-level JSON object substring.
    """
    if not s:
        raise ValueError("Empty response from model.")
    # Strip common code-fence wrappers
    fence = re.compile(r"^```(?:json)?\s*([\s\S]*?)\s*```$", re.IGNORECASE)
    m = fence.match(s.strip())
    if m:
        s = m.group(1)
    # Fallback: grab the outermost {...}
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Model did not return a JSON object.")
    return s[start:end+1]


def _call_groq(messages: List[Dict[str, str]], temperature: float = 0.2, max_tokens: int = 450) -> str:
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": GROQ_MODEL,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "response_format": {"type": "json_object"},  # <— ask for JSON mode
    }
    # FIX: Use the base URL directly with /chat/completions appended
    url = f"{GROQ_BASE}/chat/completions"
    r = requests.post(url, headers=headers, json=payload, timeout=45)
    r.raise_for_status()
    data = r.json()
    return data["choices"][0]["message"]["content"]


def _select_kb_row_for_guardrails(s: Settings, crop: str, disease: str, stage: str) -> Optional[dict]:
    """
    Lightweight KB row selector (duplicated logic to avoid import cycles).
    """
    import csv
    path = s.paths.kb_advice_csv
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            if (r.get("crop","").strip().lower() == crop.lower()
                and r.get("disease","").strip().lower() == disease.lower()
                and r.get("stage","").strip().lower() == stage.lower()):
                return r
    return None


def _extract_safe_ranges(kb_row: Optional[dict]) -> Optional[Dict[str, Any]]:
    """
    If KB row has a valid dose range + PHI/WH, return normalized safe ranges.
    Otherwise return None (chemicals disabled).
    """
    if not kb_row:
        return None
    dmin = (kb_row.get("dose_min") or "").strip()
    dmax = (kb_row.get("dose_max") or "").strip()
    unit = (kb_row.get("unit") or "").strip()
    phi = (kb_row.get("phi_days") or "").strip()
    wh  = (kb_row.get("wh_days") or "").strip()
    if not (dmin and dmax and unit and phi.isdigit() and wh.isdigit()):
        return None
    try:
        return {
            "dose_min": float(dmin),
            "dose_max": float(dmax),
            "unit": unit,
            "phi_days": int(phi),
            "wh_days": int(wh),
        }
    except Exception:
        return None


def compose_dynamic_advice(
    label: str,
    region: str,
    season: str,
    stage: str,
    *,
    pws: float,
    risk: float,
    badge: str,
    settings: Optional[Settings] = None,
) -> Dict[str, Any]:
    """
    Main entry: build LLM prompt from scores + context, call Groq, guardrail the output,
    and return a UI-friendly dict similar to advice.compose.render_advice().
    """
    s = settings or get_settings()
    crop, disease = split_label(label)

    # Is chemical advice even allowed? (only if KB row has safe ranges)
    kb_row = _select_kb_row_for_guardrails(s, crop, disease, stage)
    safe_ranges = _extract_safe_ranges(kb_row)
    chemicals_enabled = safe_ranges is not None

    ctx = {
        "crop": crop, "disease": disease, "region": region, "season": season, "stage": stage,
        "planting_window_score": float(pws),
        "disease_weather_risk": float(risk),
        "risk_badge": str(badge),
        "chemicals_enabled": chemicals_enabled,
        "safe_ranges": safe_ranges,
    }

    try:
        messages = _build_messages(ctx)
        raw = _call_groq(messages)
        parsed = _coerce_json_str(raw)         # <— new
        out = json.loads(parsed)
        # Normalize expected fields
        steps = [str(x).strip() for x in (out.get("steps") or []) if str(x).strip()]
        steps = steps[:6]
        safety_note = (out.get("safety_note") or "").strip() or None
        needs_chem = bool(out.get("needs_chemicals", False))
        chemical = out.get("chemical", None)

        # If LLM tried to add chemicals without permission → strip & mark note
        if needs_chem and not chemicals_enabled:
            needs_chem = False
            chemical = None
            if safety_note:
                safety_note += " | Chemical recommendations were suppressed due to missing local label ranges."
            else:
                safety_note = "Chemical recommendations were suppressed due to missing local label ranges."

        # If chemical present → validate via guardrails using KB row
        errors: List[str] = []
        if chemical and kb_row:
            # Build a faux KB row with planned dose so guardrails can check ranges
            planned_dose = None
            try:
                planned_dose = float(chemical.get("dose"))
            except Exception:
                errors.append("Chemical dose from model is not numeric.")
            errors += guardrails_run_all(kb_row, planned_dose=planned_dose)

            # If any violation → block chemical
            if errors:
                needs_chem = False
                chemical = None

        blocked = bool(errors)

        return {
            "steps": steps,
            "safety_note": safety_note,
            "phi_wh": (
                f"PHI: {chemical.get('phi_days')} days | WH: {chemical.get('wh_days')} days"
                if chemical else None
            ),
            "source_url": (kb_row.get("source_url") or None) if kb_row else None,
            "blocked": blocked,
            "errors": errors,
            "meta": {
                "crop": crop, "disease": disease, "stage": stage,
                "region": region, "season": season,
                "used_kb": bool(kb_row),
                "chemicals_enabled": chemicals_enabled,
                "model": GROQ_MODEL,
                "engine": "groq",
            },
        }

    except Exception as e:
        # Network / JSON parse / API error → safe fallback
        fb = fallback_uncertain()
        fb["errors"] = [f"Groq error: {e}"]
        fb["meta"].update({"engine": "fallback", "model": None})
        return fb


# ------------------- CLI -------------------

def _cli_compose_from_scores(args) -> int:
    label = args.label
    region, season, stage = args.region, args.season, args.stage
    out = compose_dynamic_advice(
        label=label, region=region, season=season, stage=stage,
        pws=args.pws, risk=args.risk, badge=args.badge
    )
    _print(out)
    return 0


def _cli_compose_live(args) -> int:
    s = get_settings()
    crop, disease = split_label(args.label)
    # get weather + thresholds → risk
    state, fc = get_weather(args.lat, args.lon, args.days)
    if not fc:
        print(f"[ERROR] weather state={state}")
        fb = fallback_uncertain()
        _print(fb)
        return 3
    bands = get_bands(crop, disease)
    risk_obj = disease_weather_risk(fc, bands, horizon_days=args.days)
    risk = float(risk_obj["score"])
    badge = str(risk_obj["badge"])

    # Planting score: use calendar if provided, else neutral 0.5
    pws = 0.5
    if args.region and args.season and args.date:
        try:
            pws = float(planting_window_score_for(args.region, crop, args.season, args.date))
        except Exception:
            pws = 0.5

    out = compose_dynamic_advice(
        label=args.label, region=args.region or "Unknown", season=args.season or "Unknown",
        stage=args.stage, pws=pws, risk=risk, badge=badge
    )
    _print(out)
    return 0


def _print(out: Dict[str, Any]) -> None:
    print("blocked:", out["blocked"])
    if out.get("errors"):
        for e in out["errors"]:
            print("  -", e)
    if out.get("steps"):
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


def _build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Groq-backed dynamic advice composer")
    sub = ap.add_subparsers(dest="cmd")

    # From explicit scores
    a = sub.add_parser("from-scores", help="Compose using provided PWS/Risk scores")
    a.add_argument("--label", required=True, help="e.g., 'tomato|early_blight'")
    a.add_argument("--region", required=True)
    a.add_argument("--season", required=True)
    a.add_argument("--stage", default="vegetative")
    a.add_argument("--pws", type=float, required=True)
    a.add_argument("--risk", type=float, required=True)
    a.add_argument("--badge", type=str, choices=["green","amber","red"], required=True)
    a.set_defaults(func=_cli_compose_from_scores)

    # Live (compute risk from weather; optional planting score via calendars)
    b = sub.add_parser("live", help="Compose using live/fresh-cache weather")
    b.add_argument("--label", required=True)
    b.add_argument("--region", required=True)
    b.add_argument("--season", required=True)
    b.add_argument("--stage", default="vegetative")
    b.add_argument("--lat", type=float, required=True)
    b.add_argument("--lon", type=float, required=True)
    b.add_argument("--days", type=int, default=7)
    b.add_argument("--date", type=str, help="YYYY-MM-DD for planting score (optional)")
    b.set_defaults(func=_cli_compose_live)

    return ap


def main(argv: Optional[list[str]] = None) -> int:
    ap = _build_argparser()
    args = ap.parse_args(argv)
    if not hasattr(args, "func"):
        ap.print_help()
        return 2
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
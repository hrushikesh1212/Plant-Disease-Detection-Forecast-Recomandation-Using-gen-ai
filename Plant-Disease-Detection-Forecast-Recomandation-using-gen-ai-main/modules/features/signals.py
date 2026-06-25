# modules/features/signals.py
"""
Phase-2: Agronomic signals
--------------------------
This module computes two user-facing signals used by the UI and advice engine:

1) Planting Window Score (0–1)
   - Peak (=1.0) at the midpoint of the crop's sowing window for a region/season.
   - Triangular decay to 0.0 at the window edges, and continues to decay outside
     the window up to one extra window width (soft landing), then clamps at 0.0.

2) Disease–Weather Risk (0–1) + badge color
   - Uses the next N days (default 7) of normalized weather and per-disease
     "favorable bands" (temp °C, RH %, rain hours).
   - Daily favorability = weighted sum of band matches:
        temp 0.4, RH 0.4, rain_hours 0.2 (tweak later if needed)
   - Aggregate risk = mean of daily favorabilities over horizon.
   - Badge:  score < 0.33 → 'green' ; < 0.66 → 'amber' ; else 'red'.

Inputs & Contracts
------------------
Calendars CSV (data/calendars.csv):
  region, crop, season, sow_start, sow_end, harvest_start, harvest_end, source_note
    - Dates are ISO (YYYY-MM-DD).

Forecast (normalized dict) as produced by modules.weather.client.normalize_open_meteo():
  {
    "daily": {
      "time": [... YYYY-MM-DD ...],
      "tmax_c": [...],
      "tmin_c": [...],
      "rh_mean_pct": [...],
      "precip_mm": [...],
      "precip_hours": [...]
    },
    "units": {"temp":"°C","rh":"%","precip":"mm","hours":"h"},
    ...
  }

Threshold bands (see modules.features.thresholds):
  Bands(temp=(min,max), rh=(min,max), rain_hours=(min,max))

Public API
----------
planting_window_score(target_date, calendar_row) -> float
planting_window_score_for(region, crop, season, target_date_str, settings=None) -> float

disease_weather_risk(forecast, bands, horizon_days=7) -> dict
  returns: {"score": float, "badge": "green|amber|red", "daily": [ {...}, ... ]}

CLI
---
# 1) compute planting score using calendars.csv
python -m modules.features.signals --planting-score --region Telangana --crop tomato --season kharif --date 2025-10-17

# 2) compute disease risk using cached/live weather and thresholds
python -m modules.features.signals --risk-score --crop tomato --disease early_blight --lat 17.385 --lon 78.487 --days 7
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from modules.core.config import get_settings, Settings
from modules.features.thresholds import Bands, get_bands
from modules.weather.client import get_weather


# ------------ Planting Window Score ------------

@dataclass(frozen=True)
class CalendarRow:
    region: str
    crop: str
    season: str
    sow_start: date
    sow_end: date
    harvest_start: Optional[date]
    harvest_end: Optional[date]


def _parse_iso(d: str) -> date:
    return datetime.strptime(d.strip(), "%Y-%m-%d").date()


def _load_calendars(path: Path) -> List[CalendarRow]:
    if not path.exists():
        raise FileNotFoundError(f"Calendars CSV not found: {path}")
    rows: List[CalendarRow] = []
    with path.open("r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        required = {
            "region",
            "crop",
            "season",
            "sow_start",
            "sow_end",
            "harvest_start",
            "harvest_end",
            "source_note",
        }
        missing = required - set(rdr.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns: {sorted(missing)}")
        for i, r in enumerate(rdr, start=2):
            try:
                rows.append(
                    CalendarRow(
                        region=r["region"].strip(),
                        crop=r["crop"].strip(),
                        season=r["season"].strip(),
                        sow_start=_parse_iso(r["sow_start"]),
                        sow_end=_parse_iso(r["sow_end"]),
                        harvest_start=_parse_iso(r["harvest_start"]) if r["harvest_start"].strip() else None,
                        harvest_end=_parse_iso(r["harvest_end"]) if r["harvest_end"].strip() else None,
                    )
                )
            except Exception as e:
                raise ValueError(f"{path}:{i} invalid row: {e}")
    return rows


def planting_window_score(target_date: date, cal: CalendarRow) -> float:
    """
    Triangular score centered at sow-window midpoint. Let:
      m  = midpoint(sow_start, sow_end)
      w  = half-width in days = (sow_end - sow_start)/2 (at least 1)
      d  = |target_date - m| in days

    Inside the window (d <= w):        score = 1 - d / w
    Outside the window (d >  w):       score = max(0, 1 - (d - w) / (2w))
                                       (soft decay to 0 across one extra window width)

    Returns value in [0,1].
    """
    sow_start, sow_end = cal.sow_start, cal.sow_end
    if sow_end < sow_start:
        # swap if misordered
        sow_start, sow_end = sow_end, sow_start
    total = (sow_end - sow_start).days
    w = max(1, total / 2.0)
    m = sow_start + timedelta(days=total / 2.0)
    d = abs((target_date - m).days)
    if d <= w:
        score = 1.0 - (d / w)
    else:
        score = max(0.0, 1.0 - ((d - w) / (2.0 * w)))
    return round(float(score), 4)


def planting_window_score_for(
    region: str, crop: str, season: str, target_date_str: str, *, settings: Optional[Settings] = None
) -> float:
    s = settings or get_settings()
    rows = _load_calendars(s.paths.calendars_csv)
    target = _parse_iso(target_date_str)
    # simple exact match (case-insensitive)
    region_l, crop_l, season_l = region.lower(), crop.lower(), season.lower()
    matches = [
        r for r in rows
        if r.region.lower() == region_l and r.crop.lower() == crop_l and r.season.lower() == season_l
    ]
    if not matches:
        raise KeyError(f"No calendar row for ({region},{crop},{season}). Add to data/calendars.csv.")
    return planting_window_score(target, matches[0])


# ------------ Disease–Weather Risk ------------

def _within(x: float, lo: float, hi: float) -> float:
    """Return 1.0 if lo <= x <= hi else 0.0. (Hook for future soft-bands.)"""
    return 1.0 if (x >= lo and x <= hi) else 0.0


def _badge(score: float) -> str:
    if score < 0.33:
        return "green"
    if score < 0.66:
        return "amber"
    return "red"


def disease_weather_risk(
    forecast: Dict, bands: Bands, *, horizon_days: int = 7
) -> Dict:
    """
    Compute an aggregate 0–1 risk score using daily band matches.

    Daily favorability:
        temp_mean  in [temp_min, temp_max]  → 1 else 0 (weight 0.4)
        rh_mean    in [rh_min, rh_max]      → 1 else 0 (weight 0.4)
        rain_hours in [rain_min, rain_max]  → 1 else 0 (weight 0.2)

    Score = mean over next `horizon_days` days of the weighted daily favorability.
    """
    daily = forecast.get("daily", {})
    n = min(
        horizon_days,
        len(daily.get("time", [])),
        len(daily.get("tmax_c", [])),
        len(daily.get("tmin_c", [])),
        len(daily.get("rh_mean_pct", [])),
        len(daily.get("precip_hours", [])),
    )
    if n == 0:
        return {"score": 0.0, "badge": "green", "daily": []}

    w_temp, w_rh, w_rain = 0.4, 0.4, 0.2
    days_out: List[Dict] = []
    accum = 0.0

    for i in range(n):
        tmean = (float(daily["tmax_c"][i]) + float(daily["tmin_c"][i])) / 2.0
        rh = float(daily["rh_mean_pct"][i])
        rh = max(0.0, min(100.0, rh))  # clamp
        rain_h = float(daily["precip_hours"][i]) if "precip_hours" in daily else 0.0

        ft = _within(tmean, *bands.temp)
        fr = _within(rh, *bands.rh)
        fp = _within(rain_h, *bands.rain_hours)

        day_score = w_temp * ft + w_rh * fr + w_rain * fp
        accum += day_score

        days_out.append(
            {
                "date": daily["time"][i],
                "temp_mean_c": round(tmean, 2),
                "rh_mean_pct": round(rh, 1),
                "rain_hours": round(rain_h, 2),
                "score": round(day_score, 3),
                "flags": {
                    "temp_ok": bool(ft),
                    "rh_ok": bool(fr),
                    "rain_ok": bool(fp),
                },
            }
        )

    score = round(accum / n, 3)
    return {"score": score, "badge": _badge(score), "daily": days_out}


# ------------ CLI ------------

def _build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Compute planting score and disease–weather risk signals")

    # planting score
    ap.add_argument("--planting-score", action="store_true", help="Compute planting score")
    ap.add_argument("--region", type=str)
    ap.add_argument("--crop", type=str)
    ap.add_argument("--season", type=str)
    ap.add_argument("--date", type=str, dest="date_str", help="YYYY-MM-DD")

    # risk score
    ap.add_argument("--risk-score", action="store_true", help="Compute disease risk")
    ap.add_argument("--disease", type=str)
    ap.add_argument("--lat", type=float)
    ap.add_argument("--lon", type=float)
    ap.add_argument("--days", type=int, default=7)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_argparser().parse_args(argv)

    if args.planting_score:
        if not (args.region and args.crop and args.season and args.date_str):
            print("[ERROR] --planting-score needs --region --crop --season --date YYYY-MM-DD")
            return 2
        try:
            score = planting_window_score_for(args.region, args.crop, args.season, args.date_str)
            print(f"planting_window_score={score:.3f}")
            return 0
        except Exception as e:
            print(f"[PLANTING ERROR] {e}")
            return 1

    if args.risk_score:
        if not (args.crop and args.disease and args.lat is not None and args.lon is not None):
            print("[ERROR] --risk-score needs --crop --disease --lat --lon [--days N]")
            return 2
        try:
            bands = get_bands(args.crop, args.disease)
            state, fc = get_weather(args.lat, args.lon, args.days)
            if not fc:
                print(f"[WEATHER] state={state} (no data)")
                return 3
            out = disease_weather_risk(fc, bands, horizon_days=args.days)
            print(f"risk_score={out['score']:.3f} badge={out['badge']} source={state}")
            # print first day for quick glance
            if out["daily"]:
                d0 = out["daily"][0]
                print(f"day0: {d0['date']} score={d0['score']:.3f} temp={d0['temp_mean_c']}C rh={d0['rh_mean_pct']}% rain_h={d0['rain_hours']}")
            return 0
        except Exception as e:
            print(f"[RISK ERROR] {e}")
            return 1

    # default: print help
    _build_argparser().print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

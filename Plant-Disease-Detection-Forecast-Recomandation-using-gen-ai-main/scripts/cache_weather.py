#!/usr/bin/env python3
"""
Phase-1 utility: Fetch & cache 7-day weather for a given lat/lon using Open-Meteo.

Outputs a JSON blob matching our Weather cache contract:
{
  "provider": "open-meteo",
  "fetched_at": "...ISO8601...",
  "lat": 17.3,
  "lon": 78.5,
  "daily": {...subset we use...},
  "hourly": {...subset we use...},
  "units": {"temp": "°C", "rh": "%", "precip": "mm", "hours": "h"},
  "ttl_minutes": 720
}

Usage:
  python scripts/cache_weather.py --lat 17.385 --lon 78.487 --days 7 \
    --outfile data/samples/weather_sample.json --ttl 720

(You can later iterate regions in data/regions.csv and call this per row.)
"""

from __future__ import annotations
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "cache"
ARTIFACTS.mkdir(parents=True, exist_ok=True)

OPEN_METEO = "https://api.open-meteo.com/v1/forecast"

DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "precipitation_hours",
]
HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
]


def fetch_forecast(lat: float, lon: float, days: int, tz: str | None = None) -> dict:
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": ",".join(DAILY_VARS),
        "hourly": ",".join(HOURLY_VARS),
        "forecast_days": max(1, min(days, 16)),  # Open-Meteo caps to 16
        "timezone": tz or "auto",
    }
    r = requests.get(OPEN_METEO, params=params, timeout=20)
    r.raise_for_status()
    return r.json()


def normalize(payload: dict, lat: float, lon: float, ttl_minutes: int) -> dict:
    out = {
        "provider": "open-meteo",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "lat": lat,
        "lon": lon,
        "daily": {
            "time": payload.get("daily", {}).get("time", []),
            "tmax_c": payload.get("daily", {}).get("temperature_2m_max", []),
            "tmin_c": payload.get("daily", {}).get("temperature_2m_min", []),
            "rh_mean_pct": payload.get("daily", {}).get("relative_humidity_2m_mean", []),
            "precip_mm": payload.get("daily", {}).get("precipitation_sum", []),
            "precip_hours": payload.get("daily", {}).get("precipitation_hours", []),
        },
        "hourly": {
            "time": payload.get("hourly", {}).get("time", []),
            "temp_c": payload.get("hourly", {}).get("temperature_2m", []),
            "rh_pct": payload.get("hourly", {}).get("relative_humidity_2m", []),
            "precip_mm": payload.get("hourly", {}).get("precipitation", []),
        },
        "units": {"temp": "°C", "rh": "%", "precip": "mm", "hours": "h"},
        "ttl_minutes": ttl_minutes,
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, required=True, help="Latitude (decimal degrees)")
    ap.add_argument("--lon", type=float, required=True, help="Longitude (decimal degrees)")
    ap.add_argument("--days", type=int, default=7, help="Forecast days (1..16)")
    ap.add_argument("--outfile", type=Path, default=ROOT / "data" / "samples" / "weather_sample.json")
    ap.add_argument("--ttl", type=int, default=720, help="Cache TTL minutes (e.g., 12h)")
    ap.add_argument("--timezone", type=str, default=None, help="IANA timezone (e.g., Asia/Kolkata). Default auto")
    args = ap.parse_args()

    try:
        raw = fetch_forecast(args.lat, args.lon, args.days, tz=args.timezone)
    except Exception as e:
        print(f"[ERROR] Fetch failed: {e}", file=sys.stderr)
        sys.exit(1)

    norm = normalize(raw, args.lat, args.lon, args.ttl)

    # Ensure parent exists then write
    args.outfile.parent.mkdir(parents=True, exist_ok=True)
    with args.outfile.open("w", encoding="utf-8") as f:
        json.dump(norm, f, ensure_ascii=False, indent=2)

    # also drop a dated copy into artifacts/cache for the app to use later
    dated = ARTIFACTS / f"weather_{args.lat:.3f}_{args.lon:.3f}_{datetime.now().strftime('%Y%m%dT%H%M%SZ')}.json"
    with dated.open("w", encoding="utf-8") as f:
        json.dump(norm, f, ensure_ascii=False, indent=2)

    print(f"[OK] Cached weather → {args.outfile}")
    print(f"[OK] Artifacts copy → {dated}")


if __name__ == "__main__":
    main()

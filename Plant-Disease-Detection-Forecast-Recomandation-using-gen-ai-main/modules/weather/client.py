# modules/weather/client.py
"""
Open-Meteo client with offline-first caching.

Public API
----------
get_weather(lat, lon, days=7, *, settings=None, allow_stale=True)
  -> (state, data_or_none)
  where state ∈ {"live", "fresh_cache", "stale_cache", "missing"}

normalize_open_meteo(payload, lat, lon, ttl_minutes) -> dict

CLI
---
python -m modules.weather.client --lat 17.385 --lon 78.487 --days 7 --print
"""

from __future__ import annotations

import argparse
import datetime as _dt
from typing import Optional, Tuple, Dict, Any

# Third-party dep; keep the error helpful if it's missing
try:
    import requests
except Exception as e:  # pragma: no cover
    raise RuntimeError(
        "The 'requests' package is required for weather fetching.\n"
        "Install it in your environment:\n"
        "  pip install requests"
    ) from e

from modules.core.config import Settings, get_settings
from modules.core.logging import get_logger
from modules.core.cache import get_cached_weather, set_cached_weather

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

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


def fetch_open_meteo(
    lat: float, lon: float, days: int, tz: str | None = None, timeout: int = 20
) -> Dict[str, Any]:
    """
    Call Open-Meteo (no API key) and return the raw JSON.
    Raises requests.HTTPError on HTTP failures.
    """
    params = {
        "latitude": float(lat),
        "longitude": float(lon),
        "daily": ",".join(DAILY_VARS),
        "hourly": ",".join(HOURLY_VARS),
        "forecast_days": max(1, min(int(days), 16)),
        "timezone": tz or "auto",
    }
    r = requests.get(OPEN_METEO_URL, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


def normalize_open_meteo(payload: Dict[str, Any], lat: float, lon: float, ttl_minutes: int) -> Dict[str, Any]:
    """
    Normalize Open-Meteo payload into our stable contract (°C, %, mm, h).
    """
    daily = payload.get("daily", {}) or {}
    hourly = payload.get("hourly", {}) or {}
    now_iso = _dt.datetime.utcnow().replace(microsecond=0).isoformat() + "Z"

    out = {
        "provider": "open-meteo",
        "fetched_at": now_iso,
        "lat": float(lat),
        "lon": float(lon),
        "daily": {
            "time": daily.get("time", []) or [],
            "tmax_c": daily.get("temperature_2m_max", []) or [],
            "tmin_c": daily.get("temperature_2m_min", []) or [],
            "rh_mean_pct": daily.get("relative_humidity_2m_mean", []) or [],
            "precip_mm": daily.get("precipitation_sum", []) or [],
            "precip_hours": daily.get("precipitation_hours", []) or [],
        },
        "hourly": {
            "time": hourly.get("time", []) or [],
            "temp_c": hourly.get("temperature_2m", []) or [],
            "rh_pct": hourly.get("relative_humidity_2m", []) or [],
            "precip_mm": hourly.get("precipitation", []) or [],
        },
        "units": {"temp": "°C", "rh": "%", "precip": "mm", "hours": "h"},
        "ttl_minutes": int(ttl_minutes),
    }
    return out


def get_weather(
    lat: float,
    lon: float,
    days: int = 7,
    *,
    settings: Optional[Settings] = None,
    allow_stale: bool = True,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """
    Offline-first retrieval:
      1) Return fresh cache if available.
      2) If offline_mode → allow stale cache (if any).
      3) Otherwise try live fetch → write stable cache.
      4) On failure → allow stale cache if permitted.
    """
    s = settings or get_settings()
    log = get_logger()

    # 1) Fresh cache?
    try:
        state, data = get_cached_weather(lat, lon, days, allow_stale=False, settings=s)
        if state == "fresh":
            return "fresh_cache", data
    except Exception as e:  # cache is best-effort; don't crash
        log.warning("weather cache read failed (fresh): %s", e)

    # 2) Offline? then stale is acceptable
    if s.offline_mode:
        try:
            state, data = get_cached_weather(lat, lon, days, allow_stale=True, settings=s)
            if state in {"fresh", "stale"}:
                return ("fresh_cache" if state == "fresh" else "stale_cache"), data
        except Exception as e:
            log.warning("weather cache read failed (offline/stale): %s", e)
        return "missing", None

    # 3) Live fetch
    try:
        raw = fetch_open_meteo(lat, lon, days, tz="auto")
        norm = normalize_open_meteo(raw, lat, lon, s.cache_ttl_minutes)
        # write stable cache
        try:
            set_cached_weather(lat, lon, days, norm, s.cache_ttl_minutes, settings=s)
        except Exception as e:
            log.warning("weather cache write failed: %s", e)
        return "live", norm
    except Exception as e:
        log.warning("weather live fetch failed: %s", e)

    # 4) Fallback to stale if allowed
    if allow_stale:
        try:
            state, data = get_cached_weather(lat, lon, days, allow_stale=True, settings=s)
            if state in {"fresh", "stale"}:
                return ("fresh_cache" if state == "fresh" else "stale_cache"), data
        except Exception as e:
            log.warning("weather cache read failed (fallback): %s", e)

    return "missing", None


# ---------------- CLI ---------------- #

def _build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Open-Meteo client (offline-first with cache)")
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--print", dest="do_print", action="store_true", help="Print a short summary")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    try:
        state, data = get_weather(args.lat, args.lon, args.days)
        print(f"state={state}")
        if not data:
            print("no data available")
            return 3
        if args.do_print:
            d = data.get("daily", {})
            k = len(d.get("time", []))
            first = 0 if k > 0 else None
            if first is not None:
                tmax0 = d.get("tmax_c", [""])[first]
                tmin0 = d.get("tmin_c", [""])[first]
                rh0 = d.get("rh_mean_pct", [""])[first]
                print(f"days={k} tmax0={tmax0} tmin0={tmin0} rh0={rh0}")
        return 0 if state in {"live", "fresh_cache", "stale_cache"} else 3
    except Exception as e:
        print(f"[WEATHER ERROR] {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

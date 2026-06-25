# modules/core/cache.py
"""
Disk cache for weather blobs (offline-first).

File layout
----------
<artifacts>/cache/
  weather_<lat>_<lon>_<days>d.json     # stable key (preferred)
  weather_<lat>_<lon>_<timestamp>.json # legacy rolling files are tolerated on read

Where each JSON blob minimally includes:
  {
    "provider": "open-meteo",
    "fetched_at": "2025-10-16T18:05:47Z",   # optional (from provider)
    "lat": 17.385, "lon": 78.487,
    "daily": {...}, "hourly": {...},
    "units": {...},
    "ttl_minutes": 720,                     # required for freshness
    "cached_at": "2025-10-16T18:06:12Z"     # added by this cache
  }

Public API
----------
get_cached_weather(lat, lon, days, allow_stale=False, settings=None)
  -> ("fresh"|"stale"|"missing", dict|None)

set_cached_weather(lat, lon, days, data, ttl_minutes, settings=None)
  -> Path to the stable cache file

CLI (for quick checks)
----------------------
# write stable cache from a json (adds cached_at)
/usr/bin/python -m modules.core.cache \
  --put --lat 17.385 --lon 78.487 --days 7 \
  --in data/samples/weather_sample.json --ttl 720

# read (fresh only)
/usr/bin/python -m modules.core.cache --get --lat 17.385 --lon 78.487 --days 7

# read allowing stale (simulates offline)
/usr/bin/python -m modules.core.cache --get --lat 17.385 --lon 78.487 --days 7 --allow-stale
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List

from modules.core.config import get_settings, Settings
from modules.core.logging import get_logger


# ---------- helpers ----------

def _iso_now_z() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _parse_iso_z(s: str) -> Optional[datetime]:
    """Parse ISO time; accepts '...Z' and plain ISO."""
    try:
        if s.endswith("Z"):
            s = s[:-1]
            dt = datetime.fromisoformat(s)
            return dt.replace(tzinfo=timezone.utc)
        return datetime.fromisoformat(s).astimezone(timezone.utc)
    except Exception:
        return None


def _ensure_cache_dir(s: Settings) -> Path:
    d = s.paths.artifacts_dir / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _key(lat: float, lon: float, days: int) -> str:
    return f"weather_{lat:.3f}_{lon:.3f}_{int(days)}d.json"


def _stable_path(s: Settings, lat: float, lon: float, days: int) -> Path:
    return _ensure_cache_dir(s) / _key(lat, lon, days)


def _legacy_candidates(s: Settings, lat: float, lon: float) -> List[Path]:
    """Find old timestamped files (e.g., weather_17.385_78.487_20251016T180547Z.json)."""
    cache_dir = _ensure_cache_dir(s)
    pattern = re.compile(rf"^weather_{lat:.3f}_{lon:.3f}_\d{{8}}T\d{{6}}Z\.json$")
    return sorted([p for p in cache_dir.glob("weather_*.json") if pattern.match(p.name)])


def _age_minutes(cached_at: str) -> Optional[float]:
    dt = _parse_iso_z(cached_at)
    if not dt:
        return None
    now = datetime.now(timezone.utc)
    return (now - dt).total_seconds() / 60.0


# ---------- core API ----------

def get_cached_weather(
    lat: float,
    lon: float,
    days: int,
    allow_stale: bool = False,
    settings: Optional[Settings] = None,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """
    Return ("fresh"/"stale"/"missing", data).
    Freshness: age_minutes <= ttl_minutes (from file['ttl_minutes'] or settings.cache_ttl_minutes).
    """
    s = settings or get_settings()
    log = get_logger()
    path = _stable_path(s, lat, lon, days)

    def _read(path: Path) -> Optional[Dict[str, Any]]:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            log.warning("failed reading cache %s: %s", path, e)
            return None

    data = None
    if path.exists():
        data = _read(path)

    # fallback: try the newest legacy timestamped file if stable missing or unreadable
    if data is None:
        legacy = _legacy_candidates(s, lat, lon)
        if legacy:
            data = _read(legacy[-1])
            path = legacy[-1]

    if data is None:
        return "missing", None

    ttl = int(data.get("ttl_minutes") or s.cache_ttl_minutes or 720)
    cached_at = data.get("cached_at") or data.get("fetched_at")
    age = _age_minutes(cached_at) if cached_at else None

    if age is None:
        # cannot determine freshness -> treat as stale unless allow_stale=False
        return ("stale", data) if allow_stale else ("missing", None)

    if age <= ttl:
        return "fresh", data
    else:
        return ("stale", data) if allow_stale else ("missing", None)


def set_cached_weather(
    lat: float,
    lon: float,
    days: int,
    data: Dict[str, Any],
    ttl_minutes: int,
    settings: Optional[Settings] = None,
) -> Path:
    """
    Write the stable cache file. Adds/updates 'cached_at' and 'ttl_minutes'.
    Returns the path written.
    """
    s = settings or get_settings()
    path = _stable_path(s, lat, lon, days)
    blob = dict(data or {})
    blob["cached_at"] = _iso_now_z()
    blob["ttl_minutes"] = int(ttl_minutes)
    path.write_text(json.dumps(blob, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# ---------- CLI ----------

def _build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Disk cache helper for weather blobs")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--put", action="store_true", help="Write stable cache from an input JSON")
    g.add_argument("--get", action="store_true", help="Read cache for a key")

    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--days", type=int, default=7)

    # put
    ap.add_argument("--in", dest="in_path", type=str, help="Input JSON to cache")
    ap.add_argument("--ttl", dest="ttl", type=int, default=None, help="TTL minutes (overrides settings)")

    # get
    ap.add_argument("--allow-stale", action="store_true", help="Permit stale cache on read")

    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_argparser().parse_args(argv)
    s = get_settings()
    log = get_logger()

    if args.put:
        if not args.in_path:
            print("[ERROR] --put requires --in <path.json>")
            return 2
        src = Path(args.in_path)
        if not src.exists():
            print(f"[ERROR] input not found: {src}")
            return 2
        try:
            data = json.loads(src.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[ERROR] invalid JSON: {e}")
            return 2
        ttl = int(args.ttl) if args.ttl is not None else int(s.cache_ttl_minutes or 720)
        out = set_cached_weather(args.lat, args.lon, args.days, data, ttl, settings=s)
        print(f"[OK] wrote stable cache → {out}")
        return 0

    if args.get:
        state, data = get_cached_weather(args.lat, args.lon, args.days, allow_stale=args.allow_stale, settings=s)
        print(f"state={state}")
        if data is None:
            return 3
        # small summary
        daily = data.get("daily", {})
        k = len(daily.get("time", []) or [])
        print(f"days={k} cached_at={data.get('cached_at')} ttl={data.get('ttl_minutes')}")
        return 0 if state in {"fresh", "stale"} else 3

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

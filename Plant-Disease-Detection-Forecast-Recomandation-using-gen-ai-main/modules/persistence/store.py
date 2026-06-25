# modules/persistence/store.py
"""
Phase-2/3: Local persistence (SQLite) for history

Schema (history table)
----------------------
timestamp (ISO8601 UTC), region, crop, season,
diagnosis_label, confidence, top2 (JSON),
planting_window_score, disease_weather_risk,
advice_hash, user_notes

Public API
----------
record_event(payload: dict, *, settings=None) -> str   # returns rowid or ISO timestamp
list_history(filters: dict | None = None, limit: int = 50, *, settings=None) -> list[dict]
export_csv(path: str | Path, *, settings=None) -> int  # returns row count

CLI
---
# Insert from JSON file (keys per schema)
python -m modules.persistence.store --insert-json artifacts/sample_event.json

# Quick list (latest 10)
python -m modules.persistence.store --list --limit 10

# Filtered list
python -m modules.persistence.store --list --region Telangana --crop tomato

# Export to CSV
python -m modules.persistence.store --export artifacts/history_export.csv
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from modules.core.config import get_settings, Settings


TABLE_SQL = """
CREATE TABLE IF NOT EXISTS history (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  timestamp TEXT NOT NULL,
  region TEXT NOT NULL,
  crop TEXT NOT NULL,
  season TEXT NOT NULL,
  diagnosis_label TEXT NOT NULL,
  confidence REAL NOT NULL,
  top2 TEXT NOT NULL,  -- JSON string of [ [label, p], [label, p] ]
  planting_window_score REAL NOT NULL,
  disease_weather_risk REAL NOT NULL,
  advice_hash TEXT NOT NULL,
  user_notes TEXT
);
"""

SELECT_COLS = (
    "timestamp, region, crop, season, diagnosis_label, confidence, top2, "
    "planting_window_score, disease_weather_risk, advice_hash, user_notes"
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _ensure_db(conn: sqlite3.Connection) -> None:
    conn.execute(TABLE_SQL)
    conn.commit()


def _open_db(s: Settings) -> sqlite3.Connection:
    db_path = s.paths.app_db
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    _ensure_db(conn)
    return conn


def record_event(payload: Dict[str, Any], *, settings: Optional[Settings] = None) -> str:
    """
    Insert a row into history. Missing 'timestamp' is filled with current UTC.
    Required keys:
      region, crop, season, diagnosis_label, confidence, top2,
      planting_window_score, disease_weather_risk, advice_hash
    Optional: user_notes
    """
    s = settings or get_settings()
    conn = _open_db(s)

    ts = payload.get("timestamp") or _utc_now_iso()
    row = {
        "timestamp": ts,
        "region": str(payload["region"]),
        "crop": str(payload["crop"]),
        "season": str(payload["season"]),
        "diagnosis_label": str(payload["diagnosis_label"]),
        "confidence": float(payload["confidence"]),
        "top2": json.dumps(payload.get("top2") or []),
        "planting_window_score": float(payload["planting_window_score"]),
        "disease_weather_risk": float(payload["disease_weather_risk"]),
        "advice_hash": str(payload["advice_hash"]),
        "user_notes": str(payload.get("user_notes") or ""),
    }
    with conn:
        conn.execute(
            """
            INSERT INTO history (
              timestamp, region, crop, season, diagnosis_label, confidence, top2,
              planting_window_score, disease_weather_risk, advice_hash, user_notes
            ) VALUES (:timestamp, :region, :crop, :season, :diagnosis_label, :confidence, :top2,
                      :planting_window_score, :disease_weather_risk, :advice_hash, :user_notes)
            """,
            row,
        )
    conn.close()
    return ts


def list_history(
    filters: Optional[Dict[str, Any]] = None,
    limit: int = 50,
    *,
    settings: Optional[Settings] = None,
) -> List[Dict[str, Any]]:
    s = settings or get_settings()
    conn = _open_db(s)
    where = []
    params: Dict[str, Any] = {}

    if filters:
        for key in ("region", "crop", "season", "diagnosis_label"):
            if key in filters and filters[key]:
                where.append(f"{key} = :{key}")
                params[key] = filters[key]

    sql = f"SELECT {SELECT_COLS} FROM history"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY id DESC LIMIT :limit"
    params["limit"] = int(limit)

    out: List[Dict[str, Any]] = []
    for row in conn.execute(sql, params):
        d = {
            "timestamp": row[0],
            "region": row[1],
            "crop": row[2],
            "season": row[3],
            "diagnosis_label": row[4],
            "confidence": float(row[5]),
            "top2": json.loads(row[6] or "[]"),
            "planting_window_score": float(row[7]),
            "disease_weather_risk": float(row[8]),
            "advice_hash": row[9],
            "user_notes": row[10] or "",
        }
        out.append(d)
    conn.close()
    return out


def export_csv(path: str | Path, *, settings: Optional[Settings] = None) -> int:
    import csv
    s = settings or get_settings()
    conn = _open_db(s)
    cur = conn.execute(f"SELECT {SELECT_COLS} FROM history ORDER BY id DESC")
    rows = cur.fetchall()
    headers = [
        "timestamp", "region", "crop", "season", "diagnosis_label", "confidence",
        "top2", "planting_window_score", "disease_weather_risk", "advice_hash", "user_notes"
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for r in rows:
            w.writerow(list(r))
    conn.close()
    return len(rows)


# ---------------- CLI ---------------- #

def _build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="History persistence (SQLite)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--insert-json", type=str, help="Path to JSON with event payload")
    g.add_argument("--list", action="store_true", help="List recent entries")
    g.add_argument("--export", type=str, help="Export all rows to CSV at the given path")

    ap.add_argument("--limit", type=int, default=10, help="Limit for listing")
    ap.add_argument("--region", type=str)
    ap.add_argument("--crop", type=str)
    ap.add_argument("--season", type=str)
    ap.add_argument("--diagnosis_label", type=str)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = _build_argparser()
    args = ap.parse_args(argv)

    if args.insert_json:
        p = Path(args.insert_json)
        if not p.exists():
            print(f"[ERROR] JSON not found: {p}")
            return 2
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[ERROR] invalid JSON: {e}")
            return 2
        ts = record_event(payload)
        print(f"[OK] inserted at {ts}")
        return 0

    if args.list:
        filt = {k: getattr(args, k) for k in ("region", "crop", "season", "diagnosis_label") if getattr(args, k)}
        rows = list_history(filters=filt, limit=args.limit)
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0

    if args.export:
        n = export_csv(args.export)
        print(f"[OK] exported {n} rows → {args.export}")
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

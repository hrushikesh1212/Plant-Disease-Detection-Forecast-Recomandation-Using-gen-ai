# Phase-1 Schema & Contract Checklist

This file is your manual gate for Phase-1. Tick every box before moving to Phase-2.

---

## 1) `data/labels.txt` (strict)
- [ ] Exactly 6 lines, **no empty lines**, **no duplicates**.
- [ ] Format per line: `crop|disease` (lowercase, snake_case).
- [ ] Order locked for ONNX export:
  1. tomato|early_blight
  2. tomato|late_blight
  3. potato|early_blight
  4. potato|late_blight
  5. rice|blast
  6. rice|sheath_blight

## 2) `data/kb_advice.csv` (header only for Phase-1)
- [ ] File exists with **exact header only** (UTF-8, comma-separated, no BOM):
crop,disease,stage,advice_text,safety_note,phi_days,wh_days,dose_min,dose_max,unit,source_url,locale

pgsql
Copy code

## 3) `data/regions.csv` (header only)
- [ ] File exists with **exact header only**:
region_name,lat,lon,timezone

pgsql
Copy code

## 4) `data/calendars.csv` (header only)
- [ ] File exists with **exact header only**:
region,crop,season,sow_start,sow_end,harvest_start,harvest_end,source_note

pgsql
Copy code

## 5) `data/thresholds.csv` (header only)
- [ ] File exists with **exact header only**:
crop,disease,var,value

markdown
Copy code
- [ ] `var ∈ {temp_min,temp_max,rh_min,rh_max,rain_hours_min,rain_hours_max}` (to be enforced in Phase-2 IO).

## 6) Weather cache sample (for offline-first demo)
- [ ] `data/samples/weather_sample.json` exists and is **non-empty**.
- [ ] JSON has top-level keys:
  - `provider`, `fetched_at`, `lat`, `lon`, `daily`, `hourly`, `units`, `ttl_minutes`.

---

## Phase-1 “DONE” criteria (must all be true)
- [ ] All files above exist with **exact headers** and **no extra commas/spaces**.
- [ ] `labels.txt` matches the **intended ONNX class order** (recorded here).
- [ ] A weather sample JSON is cached and a dated copy exists under `artifacts/cache/`.
- [ ] You can point a reviewer to this file and they can verify Phase-1 without running the app.

> Next phase will implement strict IO/schema validation and wire these contracts into the app.


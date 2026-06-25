# modules/core/config.py
"""
App configuration loader (Phase-2)

Purpose
-------
- Load app toggles from YAML + env overrides.
- Build canonical Paths for all important files/dirs.
- Provide a typed Settings object to the app.
- Validate *required* Phase-1 artifacts exist (hard fail) and
  mark *optional* assets (like models) as soft warnings.

Files read
----------
- config/app.yaml     (optional; env can override)
- config/paths.yaml   (optional; overrides default paths)
- Environment vars:
    AG_OFFLINE_MODE               (true/false/1/0)
    AG_CACHE_TTL_MINUTES          (int)
    AG_DEFAULT_REGION             (str)
    AG_LANGUAGE                   (str)
    AG_CONFIDENCE_THRESHOLD       (float)
    AG_PATHS_FILE                 (path to alt paths.yaml)

Public API
----------
- get_settings(root: Path = ROOT) -> Settings
- validate_paths(settings: Settings) -> list[str]  # returns warnings (e.g., missing model)
- main(argv)  # CLI: --print, --validate

Usage
-----
  python -m modules.core.config --print
  python -m modules.core.config --validate
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List

# Try to load .env file if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv is optional, env vars might be set otherwise

try:
    import yaml  # PyYAML
except Exception as e:
    raise RuntimeError(
        "PyYAML not installed. Install with: pip install pyyaml"
    ) from e

# Repo root (agri-assist/)
ROOT = Path(__file__).resolve().parents[2]

# ----- Dataclasses -----


@dataclass(frozen=True)
class Paths:
    root: Path
    data_dir: Path
    models_dir: Path
    artifacts_dir: Path

    # data files
    labels_txt: Path
    kb_advice_csv: Path
    regions_csv: Path
    calendars_csv: Path
    thresholds_csv: Path
    weather_sample_json: Path  # for offline demo

    # models
    onnx_file: Path
    normalization_json: Path

    # artifacts
    logs_dir: Path
    app_db: Path
    app_log: Path


@dataclass(frozen=True)
class Settings:
    offline_mode: bool
    cache_ttl_minutes: int
    default_region: str | None
    language: str
    confidence_threshold: float
    gemini_api_key: str | None
    paths: Paths


# ----- Defaults & helpers -----


def _as_bool(val: str | bool | None) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    return str(val).strip().lower() in {"1", "true", "yes", "y", "on"}


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level YAML must be a mapping/object")
    return data


def _build_paths(root: Path, overrides: Dict[str, Any]) -> Paths:
    # Base directories
    data_dir = Path(overrides.get("data_dir", root / "data"))
    models_dir = Path(overrides.get("models_dir", root / "models"))
    artifacts_dir = Path(overrides.get("artifacts_dir", root / "artifacts"))

    # Data files (Phase-1 contracts)
    labels_txt = Path(overrides.get("labels_txt", data_dir / "labels.txt"))
    kb_advice_csv = Path(overrides.get("kb_advice_csv", data_dir / "kb_advice.csv"))
    regions_csv = Path(overrides.get("regions_csv", data_dir / "regions.csv"))
    calendars_csv = Path(overrides.get("calendars_csv", data_dir / "calendars.csv"))
    thresholds_csv = Path(overrides.get("thresholds_csv", data_dir / "thresholds.csv"))
    weather_sample_json = Path(
        overrides.get("weather_sample_json", data_dir / "samples" / "weather_sample.json")
    )

    # Models
    onnx_file = Path(overrides.get("onnx_file", models_dir / "cnn.onnx"))
    normalization_json = Path(overrides.get("normalization_json", models_dir / "normalization.json"))

    # Artifacts
    logs_dir = Path(overrides.get("logs_dir", artifacts_dir / "logs"))
    app_db = Path(overrides.get("app_db", artifacts_dir / "app.db"))
    app_log = Path(overrides.get("app_log", logs_dir / "app.log"))

    return Paths(
        root=root,
        data_dir=data_dir,
        models_dir=models_dir,
        artifacts_dir=artifacts_dir,
        labels_txt=labels_txt,
        kb_advice_csv=kb_advice_csv,
        regions_csv=regions_csv,
        calendars_csv=calendars_csv,
        thresholds_csv=thresholds_csv,
        weather_sample_json=weather_sample_json,
        onnx_file=onnx_file,
        normalization_json=normalization_json,
        logs_dir=logs_dir,
        app_db=app_db,
        app_log=app_log,
    )


def _merge_app_config(file_cfg: Dict[str, Any]) -> Dict[str, Any]:
    # Defaults
    cfg = {
        "offline_mode": False,
        "cache_ttl_minutes": 720,
        "default_region": None,
        "language": "en",
        "confidence_threshold": 0.55,
        "gemini_api_key": None,
    }
    cfg.update(file_cfg or {})

    # Env overrides
    if "GEMINI_API_KEY" in os.environ:
        cfg["gemini_api_key"] = os.environ["GEMINI_API_KEY"]
    if "AG_OFFLINE_MODE" in os.environ:
        cfg["offline_mode"] = _as_bool(os.environ.get("AG_OFFLINE_MODE"))
    if "AG_CACHE_TTL_MINUTES" in os.environ:
        cfg["cache_ttl_minutes"] = int(os.environ["AG_CACHE_TTL_MINUTES"])
    if "AG_DEFAULT_REGION" in os.environ:
        cfg["default_region"] = os.environ["AG_DEFAULT_REGION"]
    if "AG_LANGUAGE" in os.environ:
        cfg["language"] = os.environ["AG_LANGUAGE"]
    if "AG_CONFIDENCE_THRESHOLD" in os.environ:
        cfg["confidence_threshold"] = float(os.environ["AG_CONFIDENCE_THRESHOLD"])

    return cfg


# ----- Public API -----


def get_settings(root: Path = ROOT) -> Settings:
    """
    Load config/app.yaml & config/paths.yaml (if present), apply env overrides,
    and return a typed Settings with canonical Paths.
    """
    app_yaml = root / "config" / "app.yaml"
    # Allow env to point to a different paths file
    paths_yaml = Path(os.environ.get("AG_PATHS_FILE", root / "config" / "paths.yaml"))

    app_cfg = _load_yaml(app_yaml)
    path_overrides = _load_yaml(paths_yaml)

    cfg = _merge_app_config(app_cfg)
    paths = _build_paths(root, path_overrides)

    return Settings(
        offline_mode=_as_bool(cfg.get("offline_mode")),
        cache_ttl_minutes=int(cfg.get("cache_ttl_minutes", 720)),
        default_region=cfg.get("default_region"),
        language=str(cfg.get("language", "en")),
        confidence_threshold=float(cfg.get("confidence_threshold", 0.55)),
        gemini_api_key=cfg.get("gemini_api_key"),
        paths=paths,
    )


def validate_paths(settings: Settings) -> List[str]:
    """
    Ensure *required* Phase-1 artifacts exist (hard fail at app bootstrap if missing).
    Return a list of warnings for optional files (like models).
    """
    p = settings.paths

    # Required Phase-1 files
    required = [
        p.labels_txt,
        p.kb_advice_csv,
        p.regions_csv,
        p.calendars_csv,
        p.thresholds_csv,
    ]
    missing_required = [str(x) for x in required if not x.exists()]
    if missing_required:
        raise FileNotFoundError(
            "Missing required data files:\n  - " + "\n  - ".join(missing_required)
        )

    # Required directories
    for d in [p.data_dir, p.models_dir, p.artifacts_dir, p.logs_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Optional (soft) checks: model files
    warnings: List[str] = []
    if not p.onnx_file.exists():
        warnings.append(f"Model not found: {p.onnx_file} (the app will show a card until you add it)")
    if not p.normalization_json.exists():
        warnings.append(f"Normalization not found: {p.normalization_json} (vision preprocessing will be blocked)")

    # Optional: weather sample for offline demo
    if not p.weather_sample_json.exists():
        warnings.append(f"Weather sample not found: {p.weather_sample_json} (offline demo still OK if artifacts/cache has entries)")

    # Ensure log file exists
    p.app_log.parent.mkdir(parents=True, exist_ok=True)
    if not p.app_log.exists():
        try:
            p.app_log.touch()
        except Exception:
            # non-fatal; Streamlit logger can create it later
            pass

    return warnings


# ----- CLI -----


def _build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Config loader and path validator")
    ap.add_argument("--root", type=Path, default=ROOT, help="Repo root (agri-assist/)")
    ap.add_argument("--print", dest="do_print", action="store_true", help="Print resolved settings")
    ap.add_argument("--validate", action="store_true", help="Validate required files & dirs")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_argparser()
    args = ap.parse_args(argv)

    try:
        settings = get_settings(args.root)
        if args.do_print:
            # Pretty print minimal view without leaking full paths repeatedly
            p = settings.paths
            print("Settings:")
            print(f"  offline_mode: {settings.offline_mode}")
            print(f"  cache_ttl_minutes: {settings.cache_ttl_minutes}")
            print(f"  default_region: {settings.default_region}")
            print(f"  language: {settings.language}")
            print(f"  confidence_threshold: {settings.confidence_threshold}")
            print("Paths:")
            for k, v in {
                "data_dir": p.data_dir,
                "models_dir": p.models_dir,
                "artifacts_dir": p.artifacts_dir,
                "labels_txt": p.labels_txt,
                "kb_advice_csv": p.kb_advice_csv,
                "regions_csv": p.regions_csv,
                "calendars_csv": p.calendars_csv,
                "thresholds_csv": p.thresholds_csv,
                "weather_sample_json": p.weather_sample_json,
                "onnx_file": p.onnx_file,
                "normalization_json": p.normalization_json,
                "logs_dir": p.logs_dir,
                "app_db": p.app_db,
                "app_log": p.app_log,
            }.items():
                print(f"  {k}: {v}")

        if args.validate:
            warns = validate_paths(settings)
            if warns:
                print("\nWarnings:")
                for w in warns:
                    print(f"  - {w}")

        # default behavior if no flags: print + validate
        if not args.do_print and not args.validate:
            warns = validate_paths(settings)
            p = settings.paths
            print(f"[OK] Config loaded (lang={settings.language}, offline={settings.offline_mode})")
            if warns:
                print("Warnings:")
                for w in warns:
                    print(f"  - {w}")

        return 0
    except FileNotFoundError as e:
        print(f"[MISSING] {e}", flush=True)
        return 3
    except Exception as e:
        print(f"[ERROR] {type(e).__name__}: {e}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

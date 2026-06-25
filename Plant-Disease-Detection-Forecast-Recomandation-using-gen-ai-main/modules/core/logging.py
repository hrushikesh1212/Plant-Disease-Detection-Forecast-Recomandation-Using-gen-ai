# modules/core/logging.py
"""
Lightweight logging setup for the Streamlit, single-process app.

Goals
-----
- One place to configure console + file logging.
- Safe under Streamlit re-runs (no duplicate handlers).
- Writes to artifacts/logs/app.log (from Settings).
- Small helpers for user-visible warnings later.

Public API
---------
- setup_logging(settings: Settings, console_level='INFO', file_level='DEBUG') -> logging.Logger
- get_logger(name: str = "agri") -> logging.Logger

CLI
---
python -m modules.core.logging --print
python -m modules.core.logging --test
python -m modules.core.logging --console INFO --file DEBUG
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Optional

from .config import Settings, get_settings, validate_paths

# Default logger name for the app
LOGGER_NAME = "agri"


def _level_from_str(s: str, default: int) -> int:
    try:
        return getattr(logging, s.upper())
    except Exception:
        return default


def setup_logging(
    settings: Settings,
    console_level: str = "INFO",
    file_level: str = "DEBUG",
) -> logging.Logger:
    """
    Configure a named logger with a console handler and a file handler.
    Idempotent: calling multiple times won't duplicate handlers.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.DEBUG)  # capture everything; handlers filter

    # Respect env overrides if present
    console_level = os.getenv("AG_LOG_CONSOLE_LEVEL", console_level)
    file_level = os.getenv("AG_LOG_FILE_LEVEL", file_level)

    # Clear existing app handlers (important for Streamlit reruns)
    # but only for our named logger, not the root logger.
    if logger.handlers:
        for h in list(logger.handlers):
            logger.removeHandler(h)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(_level_from_str(console_level, logging.INFO))
    ch.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))

    # File handler (ensure directory exists via validate_paths)
    settings.paths.logs_dir.mkdir(parents=True, exist_ok=True)
    fh_path = settings.paths.app_log
    fh = logging.FileHandler(fh_path, encoding="utf-8")
    fh.setLevel(_level_from_str(file_level, logging.DEBUG))
    fh.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )

    logger.addHandler(ch)
    logger.addHandler(fh)

    logger.debug("Logger initialized (console=%s, file=%s, path=%s)",
                 console_level, file_level, fh_path)
    return logger


def get_logger(name: str = LOGGER_NAME) -> logging.Logger:
    """
    Retrieve the app logger. Call setup_logging() once during app bootstrap
    (or use the CLI below) before using this.
    """
    return logging.getLogger(name)


# ---------------- CLI ---------------- #

def _build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="App logging setup and smoke test")
    ap.add_argument("--console", default="INFO", help="Console level (e.g., DEBUG, INFO, WARNING)")
    ap.add_argument("--file", dest="file_level", default="DEBUG", help="File level (e.g., DEBUG, INFO)")
    ap.add_argument("--print", dest="do_print", action="store_true", help="Print resolved log file path")
    ap.add_argument("--test", action="store_true", help="Emit a few test log lines")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    try:
        settings = get_settings()
        # Ensure required paths/files exist (creates logs dir if missing)
        _ = validate_paths(settings)
        logger = setup_logging(settings, console_level=_build_argparser().parse_args(argv).console,
                               file_level=_build_argparser().parse_args(argv).file_level)

        args = _build_argparser().parse_args(argv)

        if args.do_print:
            print(f"Log file: {settings.paths.app_log}")

        if args.test:
            logger.debug("test DEBUG line")
            logger.info("test INFO line")
            logger.warning("test WARNING line")
            logger.error("test ERROR line")
            print("Wrote test lines to console and:", settings.paths.app_log)

        # default: if no flags, just print the path
        if not args.do_print and not args.test and args.console == "INFO" and args.file_level == "DEBUG":
            print(f"[OK] Logging ready → {settings.paths.app_log}")

        return 0
    except Exception as e:
        # We cannot rely on logging if setup failed; print to stdout.
        print(f"[LOGGING ERROR] {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

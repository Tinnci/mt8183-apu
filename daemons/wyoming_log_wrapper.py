#!/usr/bin/env python3
"""Launcher wrapper that enables structured_log before running wyoming_satellite."""
from __future__ import annotations

import logging
from pathlib import Path
import runpy
import sys

OPT_DIR = Path("/opt/mtk-apu")
if OPT_DIR.is_dir() and str(OPT_DIR) not in sys.path:
    sys.path.insert(0, str(OPT_DIR))

try:
    from structured_log import configure_logging
except ImportError:  # pragma: no cover
    configure_logging = None


def main() -> None:
    if configure_logging is not None:
        level = logging.DEBUG if "--debug" in sys.argv[1:] else logging.INFO
        configure_logging("wyoming-satellite", level=level)
        # Prevent third-party modules calling basicConfig() from overriding our formatter.
        _orig_basic_config = logging.basicConfig
        logging.basicConfig = lambda *args, **kwargs: None  # type: ignore[assignment]
        _ = _orig_basic_config
    sys.argv = ["wyoming_satellite", *sys.argv[1:]]
    runpy.run_module("wyoming_satellite", run_name="__main__")


if __name__ == "__main__":
    main()

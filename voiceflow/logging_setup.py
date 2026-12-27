# coding: utf-8
"""Unified rotating file logger for VoiceFlow."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from voiceflow import LOGS_DIR


def setup_logging(level: str = "INFO", log_dir: Path | None = None) -> logging.Logger:
    target_dir = log_dir or LOGS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    log_file = target_dir / "voiceflow.log"

    root_logger = logging.getLogger("voiceflow")
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    root_logger.propagate = False

    if not root_logger.handlers:
        fmt = logging.Formatter(
            "%(asctime)s.%(msecs)03d %(levelname)-5s [%(module)16s:%(lineno)-3d] %(message)s",
            datefmt="%H:%M:%S",
        )
        fh = RotatingFileHandler(
            log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        fh.setFormatter(fmt)
        root_logger.addHandler(fh)

    return root_logger


logger = setup_logging()

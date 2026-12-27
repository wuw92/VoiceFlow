# coding: utf-8
"""Isolate pytest runs from the live user %LOCALAPPDATA%\\VoiceFlow directory."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile

_CREATED_TEMP_DIR: str = ""


def pytest_configure(config) -> None:
    global _CREATED_TEMP_DIR
    if not os.environ.get("VOICEFLOW_DATA_DIR", "").strip():
        _CREATED_TEMP_DIR = tempfile.mkdtemp(prefix="voiceflow_pytest_")
        os.environ["VOICEFLOW_DATA_DIR"] = _CREATED_TEMP_DIR


def pytest_unconfigure(config) -> None:
    global _CREATED_TEMP_DIR
    if _CREATED_TEMP_DIR:
        vf_logger = logging.getLogger("voiceflow")
        for h in list(vf_logger.handlers):
            try:
                h.flush()
                h.close()
                vf_logger.removeHandler(h)
            except Exception:
                pass
        shutil.rmtree(_CREATED_TEMP_DIR, ignore_errors=True)
        _CREATED_TEMP_DIR = ""

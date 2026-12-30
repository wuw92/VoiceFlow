# coding: utf-8
"""VoiceFlow — Local-first single-process Windows voice dictation."""

import os
from pathlib import Path

__version__ = "1.0.3"


def _resolve_path_env(name: str, default: Path) -> Path:
    override = os.environ.get(name, "").strip()
    return Path(override) if override else default


def _resolve_user_data_dir() -> Path:
    """Keep all mutable user data outside the git repo (Windows %LOCALAPPDATA%\\VoiceFlow)."""
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    default = Path(local_app) / "VoiceFlow" if local_app else Path.home() / ".voiceflow"
    return _resolve_path_env("VOICEFLOW_DATA_DIR", default)


DATA_DIR = _resolve_user_data_dir()
LOGS_DIR = DATA_DIR / "logs"
MODELS_DIR = _resolve_path_env("VOICEFLOW_MODELS_DIR", DATA_DIR / "models")
RUNTIME_DIR = _resolve_path_env("VOICEFLOW_RUNTIME_DIR", DATA_DIR / "runtime")

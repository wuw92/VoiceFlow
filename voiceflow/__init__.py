# coding: utf-8
"""VoiceFlow — Local-first single-process Windows voice dictation."""

import os
from pathlib import Path
import shutil

__version__ = "1.0.0"

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
RUNTIME_DIR = ROOT_DIR / "runtime"


def _resolve_user_data_dir() -> Path:
    """Keep all mutable user data outside the git repo (Windows %LOCALAPPDATA%\\VoiceFlow)."""
    override = os.environ.get("VOICEFLOW_DATA_DIR", "").strip()
    if override:
        return Path(override)
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        return Path(local_app) / "VoiceFlow"
    return Path.home() / ".voiceflow"


DATA_DIR = _resolve_user_data_dir()
LOGS_DIR = DATA_DIR / "logs"


def migrate_legacy_repo_data() -> None:
    """One-time seamless migration from legacy repo-local data/ into %LOCALAPPDATA%\\VoiceFlow."""
    legacy_dir = ROOT_DIR / "data"
    if not legacy_dir.is_dir() or legacy_dir.resolve() == DATA_DIR.resolve():
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for fname in ("settings.json", "hotwords.txt", "rules.txt"):
        src = legacy_dir / fname
        dst = DATA_DIR / fname
        if src.is_file() and not dst.is_file():
            try:
                shutil.copy2(src, dst)
            except Exception:
                pass
    legacy_eval = legacy_dir / "eval_ring"
    dst_eval = DATA_DIR / "eval_ring"
    if legacy_eval.is_dir() and not dst_eval.exists():
        try:
            shutil.copytree(legacy_eval, dst_eval)
        except Exception:
            pass


if not os.environ.get("VOICEFLOW_DATA_DIR", "").strip():
    migrate_legacy_repo_data()

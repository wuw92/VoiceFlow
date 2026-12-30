# coding: utf-8
"""Single-source-of-truth configuration and hardware-adaptive engine policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import subprocess
import threading
from typing import Any, Dict, List, Optional, Tuple

import psutil

from voiceflow import DATA_DIR
from voiceflow.input.hotkey_spec import normalize_hotkey
from voiceflow.logging_setup import logger

SETTINGS_PATH = DATA_DIR / "settings.json"
SUPPORTED_ENGINES: Tuple[str, ...] = ("qwen3_asr", "fun_asr_nano", "x_asr")
_LEGACY_ENGINE_MAP: Dict[str, str] = {"sensevoice": "x_asr"}
_SAVE_LOCK = threading.Lock()
_HW_CACHE_LOCK = threading.Lock()
_HW_CACHE: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class AsrConfig:
    engine: str = "qwen3_asr"          # "qwen3_asr" | "fun_asr_nano" | "x_asr"
    language: str = "auto"             # "auto" | "zh" | "en" | "ja" | "ko" | "yue"
    use_gpu: bool = False
    idle_unload_minutes: int = 0       # 0 = keep resident; >0 auto-unloads VRAM/RAM when idle
    vad_min_seg_sec: float = 4.5
    vad_max_seg_sec: float = 12.0
    vad_silence_ms: int = 580
    vad_threshold: float = 0.5
    vad_hard_overlap: float = 0.6
    vad_trailing_min_seg_sec: float = 4.0
    vad_trailing_silence_ms: int = 620


@dataclass(frozen=True)
class PolishConfig:
    enabled: bool = False
    api_url: str = ""
    api_key: str = ""
    model: str = "gpt-4o-mini"
    timeout_sec: float = 2.5
    tier0_bypass: bool = True
    tier0_max_chars: int = 80
    speculative_pause_sec: float = 0.50
    block_min_chars: int = 48
    context_enabled: bool = False      # Explicit opt-in for sending window/caret context externally


@dataclass(frozen=True)
class InputConfig:
    key: str = "alt_gr"                # Single key, modifier chord (e.g. "ctrl+win"), combo ("alt+space"), or mouse ("x1"|"x2")
    mode: str = "auto"                 # "auto" | "hold" | "toggle"
    suppress: bool = True
    hold_threshold_sec: float = 0.35
    audio_device: str = ""
    preroll_ms: int = 450

    @property
    def input_type(self) -> str:
        return "mouse" if self.key.lower() in ("x1", "x2") else "keyboard"


@dataclass(frozen=True)
class UiConfig:
    hud_enabled: bool = True
    autostart: bool = False


@dataclass(frozen=True)
class StorageConfig:
    eval_ring_enabled: bool = True
    eval_ring_max_items: int = 50
    history_max_items: int = 20


@dataclass(frozen=True)
class AppConfig:
    asr: AsrConfig = field(default_factory=AsrConfig)
    polish: PolishConfig = field(default_factory=PolishConfig)
    input: InputConfig = field(default_factory=InputConfig)
    ui: UiConfig = field(default_factory=UiConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Optional[Dict[str, Any]]) -> "AppConfig":
        if not isinstance(raw, dict):
            return cls()

        def _clamp_f(val: Any, lo: float, hi: float, default: float) -> float:
            try:
                return max(lo, min(hi, float(val)))
            except (TypeError, ValueError):
                return default

        def _clamp_i(val: Any, lo: int, hi: int, default: int) -> int:
            try:
                return max(lo, min(hi, int(val)))
            except (TypeError, ValueError):
                return default

        a = raw.get("asr") if isinstance(raw.get("asr"), dict) else {}
        engine = str(a.get("engine", "qwen3_asr")).lower()
        engine = _LEGACY_ENGINE_MAP.get(engine, engine)
        if engine not in SUPPORTED_ENGINES:
            engine = "qwen3_asr"
        if "use_gpu" in a and "idle_unload_minutes" in a:
            auto_gpu, auto_idle = False, 0
        else:
            auto_gpu, auto_idle = derive_engine_policy(engine)
        asr_cfg = AsrConfig(
            engine=engine,
            language=str(a.get("language", "auto")) or "auto",
            use_gpu=bool(a["use_gpu"]) if "use_gpu" in a else auto_gpu,
            idle_unload_minutes=_clamp_i(a.get("idle_unload_minutes", auto_idle), 0, 120, auto_idle),
            vad_min_seg_sec=_clamp_f(a.get("vad_min_seg_sec", 4.5), 1.5, 12.0, 4.5),
            vad_max_seg_sec=_clamp_f(a.get("vad_max_seg_sec", 12.0), 6.0, 30.0, 12.0),
            vad_silence_ms=_clamp_i(a.get("vad_silence_ms", 580), 200, 2000, 580),
            vad_threshold=_clamp_f(a.get("vad_threshold", 0.5), 0.1, 0.9, 0.5),
            vad_hard_overlap=_clamp_f(a.get("vad_hard_overlap", 0.6), 0.0, 2.0, 0.6),
            vad_trailing_min_seg_sec=_clamp_f(a.get("vad_trailing_min_seg_sec", 4.0), 1.5, 12.0, 4.0),
            vad_trailing_silence_ms=_clamp_i(a.get("vad_trailing_silence_ms", 620), 250, 2500, 620),
        )

        p = raw.get("polish") if isinstance(raw.get("polish"), dict) else {}
        api_url = str(p.get("api_url", "")).strip()
        model = str(p.get("model", "gpt-4o-mini")).strip() or "gpt-4o-mini"
        polish_cfg = PolishConfig(
            enabled=bool(p.get("enabled", False)),
            api_url=api_url,
            api_key=str(p.get("api_key", "")),
            model=model,
            timeout_sec=_clamp_f(p.get("timeout_sec", 2.5), 1.0, 15.0, 2.5),
            tier0_bypass=bool(p.get("tier0_bypass", True)),
            tier0_max_chars=_clamp_i(p.get("tier0_max_chars", 80), 0, 200, 80),
            speculative_pause_sec=_clamp_f(p.get("speculative_pause_sec", 0.50), 0.25, 3.0, 0.50),
            block_min_chars=_clamp_i(p.get("block_min_chars", 48), 25, 200, 48),
            context_enabled=bool(p.get("context_enabled", False)),
        )

        inp = raw.get("input") if isinstance(raw.get("input"), dict) else {}
        key = normalize_hotkey(str(inp.get("key", "alt_gr")), fallback="alt_gr")
        mode = str(inp.get("mode", "auto")).lower()
        if mode not in ("auto", "hold", "toggle"):
            mode = "auto"
        input_cfg = InputConfig(
            key=key,
            mode=mode,
            suppress=bool(inp.get("suppress", True)),
            hold_threshold_sec=_clamp_f(inp.get("hold_threshold_sec", 0.35), 0.15, 1.0, 0.35),
            audio_device=str(inp.get("audio_device", "")),
            preroll_ms=_clamp_i(inp.get("preroll_ms", 450), 100, 800, 450),
        )

        u = raw.get("ui") if isinstance(raw.get("ui"), dict) else {}
        ui_cfg = UiConfig(
            hud_enabled=bool(u.get("hud_enabled", True)),
            autostart=bool(u.get("autostart", False)),
        )

        s = raw.get("storage") if isinstance(raw.get("storage"), dict) else {}
        storage_cfg = StorageConfig(
            eval_ring_enabled=bool(s.get("eval_ring_enabled", True)),
            eval_ring_max_items=_clamp_i(s.get("eval_ring_max_items", 50), 10, 200, 50),
            history_max_items=_clamp_i(s.get("history_max_items", 20), 5, 100, 20),
        )

        return cls(
            asr=asr_cfg,
            polish=polish_cfg,
            input=input_cfg,
            ui=ui_cfg,
            storage=storage_cfg,
        )


def derive_engine_policy(engine: str, hw: Optional[Dict[str, Any]] = None) -> Tuple[bool, int]:
    """Single source of truth for hardware-adaptive (use_gpu, idle_unload_minutes) per engine."""
    info = hw if hw is not None else detect_hardware()
    has_gpu = bool(info.get("has_discrete_gpu"))
    if (engine or "").lower() == "x_asr" or not has_gpu:
        return False, 0
    return True, 30


def load_config(path: Path = SETTINGS_PATH) -> AppConfig:
    """
    Load user settings from %LOCALAPPDATA%\\VoiceFlow\\settings.json.
    First-boot defaults are local-first and hardware-aware:
    - Discrete-GPU PC: Qwen3-ASR-1.7B + Vulkan GPU + 30-minute idle VRAM release.
    - Standard CPU PC: Qwen3-ASR-1.7B + CPU (falls back to X-ASR on <4-core / <8GB machines).
    """
    if not path.is_file():
        hw = detect_hardware()
        eng = hw["recommended_engine"]
        use_gpu, idle_min = derive_engine_policy(eng, hw)
        return merge_config_patch(AppConfig(), {
            "asr": {"engine": eng, "use_gpu": use_gpu, "idle_unload_minutes": idle_min},
            "polish": {"enabled": False},
        })
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return AppConfig.from_dict(raw)
    except Exception as e:
        logger.warning(f"Failed to load {path}, falling back to defaults: {e}")
        return AppConfig()


def save_config(cfg: AppConfig, path: Path = SETTINGS_PATH) -> AppConfig:
    """Atomically persist AppConfig to JSON."""
    with _SAVE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp.replace(path)
    return cfg


def merge_config_patch(base: AppConfig, patch: Dict[str, Any]) -> AppConfig:
    """Apply a partial nested dict update onto base and return a new validated AppConfig."""
    merged = base.to_dict()
    for section, values in (patch or {}).items():
        if section in merged and isinstance(merged[section], dict) and isinstance(values, dict):
            # When switching engine without explicitly setting GPU/idle, derive hardware policy in Python
            if section == "asr" and "engine" in values and "use_gpu" not in values:
                use_gpu, idle_min = derive_engine_policy(str(values["engine"]))
                values = {**values, "use_gpu": use_gpu, "idle_unload_minutes": values.get("idle_unload_minutes", idle_min)}
            merged[section].update(values)
    return AppConfig.from_dict(merged)


def _detect_windows_gpus() -> List[str]:
    if os.name != "nt":
        return []
    try:
        out = subprocess.check_output(
            [
                "powershell", "-NoProfile", "-Command",
                "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join '|'",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).decode("utf-8", errors="ignore").strip()
        return [x.strip() for x in out.split("|") if x.strip()]
    except Exception:
        return []


def detect_hardware(force_refresh: bool = False) -> Dict[str, Any]:
    """Probe CPU, RAM, discrete GPU, and recommended llama.cpp runtime backend."""
    global _HW_CACHE
    with _HW_CACHE_LOCK:
        if _HW_CACHE is not None and not force_refresh:
            return dict(_HW_CACHE)

    gpu_names = _detect_windows_gpus()
    virtual_keywords = ("microsoft remote display", "microsoft basic display", "hyper-v", "vmware", "virtualbox", "parsec", "idd ")
    discrete_gpus = [
        g for g in gpu_names
        if not any(vk in g.lower() for vk in virtual_keywords)
        and any(brand in g.lower() for brand in ("nvidia", "geforce", "rtx", "gtx", "quadro", "radeon", "rx ", "arc "))
    ]
    has_discrete_gpu = len(discrete_gpus) > 0
    recommended_backend = "vulkan" if has_discrete_gpu else "cpu"

    ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 1)
    cpu_physical = psutil.cpu_count(logical=False) or os.cpu_count() or 4

    info = {
        "cpu_physical": cpu_physical,
        "ram_gb": ram_gb,
        "discrete_gpus": discrete_gpus,
        "has_discrete_gpu": has_discrete_gpu,
        "recommended_llama_backend": recommended_backend,
        "recommended_engine": "qwen3_asr" if (has_discrete_gpu or (cpu_physical >= 4 and ram_gb >= 8.0)) else "x_asr",
    }
    with _HW_CACHE_LOCK:
        _HW_CACHE = dict(info)
    return info

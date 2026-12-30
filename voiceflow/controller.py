# coding: utf-8
"""
Single unidirectional dictation controller with immutable per-take DictationSession isolation.
Zero C/S masquerading, zero config monkey-patching, zero cross-session state bleed.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import uuid

import numpy as np

from voiceflow import MODELS_DIR
from voiceflow.asr.engine import AsrChunkResult, AsrWorker, merge_transcript_segment
from voiceflow.audio.capture import AudioCapture
from voiceflow.audio.vad import VadSegmenter, create_vad
from voiceflow.config import (
    AppConfig,
    SUPPORTED_ENGINES,
    derive_engine_policy,
    detect_hardware,
    load_config,
    merge_config_patch,
    save_config,
)
from voiceflow.input.hotkey import HotkeyManager
from voiceflow.lexicon.store import LexiconStore
from voiceflow.logging_setup import logger
from voiceflow.models_manager import ModelManager
from voiceflow.platform.win32 import (
    ClipboardPasteDeliverer,
    TextDeliverer,
    WindowSnapshot,
    capture_window_identity_fast,
    enrich_snapshot_with_uia,
    set_clipboard_text,
    set_windows_autostart,
    warm_uia_async,
)
from voiceflow.platform.workspace_context import extract_workspace_terms, format_asr_context
from voiceflow.polish.polisher import SessionPolisher
from voiceflow.polish.providers import OpenAICompatProvider
from voiceflow.polish.sanitizer import clean_disfluencies, sanitize_asr_text, trim_trailing_period
from voiceflow.storage.eval_ring import EvalRingStore, EvalSampleMeta
from voiceflow.storage.history import HistoryItem, RecentHistory
from voiceflow.ui.hud import StatusHUD


_ASR_CTX_TERM_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.\-+]{1,24}")
_STOP_SENTINEL = object()
_TAIL_DRAIN_FAST_SEC = 0.25        # Hard cap for local/low-latency microphones
_TAIL_DRAIN_SLOW_SEC = 0.38        # Extended cap for high-latency virtual/slow-opening microphones
_TAIL_DRAIN_COLD_SEC = 1.0         # Extra grace when key released before cold stream's first frame arrives
_TAIL_ALREADY_SILENT_MS = 120.0    # >= 120ms silent after observed speech -> 0ms drain wait
_TAIL_DECAY_SILENT_MS = 96.0       # 3 consecutive quiet 32ms frames after observed speech -> early exit
_MIC_FIRST_FRAME_TIMEOUT_SEC = 2.5 # Maximum wait for first PCM callback on cold mic open


@dataclass(frozen=True)
class _RuntimeSnapshot:
    cfg: AppConfig
    provider: Optional[OpenAICompatProvider]


@dataclass
class DictationSession:
    """Strictly isolated state for a single dictation take."""

    take_id: str
    hud_gen: int
    runtime: _RuntimeSnapshot
    target: WindowSnapshot
    asr_context: str
    audio_q: "queue.Queue[Optional[np.ndarray]]"
    polisher: Optional[SessionPolisher]
    eval_allowed: bool
    eval_gen: int
    cancel_event: threading.Event = field(default_factory=threading.Event)
    polish_cancel: threading.Event = field(default_factory=threading.Event)
    started_at: float = field(default_factory=time.perf_counter)
    stopped_at: float = 0.0

    pcm_chunks: List[np.ndarray] = field(default_factory=list)
    ephemeral_terms: List[str] = field(default_factory=list)
    asr_raw: str = ""
    lexicon_text: str = ""
    asr_errors: List[str] = field(default_factory=list)
    total_asr_ms: float = 0.0
    total_audio_sec: float = 0.0
    raw_audio_sec: float = 0.0
    vad_speech_frames: int = 0
    mic_live: bool = True
    unexpected_eof: bool = False
    watchdog_timer: Optional[threading.Timer] = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    finalized: bool = False

    @property
    def cfg(self) -> AppConfig:
        return self.runtime.cfg

    def current_context(self) -> str:
        with self.lock:
            return self.target.format_polish_context()

    def current_ephemeral_terms(self) -> List[str]:
        with self.lock:
            return list(self.ephemeral_terms)

    def current_asr_context(self) -> str:
        with self.lock:
            base = (self.asr_context or "").strip()
            raw = (self.asr_raw or "").strip()
        if not raw:
            return base
        # Preserve technical/English terms recognized earlier in the same take so later VAD segments keep domain context.
        parts: List[str] = [base] if base else []
        seen = {t.lower() for t in _ASR_CTX_TERM_RE.findall(base)}
        prior_terms: List[str] = []
        for tok in _ASR_CTX_TERM_RE.findall(raw):
            low = tok.lower()
            if low not in seen:
                seen.add(low)
                prior_terms.append(tok)
                if len(prior_terms) >= 10:
                    break
        if prior_terms:
            parts.append(" ".join(prior_terms))
        tail = trim_trailing_period(raw[-18:].strip(), single_sentence_only=False).strip()
        if tail:
            parts.append(tail)
        return ", ".join(parts)


class DictationController:
    """Single-process dictation controller with strict session isolation and exact active-engine tracking."""

    def __init__(
        self,
        *,
        cfg: Optional[AppConfig] = None,
        models_dir: Path = MODELS_DIR,
        deliverer: Optional[TextDeliverer] = None,
        on_status: Optional[Callable[[str, str], None]] = None,
        enable_hw_io: bool = True,
        post_release_timeout_sec: float = 35.0,
    ):
        self._config_op_lock = threading.RLock()
        self._rt_lock = threading.Lock()
        initial_cfg = cfg or load_config()
        self._runtime = _RuntimeSnapshot(cfg=initial_cfg, provider=None)
        self._provider_key: Optional[tuple] = None
        self._asr_pending_engine: str = ""

        self._models_dir = models_dir
        self._on_status = on_status
        self._enable_hw_io = enable_hw_io
        self._post_release_timeout = float(post_release_timeout_sec)

        self._polish_exec = ThreadPoolExecutor(max_workers=4, thread_name_prefix="vf-polish")
        self._finalize_exec = ThreadPoolExecutor(max_workers=4, thread_name_prefix="vf-finalize")
        self._deliverer: TextDeliverer = deliverer or ClipboardPasteDeliverer(
            is_recording=lambda: self._recording_session is not None,
        )
        self.history = RecentHistory(max_items=initial_cfg.storage.history_max_items)
        self.eval_ring = EvalRingStore(
            enabled=initial_cfg.storage.eval_ring_enabled,
            max_items=initial_cfg.storage.eval_ring_max_items,
        )
        self.model_manager = ModelManager(
            models_dir=models_dir,
            on_asset_ready=self._on_asset_downloaded,
        )
        self.asr = AsrWorker(models_dir=models_dir, on_status=self._emit_status)
        self.lexicon = LexiconStore(on_hotwords_changed=self._on_hotwords_changed)
        self.hud = StatusHUD(enabled=initial_cfg.ui.hud_enabled and enable_hw_io)

        self._session_lock = threading.Lock()
        self._delivery_cond = threading.Condition(self._session_lock)
        self._recording_session: Optional[DictationSession] = None
        self._starting_session: bool = False
        self._pending_sessions: List[DictationSession] = []
        self._esc_busy = threading.Event()
        self._shutting_down = threading.Event()
        self._deferred_reconcile = False

        self._audio: Optional[AudioCapture] = None
        self._hotkey: Optional[HotkeyManager] = None

    @property
    def config(self) -> AppConfig:
        with self._rt_lock:
            return self._runtime.cfg

    @property
    def active_provider(self) -> Optional[OpenAICompatProvider]:
        with self._rt_lock:
            return self._runtime.provider

    def _emit_status(self, state: str, text: str) -> None:
        if self._on_status:
            try:
                self._on_status(state, text)
            except Exception:
                pass

    def _on_hotwords_changed(self, _words: List[str]) -> None:
        if not hasattr(self, "lexicon"):
            return
        primaries = self.lexicon.list_primary_hotwords(limit=200)
        self.asr.update_hotwords(primaries)
        prov = self.active_provider
        if prov is not None:
            try:
                prov.update_hotwords(self.lexicon.list_polish_hotwords(limit=150))
            except Exception:
                pass

    def _on_asset_downloaded(self, _asset_id: str) -> None:
        if self._shutting_down.is_set():
            return
        self._reconcile_components()

    def _snapshot_runtime(self) -> _RuntimeSnapshot:
        with self._rt_lock:
            return self._runtime

    def _publish_runtime(
        self,
        new_cfg: AppConfig,
        new_provider: Optional[OpenAICompatProvider],
        *,
        keep_provider: bool,
    ) -> None:
        with self._rt_lock:
            next_prov = self._runtime.provider if keep_provider else new_provider
            self._runtime = _RuntimeSnapshot(cfg=new_cfg, provider=next_prov)

    def _has_active_sessions(self) -> bool:
        with self._session_lock:
            return (self._recording_session is not None) or bool(self._pending_sessions)

    def _request_engine_load(
        self,
        engine_name: str,
        use_gpu: bool,
        *,
        idle_min: int = 0,
        persist_on_success: bool = False,
    ) -> None:
        """Load replacement engine and commit persisted config only upon success."""

        def _on_done(ok: bool, _info: str) -> None:
            with self._config_op_lock:
                if self._asr_pending_engine == engine_name:
                    self._asr_pending_engine = ""
                if ok:
                    self.asr.set_idle_unload_minutes(idle_min)
                    if persist_on_success:
                        cur = self.config
                        if (
                            cur.asr.engine != engine_name
                            or cur.asr.use_gpu != use_gpu
                            or cur.asr.idle_unload_minutes != idle_min
                        ):
                            updated = merge_config_patch(
                                cur,
                                {"asr": {"engine": engine_name, "use_gpu": use_gpu, "idle_unload_minutes": idle_min}},
                            )
                            save_config(updated)
                            self._publish_runtime(updated, None, keep_provider=True)

        self.asr.load_engine(
            engine_name,
            use_gpu=use_gpu,
            hotwords=self.lexicon.list_primary_hotwords(limit=200),
            on_done=_on_done,
        )

    def select_or_install_model(self, model_id: str) -> Dict[str, Any]:
        """
        Unified model action:
        - If installed -> load now and commit selection ONLY once loaded (keeps previous engine safe).
        - If missing   -> start missing-dependency download and auto-activate upon completion.
        """
        if model_id not in SUPPORTED_ENGINES:
            raise ValueError(f"Unsupported model: {model_id}")
        with self._config_op_lock:
            self._asr_pending_engine = model_id
            self.asr.clear_failed_engine()
            if self.model_manager.asr_assets_ready(model_id) and not self.model_manager.missing_assets_for_config({"asr": {"engine": model_id}}):
                use_gpu, idle_min = derive_engine_policy(model_id)
                if self._has_active_sessions():
                    self._deferred_reconcile = True
                else:
                    self._request_engine_load(model_id, use_gpu, idle_min=idle_min, persist_on_success=True)
                return {"action": "loading", "started": True}

            started = self.model_manager.install_model(model_id)
            return {"action": "downloading", "started": started}

    def list_model_rows(self) -> List[Dict[str, Any]]:
        """Single controller facade combining ModelManager inventory with AsrWorker live state."""
        hw = detect_hardware()
        return self.model_manager.get_model_rows(
            active_engine=self.asr.current_engine_name,
            loading_engine=self.asr.loading_engine_name,
            failed_engine=self.asr.failed_engine_name,
            recommended_engine=hw["recommended_engine"],
        )

    def delete_inactive_model(self, model_id: str) -> bool:
        if model_id == self.asr.current_engine_name or model_id == self.asr.loading_engine_name:
            return False
        if self._asr_pending_engine == model_id:
            self._asr_pending_engine = ""
        return self.model_manager.delete_model(model_id)

    def _reconcile_components(self, *, force_cfg: Optional[AppConfig] = None) -> None:
        if self._shutting_down.is_set():
            return
        with self._config_op_lock:
            cfg = force_cfg or self.config

            # 1) Polish provider (independent of ASR readiness)
            p = cfg.polish
            want_prov_key: Optional[tuple] = (
                (p.api_url, p.model, p.api_key, p.timeout_sec) if (p.enabled and p.api_url.strip()) else None
            )
            if want_prov_key != self._provider_key:
                new_prov = (
                    OpenAICompatProvider.from_config(p, hotwords=self.lexicon.list_polish_hotwords(limit=150))
                    if want_prov_key is not None else None
                )
                if new_prov is not None:
                    threading.Thread(target=new_prov.warmup, daemon=True, name="vf-prov-warmup").start()
                self._provider_key = want_prov_key
                self._publish_runtime(cfg, new_prov, keep_provider=False)
            elif force_cfg is not None:
                self._publish_runtime(cfg, None, keep_provider=True)

            # 2) ASR engine readiness (respect persisted use_gpu/idle_unload_minutes; derive defaults on engine switch)
            if self._asr_pending_engine:
                target_eng = self._asr_pending_engine
                target_gpu, target_idle = derive_engine_policy(target_eng)
            else:
                target_eng = cfg.asr.engine
                target_gpu, target_idle = cfg.asr.use_gpu, cfg.asr.idle_unload_minutes
            want_asr_key = (target_eng, target_gpu)
            if self.model_manager.asr_assets_ready(target_eng):
                if (want_asr_key != self.asr.active_key or not self.asr.is_ready) and self.asr.loading_engine_name != target_eng:
                    if self._has_active_sessions():
                        self._deferred_reconcile = True
                    else:
                        self._request_engine_load(
                            target_eng,
                            target_gpu,
                            idle_min=target_idle,
                            persist_on_success=bool(self._asr_pending_engine),
                        )
                elif want_asr_key == self.asr.active_key:
                    self.asr.set_idle_unload_minutes(target_idle)

            # 3) Input/hotkey/audio reconfig (deferred while actively recording)
            if self._enable_hw_io and not self._has_active_sessions():
                if self._hotkey is not None:
                    self._hotkey.update_config(cfg.input)
                if self._audio is not None:
                    self._audio.reconfigure(
                        device_name=cfg.input.audio_device,
                        preroll_ms=cfg.input.preroll_ms,
                    )
            elif self._enable_hw_io and self._has_active_sessions():
                self._deferred_reconcile = True

    def start(self) -> List[str]:
        """Zero-blocking cold startup. Returns list of missing asset IDs."""
        cfg = self.config
        missing = self.model_manager.missing_assets_for_config(cfg.to_dict())

        if self._enable_hw_io:
            if cfg.ui.hud_enabled:
                self.hud.start()
            self._audio = AudioCapture(
                device_name=cfg.input.audio_device,
                preroll_ms=cfg.input.preroll_ms,
                idle_release_sec=30.0,
                on_level=self.hud.update_level,
            )
            self._hotkey = HotkeyManager(
                cfg.input,
                on_start=self.start_dictation,
                on_stop=self.stop_dictation,
                on_cancel=self.cancel_dictation,
                on_esc_interrupt=self.interrupt_polish,
                is_busy_for_esc=self._esc_busy.is_set,  # Lock-free! Never blocks Win32 hook!
            )
            self._hotkey.start()
            if cfg.asr.engine != "x_asr" or cfg.polish.context_enabled:
                warm_uia_async()

        self._reconcile_components(force_cfg=cfg)

        if missing:
            logger.info(f"[Controller] Cold start with missing assets: {missing}")
            self._emit_status("setup", "请下载识别模型")

        return missing

    def stop(self) -> None:
        if self._shutting_down.is_set():
            return
        self._shutting_down.set()
        logger.info("[Controller] Shutting down VoiceFlow...")

        if self._hotkey:
            self._hotkey.stop()

        with self._session_lock:
            to_abort: List[DictationSession] = []
            if self._recording_session is not None:
                to_abort.append(self._recording_session)
                self._recording_session = None
            to_abort.extend(self._pending_sessions)
            self._pending_sessions.clear()
            self._esc_busy.clear()
            self._delivery_cond.notify_all()

        for sess in to_abort:
            sess.cancel_event.set()
            sess.polish_cancel.set()
            if sess.polisher is not None:
                sess.polisher.abort()
            if sess.watchdog_timer:
                sess.watchdog_timer.cancel()
            if self._audio:
                self._audio.end_session(sess.audio_q)
            else:
                sess.audio_q.put_nowait(None)

        if self._audio:
            self._audio.stop()
        self.hud.stop()
        self.model_manager.shutdown()

        with self._rt_lock:
            prov = self._runtime.provider
            self._runtime = _RuntimeSnapshot(cfg=self._runtime.cfg, provider=None)
        if prov is not None:
            try:
                prov.close()
            except Exception as e:
                logger.debug(f"[Controller] Provider close error: {e}")

        self.asr.stop()
        self.eval_ring.stop()
        self._finalize_exec.shutdown(wait=False)
        self._polish_exec.shutdown(wait=False)

    def patch_config(self, patch: Dict[str, Any]) -> AppConfig:
        """Atomically merge a field-level patch and apply it under _config_op_lock."""
        with self._config_op_lock:
            new_cfg = merge_config_patch(self.config, patch)
            self.apply_config(new_cfg)
            return new_cfg

    def apply_config(self, new_cfg: AppConfig) -> None:
        """Serialized config update with rollback-safe autostart, explicit persistence, and surgical diffing."""
        with self._config_op_lock:
            old_cfg = self.config
            if new_cfg.ui.autostart != old_cfg.ui.autostart:
                if not set_windows_autostart(new_cfg.ui.autostart):
                    raise RuntimeError("无法写入 Windows 开机启动项")

            save_config(new_cfg)
            self._reconcile_components(force_cfg=new_cfg)

            if self._enable_hw_io and new_cfg.ui.hud_enabled != old_cfg.ui.hud_enabled:
                if new_cfg.ui.hud_enabled:
                    self.hud.start()
                else:
                    self.hud.stop()

            if new_cfg.storage.history_max_items != old_cfg.storage.history_max_items:
                self.history.resize(new_cfg.storage.history_max_items)
            if (
                new_cfg.storage.eval_ring_enabled != old_cfg.storage.eval_ring_enabled
                or new_cfg.storage.eval_ring_max_items != old_cfg.storage.eval_ring_max_items
            ):
                self.eval_ring.configure(
                    enabled=new_cfg.storage.eval_ring_enabled,
                    max_items=new_cfg.storage.eval_ring_max_items,
                )

    # ==================== Dictation Lifecycle ====================

    def _update_esc_flag_locked(self) -> None:
        if self._pending_sessions:
            self._esc_busy.set()
        else:
            self._esc_busy.clear()

    def _finish_session(
        self,
        sess: DictationSession,
        *,
        hud_kind: str = "",
        hud_msg: str = "",
        reset_hotkey: bool = False,
    ) -> bool:
        """
        Single idempotent terminal transition for every session.
        Guarantees cleanup, HUD exit, watchdog cancellation, and runtime refcount release run exactly once.
        """
        with sess.lock:
            if sess.finalized:
                return False
            sess.finalized = True
            wd = sess.watchdog_timer
            sess.watchdog_timer = None

        if wd is not None:
            wd.cancel()

        should_reconcile = False
        with self._session_lock:
            if self._recording_session is sess:
                self._recording_session = None
            if sess in self._pending_sessions:
                self._pending_sessions.remove(sess)
            self._update_esc_flag_locked()
            self._delivery_cond.notify_all()
            if self._deferred_reconcile and self._recording_session is None and not self._pending_sessions:
                self._deferred_reconcile = False
                should_reconcile = True

        if reset_hotkey and self._hotkey:
            self._hotkey.reset_state()

        if hud_kind and not self._shutting_down.is_set():
            if hud_kind == "done":
                self.hud.show_done(hud_msg, gen=sess.hud_gen)
            elif hud_kind == "copied":
                self.hud.show_copied(hud_msg, gen=sess.hud_gen)
            elif hud_kind == "cancelled":
                self.hud.show_cancelled(hud_msg or "已取消", gen=sess.hud_gen)
            elif hud_kind == "error":
                self.hud.show_error(hud_msg or "识别异常", gen=sess.hud_gen)

        if should_reconcile and not self._shutting_down.is_set():
            threading.Thread(target=self._reconcile_components, daemon=True, name="vf-deferred-reconcile").start()

        return True

    def copy_last_dictation(self) -> bool:
        """One-click tray helper to recover the latest dictation text into clipboard."""
        items = self.history.list_items()
        if not items:
            self.hud.show_cancelled("暂无听写记录")
            return False
        text = items[0].get("final_text", "")
        if not text:
            return False
        ok = set_clipboard_text(text)
        if ok:
            self.hud.show_copied("已复制上次听写")
        return ok

    def correct_history_term(self, take_id: str, wrong: str, right: str) -> Dict[str, Any]:
        """Explicit Select-to-Fix: learn `right | wrong` into hotwords.txt (1-shot) and update the history item."""
        clean_wrong = " ".join((wrong or "").replace("\r", " ").replace("\n", " ").split()).strip()
        clean_right = " ".join((right or "").replace("\r", " ").replace("\n", " ").split()).strip()
        if not clean_wrong or not clean_right:
            raise ValueError("请提供原词和正确词")
        if len(clean_wrong) > 40 or len(clean_right) > 40:
            raise ValueError("词条过长，请划选单个词或短语（≤40 字符）")
        if len(clean_right) < 2 or len(clean_wrong) < 2:
            raise ValueError("请划选完整的词（至少 2 个字符），避免单字误替换")
        if clean_wrong == clean_right:
            raise ValueError("正确词与原词相同")

        changed, entry = self.lexicon.upsert_hotword(clean_right, alias=clean_wrong)
        if take_id:
            self.history.replace_text(take_id, clean_wrong, clean_right)
        logger.info(f"[Lexicon] Explicit history correction saved: {entry!r} (changed={changed})")
        return {
            "entry": entry,
            "changed": changed,
            "history": self.history.list_items(),
            "hotword_items": self.list_hotword_items(),
        }

    def list_hotword_items(self) -> List[Dict[str, Any]]:
        return [{"text": w} for w in self.lexicon.list_hotwords()]

    def add_hotword(self, term: str) -> List[Dict[str, Any]]:
        self.lexicon.add_hotword(term)
        return self.list_hotword_items()

    def replace_hotwords(self, lines: List[str]) -> List[Dict[str, Any]]:
        self.lexicon.save_hotwords(lines)
        return self.list_hotword_items()

    def list_history_items(self) -> List[Dict[str, Any]]:
        return self.history.list_items()

    def history_version(self) -> int:
        return self.history.version

    def clear_history(self) -> None:
        self.history.clear()

    def eval_stats(self) -> Dict[str, Any]:
        return self.eval_ring.stats()

    def clear_eval_ring(self) -> Dict[str, Any]:
        self.eval_ring.clear()
        return self.eval_ring.stats()

    def list_audio_devices(self) -> List[Dict[str, Any]]:
        return AudioCapture.list_input_devices()

    def copy_text(self, text: str) -> bool:
        return set_clipboard_text(text)

    def polish_status(self) -> Dict[str, Any]:
        prov = self.active_provider
        return prov.status() if prov is not None else {"degraded": False, "error": ""}

    def can_select_asr_engine(self, engine: str) -> bool:
        req = (engine or "").lower()
        return req == self.config.asr.engine or self.model_manager.asr_assets_ready(req)

    def test_polish_connection(
        self,
        *,
        api_url: str = "",
        model: str = "",
        api_key: str = "",
        timeout_sec: Optional[float] = None,
    ) -> Tuple[bool, str]:
        from urllib.parse import urlparse

        p = self.config.polish
        req_url = (api_url or "").strip()
        url = req_url or p.api_url
        mdl = (model or "").strip() or p.model
        req_key = (api_key or "").strip()
        # Never leak saved API key to a different host when testing an unsaved endpoint
        same_host = (not req_url) or (
            (urlparse(req_url).hostname or "").lower() == (urlparse(p.api_url).hostname or "").lower()
        )
        key = req_key or (p.api_key if same_host else "")
        timeout = float(timeout_sec or p.timeout_sec or 2.5)
        prov = OpenAICompatProvider(model=mdl, api_url=url, api_key=key, timeout_sec=timeout)
        try:
            return prov.test_connection()
        finally:
            prov.close()

    def get_audio_level(self) -> float:
        return self._audio.current_level if self._audio is not None else 0.0

    def is_mic_active(self) -> bool:
        return bool(self._audio is not None and self._audio.is_running)

    def set_hotkey_capture_mode(self, active: bool) -> None:
        """Temporarily suspend global hotkey interception while Settings UI records a new shortcut."""
        if self._hotkey is not None:
            self._hotkey.set_suspended(bool(active))

    def set_mic_test(self, active: bool) -> bool:
        """Open or release the microphone for Settings level testing without disturbing active dictations."""
        if self._audio is None:
            return False
        if active:
            if not self._audio.start():
                raise RuntimeError("无法打开麦克风，请检查设备或权限")
            self._audio.arm_idle_release()
            return True
        if not self._has_active_sessions():
            self._audio.stop()
        return self._audio.is_running

    def start_dictation(self) -> Optional[str]:
        if self._shutting_down.is_set():
            return None

        # Check re-entry BEFORE calling self._audio.begin_session() so a duplicate start never kills an active take
        with self._session_lock:
            if self._recording_session is not None:
                return self._recording_session.take_id
            if self._starting_session or self._shutting_down.is_set():
                return None
            self._starting_session = True

        audio_q: Optional["queue.Queue[Optional[np.ndarray]]"] = None
        session_published = False
        try:
            if not self.asr.is_ready:
                if self.asr.loading_engine_name:
                    self.hud.show_error("正在加载识别模型")
                elif self.asr.failed_engine_name:
                    self.hud.show_error("模型加载失败，请检查设置")
                else:
                    self.hud.show_error("请先在设置中下载识别模型")
                if self._hotkey:
                    self._hotkey.reset_state()
                return None

            self.asr.wake_async()

            rt = self._snapshot_runtime()
            cfg = rt.cfg

            target = capture_window_identity_fast() if self._enable_hw_io else WindowSnapshot()
            # Skip workspace/UIA context extraction when neither active ASR nor external polisher consumes it
            active_eng = self.asr.current_engine_name or cfg.asr.engine
            needs_context = (active_eng != "x_asr") or cfg.polish.context_enabled
            initial_terms = extract_workspace_terms(target, max_terms=16, probe_process=False) if needs_context else []
            asr_ctx = format_asr_context(initial_terms) if initial_terms else ""

            if self._audio is not None:
                audio_q = self._audio.begin_session()
                if audio_q is None:
                    self.hud.show_error("无法使用麦克风，请检查设置")
                    if self._hotkey:
                        self._hotkey.reset_state()
                    return None
                mic_live = bool(getattr(self._audio, "has_live_frames", True))
            else:
                audio_q = queue.Queue()
                mic_live = True

            with self._session_lock:
                if self._recording_session is not None or self._shutting_down.is_set():
                    existing = self._recording_session.take_id if self._recording_session else None
                    if self._audio is not None and audio_q is not None:
                        self._audio.end_session(audio_q)
                    return existing

                hud_gen = self.hud.begin_generation()
                polish_cancel = threading.Event()
                sess = DictationSession(
                    take_id=uuid.uuid4().hex[:12],
                    hud_gen=hud_gen,
                    runtime=rt,
                    target=target,
                    asr_context=asr_ctx,
                    audio_q=audio_q,
                    polisher=None,
                    eval_allowed=cfg.storage.eval_ring_enabled,
                    eval_gen=self.eval_ring.current_generation(),
                    polish_cancel=polish_cancel,
                    ephemeral_terms=list(initial_terms),
                    mic_live=mic_live,
                )
                # Construct SessionPolisher only when a polish provider is genuinely active
                if rt.provider is not None:
                    sess.polisher = SessionPolisher(
                        rt.provider,
                        cfg.polish,
                        executor=self._polish_exec,
                        context_getter=sess.current_context,
                        cancel_event=polish_cancel,
                        on_polished_update=lambda txt, g=hud_gen: self.hud.update_partial_text(txt, gen=g),
                        extra_candidates_getter=sess.current_ephemeral_terms,
                    )
                self._recording_session = sess
                session_published = True
        finally:
            with self._session_lock:
                self._starting_session = False

        if not session_published:
            return None

        if mic_live:
            self.hud.show_recording(gen=sess.hud_gen)
        else:
            self.hud.show_connecting_mic(gen=sess.hud_gen)

        if self._enable_hw_io and needs_context and not target.is_elevated:
            def _enrich_context(s: DictationSession = sess) -> None:
                try:
                    enriched = enrich_snapshot_with_uia(s.target, timeout=0.16)
                    terms = extract_workspace_terms(enriched, max_terms=16, probe_process=True)
                    ctx_str = format_asr_context(terms)
                    with s.lock:
                        s.target = enriched
                        s.ephemeral_terms = terms
                        if ctx_str:
                            s.asr_context = ctx_str
                except Exception:
                    pass

            threading.Thread(target=_enrich_context, daemon=True, name=f"vf-ctx-{sess.take_id[:6]}").start()

        threading.Thread(
            target=self._pump_session_audio,
            args=(sess,),
            daemon=True,
            name=f"vf-pump-{sess.take_id[:6]}",
        ).start()
        logger.info(f"[Dictation] Started take={sess.take_id} app='{sess.target.app_name}'")
        return sess.take_id

    def stop_dictation(self) -> None:
        with self._session_lock:
            sess = self._recording_session
            self._recording_session = None
            if sess is not None:
                sess.stopped_at = time.perf_counter()
                self._pending_sessions.append(sess)
                self._update_esc_flag_locked()

        if sess is None:
            return

        with sess.lock:
            cur_preview = sess.lexicon_text
        if not self.asr.is_loaded_in_memory:
            self.hud.show_waking_model(gen=sess.hud_gen)
        else:
            self.hud.show_transcribing(cur_preview, gen=sess.hud_gen)

        def _on_timeout(s: DictationSession = sess) -> None:
            if s.finalized:
                return
            logger.error(f"[Dictation] Watchdog timeout ({self._post_release_timeout}s) on take={s.take_id}")
            s.cancel_event.set()
            s.polish_cancel.set()
            if s.polisher is not None:
                s.polisher.abort()
            self._finish_session(s, hud_kind="error", hud_msg="听写失败，请重试")

        wd = threading.Timer(self._post_release_timeout, _on_timeout)
        wd.daemon = True
        with sess.lock:
            if not sess.finalized:
                sess.watchdog_timer = wd
                wd.start()

        if self._audio:
            # Wake pump immediately: already-silent releases close with 0ms wait; mid-word releases drain <=250ms
            sess.audio_q.put_nowait(_STOP_SENTINEL)
        else:
            sess.audio_q.put_nowait(None)

    def cancel_dictation(self) -> None:
        with self._session_lock:
            sess = self._recording_session
            self._recording_session = None
        if sess is None:
            return
        sess.cancel_event.set()
        sess.polish_cancel.set()
        if sess.polisher is not None:
            sess.polisher.abort()
        if self._audio:
            self._audio.end_session(sess.audio_q)
        else:
            sess.audio_q.put_nowait(None)
        self._finish_session(sess, hud_kind="cancelled", hud_msg="已取消")
        logger.info(f"[Dictation] Cancelled take={sess.take_id}")

    def interrupt_polish(self) -> None:
        with self._session_lock:
            targets = list(self._pending_sessions)
        for sess in targets:
            sess.polish_cancel.set()
            logger.info(f"[Dictation] Esc interrupted polish -> fast fallback on take={sess.take_id}")

    def _pump_session_audio(self, sess: DictationSession) -> None:
        try:
            a = sess.cfg.asr
            chunker = VadSegmenter(
                vad=create_vad(self._models_dir / "silero_vad.onnx"),
                min_seg_sec=a.vad_min_seg_sec,
                max_seg_sec=a.vad_max_seg_sec,
                silence_ms=a.vad_silence_ms,
                threshold=a.vad_threshold,
                hard_overlap=a.vad_hard_overlap,
                trailing_min_seg_sec=a.vad_trailing_min_seg_sec,
                trailing_silence_ms=a.vad_trailing_silence_ms,
            )

            drain_deadline: Optional[float] = None
            ended_audio = False
            got_stop_sentinel = False
            mic_unresponsive = False
            try:
                while not sess.cancel_event.is_set() and not self._shutting_down.is_set():
                    if drain_deadline is None:
                        if sess.mic_live:
                            chunk = sess.audio_q.get()
                        else:
                            try:
                                chunk = sess.audio_q.get(timeout=_MIC_FIRST_FRAME_TIMEOUT_SEC)
                            except queue.Empty:
                                mic_unresponsive = True
                                break
                    else:
                        remaining = drain_deadline - time.monotonic()
                        if remaining <= 0.0:
                            break
                        try:
                            chunk = sess.audio_q.get(timeout=remaining)
                        except queue.Empty:
                            break

                    if chunk is None:
                        ended_audio = True
                        if not got_stop_sentinel and self._audio is not None:
                            with self._session_lock:
                                if self._recording_session is sess:
                                    self._recording_session = None
                                    self._pending_sessions.append(sess)
                                    self._update_esc_flag_locked()
                                    sess.unexpected_eof = True
                        break
                    if chunk is _STOP_SENTINEL:
                        got_stop_sentinel = True
                        # Only exit at 0ms when speech was actually received and has already gone quiet;
                        # otherwise drain in-flight audio (and grant extra grace if stream is still handshaking).
                        if chunker.has_seen_speech and chunker.trailing_silence_ms >= _TAIL_ALREADY_SILENT_MS:
                            break
                        if drain_deadline is None:
                            slow_dev = bool(self._audio is not None and getattr(self._audio, "is_slow_open_device", False))
                            cap_sec = _TAIL_DRAIN_SLOW_SEC if slow_dev else _TAIL_DRAIN_FAST_SEC
                            if not sess.mic_live:
                                cap_sec = max(cap_sec, _TAIL_DRAIN_COLD_SEC)
                            drain_deadline = time.monotonic() + cap_sec
                        continue

                    if not sess.mic_live:
                        sess.mic_live = True
                        if drain_deadline is None:
                            self.hud.show_recording(gen=sess.hud_gen)

                    sess.raw_audio_sec += float(len(chunk)) / 16000.0
                    if sess.eval_allowed:
                        sess.pcm_chunks.append(chunk)
                    for seg in chunker.push(chunk):
                        if sess.cancel_event.is_set() or self._shutting_down.is_set():
                            return
                        self.asr.submit(
                            session_id=sess.take_id,
                            samples=seg.samples,
                            overlap=seg.overlap_sec,
                            is_final=False,
                            context=sess.current_asr_context,
                            language=a.language,
                            cancel_event=sess.cancel_event,
                            on_result=lambda r, s=sess: self._on_asr_chunk(s, r),
                        )
                    if (
                        drain_deadline is not None
                        and chunker.has_seen_speech
                        and chunker.trailing_silence_ms >= _TAIL_DECAY_SILENT_MS
                    ):
                        break
            finally:
                if self._audio and not ended_audio:
                    try:
                        if mic_unresponsive:
                            self._audio.stop()
                        else:
                            self._audio.end_session(sess.audio_q)
                    except Exception:
                        pass

            if sess.cancel_event.is_set() or self._shutting_down.is_set():
                return

            if mic_unresponsive:
                logger.warning(
                    f"[Dictation] Microphone delivered 0 frames within {_MIC_FIRST_FRAME_TIMEOUT_SEC:.1f}s "
                    f"on take={sess.take_id}; resetting stream"
                )
                sess.cancel_event.set()
                sess.polish_cancel.set()
                if sess.polisher is not None:
                    sess.polisher.abort()
                self._finish_session(sess, hud_kind="error", hud_msg="麦克风无响应，请重试", reset_hotkey=True)
                return

            sess.vad_speech_frames = chunker.total_speech_frames
            tail = chunker.flush()
            if tail.has_speech and sess.vad_speech_frames == 0:
                sess.vad_speech_frames = 1
            self.asr.submit(
                session_id=sess.take_id,
                samples=tail.samples,
                overlap=tail.overlap_sec,
                is_final=True,
                context=sess.current_asr_context,
                language=a.language,
                cancel_event=sess.cancel_event,
                on_result=lambda r, s=sess: self._on_asr_chunk(s, r),
            )
        except Exception as e:
            logger.error(f"[Dictation] Audio pump fatal error on take={sess.take_id}: {e}", exc_info=True)
            sess.cancel_event.set()
            sess.polish_cancel.set()
            if sess.polisher is not None:
                sess.polisher.abort()
            if self._audio:
                try:
                    self._audio.end_session(sess.audio_q)
                except Exception:
                    pass
            self._finish_session(sess, hud_kind="error", hud_msg="听写失败，请重试", reset_hotkey=True)

    def _on_asr_chunk(self, sess: DictationSession, res: AsrChunkResult) -> None:
        if sess.cancel_event.is_set() or self._shutting_down.is_set():
            return
        try:
            clean_seg = sanitize_asr_text(res.raw_segment)
            with sess.lock:
                sess.total_asr_ms += res.asr_ms
                sess.total_audio_sec += res.duration_sec
                if res.error:
                    sess.asr_errors.append(res.error)
                sess.asr_raw, raw_delta = merge_transcript_segment(sess.asr_raw, clean_seg, res.overlap)

            lex_delta, cands = self.lexicon.apply(raw_delta) if raw_delta else ("", [])
            with sess.lock:
                if lex_delta:
                    sess.lexicon_text, lex_delta = merge_transcript_segment(sess.lexicon_text, lex_delta, res.overlap)
                preview = sess.lexicon_text

            if not res.is_final:
                if preview:
                    self.hud.update_partial_text(preview, gen=sess.hud_gen)
                if lex_delta and sess.polisher is not None and not sess.polish_cancel.is_set():
                    sess.polisher.submit_segment(lex_delta, cands)
                return

            self._finalize_exec.submit(self._finalize_session, sess, lex_delta, cands)
        except Exception as e:
            logger.error(f"[Dictation] ASR callback error on take={sess.take_id}: {e}", exc_info=True)
            sess.cancel_event.set()
            self._finish_session(sess, hud_kind="error", hud_msg="听写失败，请重试")

    def _wait_for_delivery_turn(self, sess: DictationSession) -> bool:
        """Preserve strict start-order delivery within the same target window without blocking different windows."""
        deadline = time.monotonic() + self._post_release_timeout + 5.0
        sess_hwnd = sess.target.hwnd
        with self._delivery_cond:
            while not self._shutting_down.is_set() and not sess.cancel_event.is_set() and not sess.finalized:
                blocked = False
                for prev in self._pending_sessions:
                    if prev is sess:
                        break
                    if not sess_hwnd or not prev.target.hwnd or prev.target.hwnd == sess_hwnd:
                        blocked = True
                        break
                if not blocked:
                    return True
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self._delivery_cond.wait(timeout=min(0.1, rem))
        return False

    def _record_history(
        self,
        sess: DictationSession,
        final_text: str,
        *,
        pasted: bool,
        note: str = "",
        total_ms: Optional[float] = None,
    ) -> None:
        if total_ms is None:
            total_ms = round((time.perf_counter() - (sess.stopped_at or sess.started_at)) * 1000.0, 1)
        self.history.add(HistoryItem(
            take_id=sess.take_id,
            timestamp=time.time(),
            raw_text=sess.asr_raw,
            final_text=final_text,
            app_name=sess.target.app_name,
            duration_sec=round(sess.total_audio_sec, 2),
            total_ms=total_ms,
            pasted=pasted,
            note=note,
        ))

    def _resolve_polish(
        self,
        sess: DictationSession,
        full_lex: str,
        tail_lex: str,
        tail_cands: List[str],
    ) -> Tuple[str, float, bool, bool, str]:
        """Resolve final polished text (or clean fallback) and telemetry tuple."""
        if sess.polisher is None:
            return clean_disfluencies(full_lex), 0.0, False, False, "off"
        if sess.polish_cancel.is_set():
            sess.polisher.abort()
            return clean_disfluencies(full_lex), 0.0, False, True, "esc_bypass"
        self.hud.show_polishing(full_lex, gen=sess.hud_gen)
        outcome = sess.polisher.finalize(tail_segment=tail_lex, tail_candidates=tail_cands)
        if sess.polish_cancel.is_set() or outcome.aborted:
            return clean_disfluencies(full_lex), outcome.wait_ms, outcome.hit_speculative, True, outcome.guardrail_reason
        text = outcome.final_text or clean_disfluencies(full_lex)
        return text, outcome.wait_ms, outcome.hit_speculative, False, outcome.guardrail_reason

    def _finalize_session(
        self,
        sess: DictationSession,
        tail_lex: str,
        tail_cands: List[str],
    ) -> None:
        hud_kind = ""
        hud_msg = ""
        try:
            if sess.cancel_event.is_set() or self._shutting_down.is_set():
                return

            with sess.lock:
                full_lex = sess.lexicon_text
                asr_errors = list(sess.asr_errors)

            if asr_errors:
                logger.warning(f"[Dictation] Take {sess.take_id} had ASR chunk error(s): {asr_errors}")
                if full_lex:
                    self._record_history(sess, clean_disfluencies(full_lex), pasted=False, note="incomplete")
                    hud_kind, hud_msg = "error", "已保存部分听写内容"
                else:
                    hud_kind, hud_msg = "error", "听写失败，请重试"
                return

            if not full_lex and not tail_lex:
                logger.info(
                    f"[Dictation] Empty take={sess.take_id} audio_in={sess.raw_audio_sec:.2f}s "
                    f"vad_speech={sess.vad_speech_frames} mic_live={sess.mic_live}"
                )
                if sess.raw_audio_sec <= 0.0 and self._audio is not None:
                    # Only tear down genuinely unhealthy streams; keep a healthy handshaking stream alive for next take
                    is_healthy_fn = getattr(self._audio, "is_healthy", None)
                    if callable(is_healthy_fn) and not is_healthy_fn():
                        try:
                            self._audio.stop()
                        except Exception:
                            pass
                    hud_kind, hud_msg = "error", "未收到麦克风音频"
                else:
                    hud_kind, hud_msg = "cancelled", "未检测到语音"
                return

            final_text, outcome_wait, hit_spec, aborted, guardrail_reason = self._resolve_polish(
                sess, full_lex, tail_lex, tail_cands
            )
            final_text = trim_trailing_period(final_text)
            if not final_text:
                hud_kind, hud_msg = "cancelled", "未检测到语音"
                return

            release_base = sess.stopped_at or sess.started_at
            total_ms = round((time.perf_counter() - release_base) * 1000.0, 1)

            if not self._wait_for_delivery_turn(sess):
                if not self._shutting_down.is_set() and not sess.cancel_event.is_set():
                    self._record_history(sess, final_text, pasted=False, note="delivery_failed", total_ms=total_ms)
                return

            if self._shutting_down.is_set() or sess.cancel_event.is_set() or sess.finalized:
                return

            delivery = self._deliverer.deliver(final_text, sess.target)
            total_ms = round((time.perf_counter() - release_base) * 1000.0, 1)
            delivered_text = delivery.delivered_text or final_text

            if delivery.pasted:
                hud_kind, hud_msg, hist_note = "done", "", ""
            elif delivery.kept_in_clipboard:
                if delivery.reason == "uipi_elevated":
                    hud_kind, hud_msg, hist_note = "copied", "管理员窗口限制，已复制，请 Ctrl+V", "uipi_elevated"
                elif delivery.reason == "window_switched":
                    hud_kind, hud_msg, hist_note = "copied", "窗口已切换，内容已复制", "copied"
                else:
                    hud_kind, hud_msg, hist_note = "copied", "已复制，按 Ctrl+V 粘贴", "copied"
            else:
                hud_kind, hud_msg, hist_note = "error", "未能粘贴，请从最近听写复制", "delivery_failed"

            self._record_history(sess, delivered_text, pasted=delivery.pasted, note=hist_note, total_ms=total_ms)

            if sess.eval_allowed and sess.pcm_chunks and not self._shutting_down.is_set():
                full_pcm = np.concatenate(sess.pcm_chunks)
                self.eval_ring.record_async(
                    full_pcm,
                    EvalSampleMeta(
                        take_id=sess.take_id,
                        timestamp=time.time(),
                        wav_file=f"{sess.take_id}.wav",
                        duration_sec=round(float(len(full_pcm)) / 16000.0, 2),
                        engine=sess.cfg.asr.engine,
                        provider=sess.cfg.polish.model if sess.polisher is not None else "off",
                        app_name=sess.target.app_name,
                        context=sess.asr_context,
                        asr_raw=sess.asr_raw,
                        lexicon_text=full_lex,
                        final_text=delivered_text,
                        asr_ms=round(sess.total_asr_ms, 1),
                        polish_ms=outcome_wait,
                        total_ms=total_ms,
                        hit_speculative=hit_spec,
                        aborted=aborted,
                        guardrail_reason=guardrail_reason,
                    ),
                    captured_gen=sess.eval_gen,
                )

            logger.info(
                f"[Dictation] Done take={sess.take_id} audio={sess.total_audio_sec:.1f}s "
                f"release_wait={total_ms:.0f}ms polish_wait={outcome_wait:.0f}ms "
                f"spec_hit={hit_spec} pasted={delivery.pasted}"
            )
        except Exception as e:
            logger.error(f"[Dictation] Finalize error on take={sess.take_id}: {e}", exc_info=True)
            hud_kind, hud_msg = "error", "听写失败，请重试"
        finally:
            self._finish_session(sess, hud_kind=hud_kind, hud_msg=hud_msg, reset_hotkey=sess.unexpected_eof)

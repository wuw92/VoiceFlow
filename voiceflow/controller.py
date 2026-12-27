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
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import uuid

import numpy as np

from voiceflow import MODELS_DIR
from voiceflow.asr.engine import AsrChunkResult, AsrWorker, merge_transcript_segment
from voiceflow.audio.capture import AudioCapture
from voiceflow.audio.vad import VadSegmenter, create_vad
from voiceflow.config import AppConfig, derive_engine_policy, load_config, merge_config_patch, save_config
from voiceflow.input.hotkey import HotkeyManager
from voiceflow.lexicon.learner import PassiveCorrectionLearner
from voiceflow.lexicon.store import LexiconStore, parse_hotword_primary
from voiceflow.logging_setup import logger
from voiceflow.models_manager import ModelManager
from voiceflow.platform.win32 import (
    ClipboardPasteDeliverer,
    TextDeliverer,
    WindowSnapshot,
    capture_window_identity_fast,
    enrich_snapshot_with_uia,
    get_foreground_window_info,
    read_caret_window_text,
    set_clipboard_text,
    set_windows_autostart,
)
from voiceflow.platform.workspace_context import extract_workspace_terms, format_asr_context
from voiceflow.polish.polisher import SessionPolisher
from voiceflow.polish.providers import PolishProvider, create_polish_provider
from voiceflow.polish.sanitizer import clean_disfluencies, sanitize_asr_text
from voiceflow.storage.eval_ring import EvalRingStore, EvalSampleMeta
from voiceflow.storage.history import HistoryItem, RecentHistory
from voiceflow.ui.hud import StatusHUD


@dataclass
class _ProviderRef:
    """Refcounted provider wrapper preventing premature close across overlapping config snapshots (B1-3)."""

    provider: PolishProvider
    refcount: int = 0
    retired: bool = False


@dataclass(frozen=True)
class _RuntimeSnapshot:
    cfg: AppConfig
    provider_ref: Optional[_ProviderRef]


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
    watchdog_timer: Optional[threading.Timer] = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    finalized: bool = False

    @property
    def cfg(self) -> AppConfig:
        return self.runtime.cfg

    def current_context(self) -> str:
        with self.lock:
            return self.target.cursor_context

    def current_ephemeral_terms(self) -> List[str]:
        with self.lock:
            return list(self.ephemeral_terms)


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
        self._runtime = _RuntimeSnapshot(cfg=initial_cfg, provider_ref=None)
        self._provider_key: Optional[tuple] = None
        # B1-1: Track actually loaded engine separately from requested/pending/failed engine
        self._asr_active_key: Optional[tuple] = None
        self._asr_pending_engine: str = ""
        self._asr_failed_engine: str = ""

        self._models_dir = models_dir
        self._on_status = on_status
        self._enable_hw_io = enable_hw_io
        self._post_release_timeout = float(post_release_timeout_sec)

        self._polish_exec = ThreadPoolExecutor(max_workers=4, thread_name_prefix="vf-polish")
        self._finalize_exec = ThreadPoolExecutor(max_workers=4, thread_name_prefix="vf-finalize")
        self._deliverer: TextDeliverer = deliverer or ClipboardPasteDeliverer()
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
        self.learner = PassiveCorrectionLearner(self.lexicon)
        self.hud = StatusHUD(enabled=initial_cfg.ui.hud_enabled and enable_hw_io)

        self._learn_lock = threading.Lock()
        self._learn_timer: Optional[threading.Timer] = None
        self._learn_pending: Optional[Dict[str, Any]] = None

        self._session_lock = threading.Lock()
        self._delivery_cond = threading.Condition(self._session_lock)
        self._recording_session: Optional[DictationSession] = None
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
    def active_provider(self) -> Optional[PolishProvider]:
        with self._rt_lock:
            pref = self._runtime.provider_ref
            return pref.provider if pref is not None else None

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
                prov.update_hotwords(primaries[:150])
            except Exception:
                pass

    def _on_asset_downloaded(self, _asset_id: str) -> None:
        if self._shutting_down.is_set():
            return
        self._reconcile_components()

    def _acquire_runtime(self) -> _RuntimeSnapshot:
        with self._rt_lock:
            rt = self._runtime
            if rt.provider_ref is not None:
                rt.provider_ref.refcount += 1
            return rt

    def _release_runtime(self, rt: _RuntimeSnapshot) -> None:
        to_close: Optional[PolishProvider] = None
        if rt.provider_ref is not None:
            with self._rt_lock:
                rt.provider_ref.refcount = max(0, rt.provider_ref.refcount - 1)
                if rt.provider_ref.retired and rt.provider_ref.refcount == 0:
                    to_close = rt.provider_ref.provider
        if to_close is not None:
            self._safe_close_provider(to_close)

    def _publish_runtime(self, new_cfg: AppConfig, new_provider: Optional[PolishProvider], *, keep_provider: bool) -> None:
        to_close: Optional[PolishProvider] = None
        with self._rt_lock:
            old_pref = self._runtime.provider_ref
            if keep_provider:
                next_pref = old_pref
            else:
                if old_pref is not None:
                    old_pref.retired = True
                    if old_pref.refcount == 0:
                        to_close = old_pref.provider
                next_pref = _ProviderRef(provider=new_provider) if new_provider is not None else None
            self._runtime = _RuntimeSnapshot(cfg=new_cfg, provider_ref=next_pref)
        if to_close is not None:
            threading.Thread(target=self._safe_close_provider, args=(to_close,), daemon=True, name="vf-prov-close").start()

    @staticmethod
    def _safe_close_provider(prov: PolishProvider) -> None:
        try:
            prov.close()
        except Exception as e:
            logger.debug(f"[Controller] Provider close error: {e}")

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
        """Load replacement engine and update active state / persisted config ONLY upon success (B1-1)."""
        want_key = (engine_name, use_gpu)

        def _on_done(ok: bool, info: str) -> None:
            with self._config_op_lock:
                if ok:
                    self._asr_active_key = want_key
                    self._asr_failed_engine = ""
                    self.asr.set_idle_unload_minutes(idle_min)
                    if self._asr_pending_engine == engine_name:
                        self._asr_pending_engine = ""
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
                else:
                    self._asr_failed_engine = engine_name
                    if self._asr_pending_engine == engine_name:
                        self._asr_pending_engine = ""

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
        if model_id not in ("fun_asr_nano", "qwen3_asr", "sensevoice"):
            raise ValueError(f"Unsupported model: {model_id}")
        with self._config_op_lock:
            self._asr_pending_engine = model_id
            self._asr_failed_engine = ""
            if self.model_manager.asr_assets_ready(model_id) and not self.model_manager.missing_assets_for_config({"asr": {"engine": model_id}}):
                use_gpu, idle_min = derive_engine_policy(model_id)
                if self._has_active_sessions():
                    self._deferred_reconcile = True
                else:
                    self._request_engine_load(model_id, use_gpu, idle_min=idle_min, persist_on_success=True)
                return {"action": "loading", "started": True}

            started = self.model_manager.install_model(model_id)
            return {"action": "downloading", "started": started}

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
                    create_polish_provider(p, hotwords=self.lexicon.list_primary_hotwords(limit=150))
                    if want_prov_key is not None else None
                )
                if new_prov is not None:
                    new_prov.warmup()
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
                if (want_asr_key != self._asr_active_key or not self.asr.is_ready) and self.asr.loading_engine_name != target_eng:
                    if self._has_active_sessions():
                        self._deferred_reconcile = True
                    else:
                        self._request_engine_load(
                            target_eng,
                            target_gpu,
                            idle_min=target_idle,
                            persist_on_success=bool(self._asr_pending_engine),
                        )
                elif want_asr_key == self._asr_active_key:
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
            # Warm WASAPI graph once in background then immediately release mic (on-demand + 30s warm-hold)
            threading.Thread(target=self._audio.warmup, daemon=True, name="vf-audio-warmup").start()
            self._hotkey = HotkeyManager(
                cfg.input,
                on_start=self.start_dictation,
                on_stop=self.stop_dictation,
                on_cancel=self.cancel_dictation,
                on_esc_interrupt=self.interrupt_polish,
                is_busy_for_esc=self._esc_busy.is_set,  # Lock-free! Never blocks Win32 hook!
            )
            self._hotkey.start()

        self.lexicon.start_watching()
        self._reconcile_components(force_cfg=cfg)

        if missing:
            logger.info(f"[Controller] Cold start with missing assets: {missing}")
            self._emit_status("setup", "请下载识别模型")

        return missing

    def _cancel_learn_timer(self, *, flush_for_target: Optional[WindowSnapshot] = None) -> None:
        """
        Cancel any pending timer. If flush_for_target matches the same window within 60s,
        run one final non-blocking observation before starting the next dictation.
        """
        to_flush: Optional[Dict[str, Any]] = None
        with self._learn_lock:
            if self._learn_timer is not None:
                self._learn_timer.cancel()
                self._learn_timer = None
            pending = self._learn_pending
            self._learn_pending = None
            if (
                flush_for_target is not None
                and pending is not None
                and not self._shutting_down.is_set()
                and (time.monotonic() - float(pending["created_at"])) <= 60.0
                and flush_for_target.hwnd == pending["target"].hwnd
                and flush_for_target.pid == pending["target"].pid
            ):
                to_flush = pending

        if to_flush is not None:
            def _flush_once(p: Dict[str, Any] = to_flush) -> None:
                try:
                    t: WindowSnapshot = p["target"]
                    after_text = read_caret_window_text(t.hwnd, t.pid, timeout=0.14)
                    if after_text:
                        self.learner.observe_edit(p["take_id"], p["delivered"], after_text)
                except Exception as e:
                    logger.debug(f"[Learner] Pre-next-take flush skipped: {e}")

            threading.Thread(target=_flush_once, daemon=True, name="vf-learn-flush").start()

    def _schedule_correction_check(self, take_id: str, target: WindowSnapshot, delivered_text: str) -> None:
        """
        Passive settled-edit observer (zero keylogging):
        - Samples caret text at 5s and 12s after paste.
        - When an edit is detected, waits 2s for text stability (two identical consecutive reads)
          so half-typed words are never captured.
        - Also performs a final check if the next dictation starts in the same window within 60s.
        """
        if not self._enable_hw_io or target.is_elevated or not target.hwnd or not target.pid:
            return
        clean = (delivered_text or "").strip()
        if not (4 <= len(clean) <= 220):
            return

        state: Dict[str, Any] = {
            "take_id": take_id,
            "target": target,
            "delivered": clean,
            "created_at": time.monotonic(),
            "phase": "first",      # "first" (5s) -> "second" (12s) -> "settle" (2s debounce)
            "prev_text": "",
            "settle_tries": 0,
        }

        def _arm_locked(delay_sec: float) -> None:
            if self._learn_timer is not None:
                self._learn_timer.cancel()
            t = threading.Timer(delay_sec, _probe, args=(state,))
            t.daemon = True
            self._learn_timer = t
            t.start()

        def _probe(st: Dict[str, Any]) -> None:
            if self._shutting_down.is_set() or self._recording_session is not None:
                return
            with self._learn_lock:
                if self._learn_pending is not st:
                    return
            try:
                tgt: WindowSnapshot = st["target"]
                cur_hwnd, cur_pid, _, _ = get_foreground_window_info()
                if cur_hwnd != tgt.hwnd or cur_pid != tgt.pid:
                    with self._learn_lock:
                        if self._learn_pending is st:
                            self._learn_pending = None
                    return

                after_text = read_caret_window_text(tgt.hwnd, tgt.pid, timeout=0.14)
                if not after_text:
                    with self._learn_lock:
                        if self._learn_pending is st:
                            self._learn_pending = None
                    return

                if st["delivered"] in after_text:
                    # Not edited yet: if this was the 5s check, try once more at ~12s
                    with self._learn_lock:
                        if self._learn_pending is st:
                            if st["phase"] == "first":
                                st["phase"] = "second"
                                _arm_locked(7.0)
                            else:
                                self._learn_pending = None
                    return

                # Text changed vs delivered: require 2s stability before extracting terms
                if st["phase"] == "settle" and after_text == st["prev_text"]:
                    with self._learn_lock:
                        if self._learn_pending is st:
                            self._learn_pending = None
                    self.learner.observe_edit(st["take_id"], st["delivered"], after_text)
                    return

                with self._learn_lock:
                    if self._learn_pending is st:
                        if int(st["settle_tries"]) < 3:
                            st["phase"] = "settle"
                            st["prev_text"] = after_text
                            st["settle_tries"] = int(st["settle_tries"]) + 1
                            _arm_locked(2.0)
                        else:
                            self._learn_pending = None
            except Exception as e:
                logger.debug(f"[Learner] Post-paste probe skipped: {e}")

        with self._learn_lock:
            self._learn_pending = state
            _arm_locked(5.0)

    def list_hotword_items(self) -> List[Dict[str, Any]]:
        """Return hotword list annotated with whether each entry was auto-learned from user edits."""
        auto_keys = self.learner.auto_learned_keys()
        out: List[Dict[str, Any]] = []
        for line in self.lexicon.list_hotwords():
            primary = parse_hotword_primary(line).lower()
            out.append({"text": line, "auto": bool(primary and primary in auto_keys)})
        return out

    def add_hotword_manual(self, term: str) -> List[Dict[str, Any]]:
        self.learner.mark_manual(term)
        self.lexicon.add_hotword(term)
        return self.list_hotword_items()

    def save_hotwords_from_ui(self, lines: List[str]) -> List[Dict[str, Any]]:
        before = {
            parse_hotword_primary(w).lower()
            for w in self.lexicon.list_hotwords()
            if parse_hotword_primary(w)
        }
        saved = self.lexicon.save_hotwords(lines)
        after = {parse_hotword_primary(w).lower() for w in saved if parse_hotword_primary(w)}
        removed = before - after
        if removed:
            self.learner.mark_rejected(removed)
        return self.list_hotword_items()

    def stop(self) -> None:
        if self._shutting_down.is_set():
            return
        self._shutting_down.set()
        self._cancel_learn_timer()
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
        self.lexicon.stop_watching()
        self.hud.stop()
        self.model_manager.shutdown()

        with self._rt_lock:
            pref = self._runtime.provider_ref
            self._runtime = _RuntimeSnapshot(cfg=self._runtime.cfg, provider_ref=None)
        if pref is not None:
            pref.retired = True
            self._safe_close_provider(pref.provider)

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
        Single idempotent terminal transition for every session (P0-02).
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

        self._release_runtime(sess.runtime)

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

    def get_audio_level(self) -> float:
        return self._audio.current_level if self._audio is not None else 0.0

    def is_mic_active(self) -> bool:
        return bool(self._audio is not None and self._audio.is_running)

    def set_mic_test(self, active: bool) -> bool:
        """Open or release the microphone for Settings level testing without disturbing active dictations."""
        if self._audio is None:
            return False
        if active:
            if not self._audio.start():
                raise RuntimeError("无法打开麦克风，请检查设备或权限")
            with self._audio._lock:
                self._audio._schedule_idle_release_locked()
            return True
        if not self._has_active_sessions():
            self._audio.stop()
        return self._audio.is_running

    def start_dictation(self) -> Optional[str]:
        if self._shutting_down.is_set():
            return None

        if not self.asr.is_ready:
            if self.asr.loading_engine_name:
                self.hud.show_error("正在加载识别模型")
            elif self._asr_failed_engine:
                self.hud.show_error("模型加载失败，请检查设置")
            else:
                self.hud.show_error("请先在设置中下载识别模型")
            if self._hotkey:
                self._hotkey.reset_state()
            return None

        self.asr.wake_async()

        rt = self._acquire_runtime()
        cfg = rt.cfg

        target = capture_window_identity_fast() if self._enable_hw_io else WindowSnapshot()
        self._cancel_learn_timer(flush_for_target=target if self._enable_hw_io else None)
        # Local ASR always benefits from ephemeral foreground title/workspace terms (100% offline, never uploaded).
        # Sending context externally to an LLM polish API remains strictly gated by cfg.polish.context_enabled.
        initial_terms = extract_workspace_terms(target, max_terms=16, probe_process=False)
        asr_ctx = format_asr_context(initial_terms)

        if self._audio is not None:
            audio_q = self._audio.begin_session()
            if audio_q is None:
                self._release_runtime(rt)
                self.hud.show_error("无法使用麦克风，请检查设置")
                if self._hotkey:
                    self._hotkey.reset_state()
                return None
        else:
            audio_q = queue.Queue()

        with self._session_lock:
            if self._recording_session is not None or self._shutting_down.is_set():
                existing = self._recording_session.take_id if self._recording_session else None
                if self._audio is not None:
                    self._audio.end_session(audio_q)
                self._release_runtime(rt)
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
            )
            # B1-2: Construct SessionPolisher ONLY when a PolishProvider is genuinely active!
            if rt.provider_ref is not None:
                sess.polisher = SessionPolisher(
                    rt.provider_ref.provider,
                    cfg.polish,
                    executor=self._polish_exec,
                    context_getter=sess.current_context,
                    cancel_event=polish_cancel,
                    on_polished_update=lambda txt, g=hud_gen: self.hud.update_partial_text(txt, gen=g),
                    extra_candidates_getter=sess.current_ephemeral_terms,
                )
            self._recording_session = sess

        self.hud.show_recording(gen=sess.hud_gen)

        if self._enable_hw_io and not target.is_elevated:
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
            self._audio.end_session(sess.audio_q)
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

            while not sess.cancel_event.is_set() and not self._shutting_down.is_set():
                chunk = sess.audio_q.get()
                if chunk is None:
                    break
                if sess.eval_allowed:
                    sess.pcm_chunks.append(chunk)
                for seg in chunker.push(chunk):
                    if sess.cancel_event.is_set() or self._shutting_down.is_set():
                        return
                    with sess.lock:
                        cur_asr_ctx = sess.asr_context
                    self.asr.submit(
                        session_id=sess.take_id,
                        samples=seg.samples,
                        overlap=seg.overlap_sec,
                        is_final=False,
                        context=cur_asr_ctx,
                        language=a.language,
                        cancel_event=sess.cancel_event,
                        on_result=lambda r, s=sess: self._on_asr_chunk(s, r),
                    )

            if sess.cancel_event.is_set() or self._shutting_down.is_set():
                return

            tail = chunker.flush()
            with sess.lock:
                cur_asr_ctx = sess.asr_context
            self.asr.submit(
                session_id=sess.take_id,
                samples=tail.samples,
                overlap=tail.overlap_sec,
                is_final=True,
                context=cur_asr_ctx,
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
                    sess.lexicon_text, _ = merge_transcript_segment(sess.lexicon_text, lex_delta, 0.0)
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
        """Coordinate delivery wait with watchdog timeout so completed takes are never dropped (B1-6)."""
        deadline = time.monotonic() + self._post_release_timeout + 5.0
        with self._delivery_cond:
            while not self._shutting_down.is_set() and not sess.cancel_event.is_set() and not sess.finalized:
                if not self._pending_sessions or self._pending_sessions[0] is sess:
                    return True
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self._delivery_cond.wait(timeout=min(0.1, rem))
        return False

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
                    self.history.add(HistoryItem(
                        take_id=sess.take_id,
                        timestamp=time.time(),
                        raw_text=sess.asr_raw,
                        final_text=clean_disfluencies(full_lex),
                        app_name=sess.target.app_name,
                        duration_sec=round(sess.total_audio_sec, 2),
                        total_ms=round((time.perf_counter() - (sess.stopped_at or sess.started_at)) * 1000.0, 1),
                        pasted=False,
                        note="incomplete",
                    ))
                    hud_kind, hud_msg = "error", "已保存部分听写内容"
                else:
                    hud_kind, hud_msg = "error", "听写失败，请重试"
                return

            if not full_lex and not tail_lex:
                hud_kind, hud_msg = "cancelled", "未检测到语音"
                return

            # B1-2: When no polisher is active or Esc interrupted, deliver clean_disfluencies(full_lex) untouched!
            if sess.polisher is None:
                final_text = clean_disfluencies(full_lex)
                outcome_wait = 0.0
                hit_spec = False
                aborted = False
                guardrail_reason = "off"
            elif sess.polish_cancel.is_set():
                sess.polisher.abort()
                final_text = clean_disfluencies(full_lex)
                outcome_wait = 0.0
                hit_spec = False
                aborted = True
                guardrail_reason = "esc_bypass"
            else:
                self.hud.show_polishing(full_lex, gen=sess.hud_gen)
                outcome = sess.polisher.finalize(tail_segment=tail_lex, tail_candidates=tail_cands)
                if sess.polish_cancel.is_set() or outcome.aborted:
                    final_text = clean_disfluencies(full_lex)
                    aborted = True
                else:
                    final_text = outcome.final_text or clean_disfluencies(full_lex)
                    aborted = False
                outcome_wait = outcome.wait_ms
                hit_spec = outcome.hit_speculative
                guardrail_reason = outcome.guardrail_reason

            if not final_text:
                hud_kind, hud_msg = "cancelled", "未检测到语音"
                return

            release_base = sess.stopped_at or sess.started_at
            total_ms = round((time.perf_counter() - release_base) * 1000.0, 1)

            if not self._wait_for_delivery_turn(sess):
                # B1-6: Always preserve completed text in history even if delivery timed out
                if not self._shutting_down.is_set() and not sess.cancel_event.is_set():
                    self.history.add(HistoryItem(
                        take_id=sess.take_id, timestamp=time.time(), raw_text=sess.asr_raw,
                        final_text=final_text, app_name=sess.target.app_name,
                        duration_sec=round(sess.total_audio_sec, 2), total_ms=total_ms,
                        pasted=False, note="delivery_failed",
                    ))
                return

            if self._shutting_down.is_set() or sess.cancel_event.is_set() or sess.finalized:
                return

            delivery = self._deliverer.deliver(final_text, sess.target)
            total_ms = round((time.perf_counter() - release_base) * 1000.0, 1)

            if delivery.pasted:
                hud_kind, hud_msg = "done", ""
                hist_note = ""
                self._schedule_correction_check(sess.take_id, sess.target, delivery.delivered_text or final_text)
            elif delivery.kept_in_clipboard:
                if delivery.reason == "uipi_elevated":
                    hud_kind, hud_msg = "copied", "管理员窗口限制，已复制，请 Ctrl+V"
                    hist_note = "uipi_elevated"
                elif delivery.reason == "window_switched":
                    hud_kind, hud_msg = "copied", "窗口已切换，内容已复制"
                    hist_note = "copied"
                else:
                    hud_kind, hud_msg = "copied", "已复制，按 Ctrl+V 粘贴"
                    hist_note = "copied"
            else:
                hud_kind, hud_msg = "error", "未能粘贴，请从最近听写复制"
                hist_note = "delivery_failed"

            self.history.add(HistoryItem(
                take_id=sess.take_id,
                timestamp=time.time(),
                raw_text=sess.asr_raw,
                final_text=delivery.delivered_text or final_text,
                app_name=sess.target.app_name,
                duration_sec=round(sess.total_audio_sec, 2),
                total_ms=total_ms,
                pasted=delivery.pasted,
                note=hist_note,
            ))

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
                        final_text=delivery.delivered_text or final_text,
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
            self._finish_session(sess, hud_kind=hud_kind, hud_msg=hud_msg)

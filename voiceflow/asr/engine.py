# coding: utf-8
"""Minimal AsrEngine protocol, Fun-ASR-Nano / Qwen3-ASR / SenseVoice adapters, and serial AsrWorker."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from difflib import SequenceMatcher
import os
from pathlib import Path
import queue
import threading
import time
from typing import Callable, List, Optional, Protocol, Tuple

import numpy as np

from voiceflow import MODELS_DIR
from voiceflow.logging_setup import logger
from voiceflow.polish.sanitizer import smooth_seam_period


_FUN_ASR_LANG = {
    "auto": None,
    "zh": "中文",
    "en": "英文",
    "ja": "日文",
    "ko": "韩文",
    "yue": "粤语",
}


class AsrEngine(Protocol):
    """Minimal pluggable ASR contract (3 methods)."""

    name: str

    def transcribe(self, samples: np.ndarray, *, context: str = "", language: str = "auto") -> str:
        ...

    def update_hotwords(self, words: List[str]) -> None:
        ...

    def close(self) -> None:
        ...


class FunAsrNanoEngine:
    """Adapter around vendored Fun-ASR-Nano-GGUF inference runtime."""

    name = "fun_asr_nano"

    def __init__(self, model_dir: Path, *, use_gpu: bool = False, hotwords: Optional[List[str]] = None):
        from voiceflow.asr.vendor.fun_asr.models import Models
        from voiceflow.asr.vendor.fun_asr.pipeline import InferencePipeline
        from voiceflow.asr.vendor.fun_asr.schema import ASREngineConfig

        import psutil

        phys = psutil.cpu_count(logical=False) or 4
        cfg = ASREngineConfig(
            encoder_onnx_path=str(model_dir / "Fun-ASR-Nano-Encoder-Adaptor.fp16.onnx"),
            ctc_onnx_path=str(model_dir / "Fun-ASR-Nano-CTC.fp16.onnx"),
            decoder_gguf_path=str(model_dir / "Fun-ASR-Nano-Decoder.q5_k.gguf"),
            tokens_path=str(model_dir / "tokens.txt"),
            onnx_provider="CPU",
            dml_pad_to=0,
            llm_use_gpu=bool(use_gpu),
            n_threads=min(6, phys),
            n_threads_batch=phys,
            hotwords=list(hotwords or []),
            verbose=False,
        )
        self._models = Models(cfg)
        self._pipeline = InferencePipeline(self._models)

    def transcribe(self, samples: np.ndarray, *, context: str = "", language: str = "auto") -> str:
        if samples is None or len(samples) == 0:
            return ""
        mapped_lang = _FUN_ASR_LANG.get((language or "auto").lower())
        # Deterministic greedy decoding (temperature=0.0): ~10-15% faster & zero sampling drift
        return self._pipeline.transcribe(
            samples.astype(np.float32, copy=False),
            context=context or None,
            language=mapped_lang,
            temperature=0.0,
        )

    def update_hotwords(self, words: List[str]) -> None:
        if self._models and self._models.ctc_decoder:
            self._models.ctc_decoder.update_hotwords(list(words))

    def close(self) -> None:
        if self._models:
            try:
                self._models.cleanup()
            except Exception as e:
                logger.debug(f"[FunAsrNanoEngine] cleanup error: {e}")
            self._models = None
            self._pipeline = None


class SenseVoiceEngine:
    """Adapter around vendored SenseVoice-Small-ONNX inference runtime."""

    name = "sensevoice"

    def __init__(self, model_dir: Path, *, use_gpu: bool = False, hotwords: Optional[List[str]] = None):
        from voiceflow.asr.vendor.sensevoice.engine import SenseVoiceInference
        from voiceflow.asr.vendor.sensevoice.schema import ASREngineConfig

        cfg = ASREngineConfig(
            encoder_path=str(model_dir / "SenseVoice-Encoder.fp16.onnx"),
            decoder_path=str(model_dir / "SenseVoice-CTC.fp16.onnx"),
            tokenizer_path=str(model_dir / "tokenizer.bpe.model"),
            onnx_provider="cpu",
            hotwords=list(hotwords or []),
            itn=True,
        )
        self._engine = SenseVoiceInference(cfg)

    def transcribe(self, samples: np.ndarray, *, context: str = "", language: str = "auto") -> str:
        if samples is None or len(samples) == 0:
            return ""
        lid = (language or "auto").lower()
        res = self._engine.recognize(samples.astype(np.float32, copy=False), lid=lid, itn=True)
        return (res.text or "").strip()

    def update_hotwords(self, words: List[str]) -> None:
        if self._engine:
            self._engine.update_hotwords(list(words))

    def close(self) -> None:
        self._engine = None


_QWEN3_ASR_LANG = {
    "auto": None,
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "yue": "Cantonese",
}


class Qwen3AsrEngine:
    """Adapter around vendored Qwen3-ASR-1.7B-GGUF (recommended for discrete-GPU PCs via Vulkan)."""

    name = "qwen3_asr"

    def __init__(self, model_dir: Path, *, use_gpu: bool = True, hotwords: Optional[List[str]] = None):
        from voiceflow.asr.vendor.qwen3_asr.asr import QwenASREngine as _QwenInternal
        from voiceflow.asr.vendor.qwen3_asr.schema import ASREngineConfig

        cfg = ASREngineConfig(
            model_dir=str(model_dir),
            encoder_frontend_fn="qwen3_asr_encoder_frontend.onnx",
            encoder_backend_fn="qwen3_asr_encoder_backend.onnx",
            llm_fn="qwen3_asr_llm.gguf",
            onnx_provider="CPU",
            llm_use_gpu=bool(use_gpu),
            verbose=False,
        )
        self._engine = _QwenInternal(cfg)
        self._hotwords_hint: str = ""
        if hotwords:
            self.update_hotwords(hotwords)

    def transcribe(self, samples: np.ndarray, *, context: str = "", language: str = "auto") -> str:
        if samples is None or len(samples) < 1600:
            return ""
        mapped_lang = _QWEN3_ASR_LANG.get((language or "auto").lower())
        merged_ctx = ", ".join(p for p in (context.strip(), self._hotwords_hint) if p)
        return self._engine.transcribe(
            samples,
            context=merged_ctx or None,
            language=mapped_lang,
            temperature=0.0,
        )

    def update_hotwords(self, words: List[str]) -> None:
        clean = [w.split("|", 1)[0].strip() for w in words if w.strip() and "~~~" not in w]
        self._hotwords_hint = ", ".join(clean[:60])

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.shutdown()
            except Exception as e:
                logger.debug(f"[Qwen3AsrEngine] cleanup error: {e}")
            self._engine = None


def create_asr_engine(
    engine_name: str,
    *,
    models_dir: Path = MODELS_DIR,
    use_gpu: bool = False,
    hotwords: Optional[List[str]] = None,
) -> AsrEngine:
    name = (engine_name or "fun_asr_nano").lower()
    if name == "sensevoice":
        return SenseVoiceEngine(models_dir / "SenseVoice-Small", use_gpu=use_gpu, hotwords=hotwords)
    if name == "qwen3_asr":
        return Qwen3AsrEngine(models_dir / "Qwen3-ASR-1.7B", use_gpu=use_gpu, hotwords=hotwords)
    return FunAsrNanoEngine(models_dir / "Fun-ASR-Nano", use_gpu=use_gpu, hotwords=hotwords)


def _is_ascii_alnum(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def _strip_context_echo(prev_text: str, seg: str) -> Tuple[str, str]:
    """
    Strip rare exact prefix echo caused by cross-segment context hinting.
    Returns (adjusted_prev_text, deduplicated_seg).
    - Respects ASCII word boundaries so English plurals/inflections are never split mid-word.
    - Across strong sentence-enders (。！？!?), only strips long >=7-char clause echoes so
      new-sentence subjects are preserved, and cleans up orphaned/duplicate '。'.
    """
    ended_sentence = bool(prev_text) and prev_text[-1] in "。！？!?"
    prev_core = prev_text.rstrip("，,。！？!?；： ")
    min_k = 7 if ended_sentence else 4
    if len(prev_core) < min_k or len(seg) < min_k:
        return prev_text, seg
    max_k = min(len(prev_core), len(seg), 20)
    for k in range(max_k, min_k - 1, -1):
        if not prev_core.endswith(seg[:k]):
            continue
        # Never slice inside an ASCII word on either side of the match
        if _is_ascii_alnum(seg[k - 1]) and k < len(seg) and _is_ascii_alnum(seg[k]):
            continue
        if _is_ascii_alnum(seg[0]) and len(prev_core) > k and _is_ascii_alnum(prev_core[-k - 1]):
            continue
        rest = seg[k:].lstrip("，,、 ")
        if not rest or all(ch in "，,。！？!?；：、" for ch in rest):
            return prev_text, ""
        if ended_sentence and prev_text.endswith("。") and not prev_text.endswith("。。"):
            return prev_text[:-1], rest
        return prev_text, rest
    return prev_text, seg


def merge_transcript_segment(prev_text: str, seg_text: str, overlap: float = 0.0) -> Tuple[str, str]:
    """
    Pure functional merge of a new ASR chunk into accumulated text.
    Returns (merged_full_text, incremental_delta).

    - overlap <= 0 (VAD natural pause cut): preserve genuine boundaries, smooth spurious mid-sentence
      periods at dangling seams, and guard against context prefix echo.
    - overlap > 0 (hard cut with audio overlap): deduplicate suffix/prefix overlap cleanly.
    """
    seg = (seg_text or "").strip()
    if not seg:
        return prev_text, ""
    if not prev_text:
        return seg, seg

    if overlap <= 0.0:
        base, dedup_seg = _strip_context_echo(prev_text, seg)
        if not dedup_seg:
            return base, ""
        base = smooth_seam_period(base, dedup_seg)
        need_space = (
            base[-1].isascii() and base[-1].isalnum()
            and dedup_seg[0].isascii() and dedup_seg[0].isalnum()
        )
        merged = f"{base} {dedup_seg}" if need_space else f"{base}{dedup_seg}"
        return merged, dedup_seg

    # Overlap deduplication on boundary window
    win = min(len(prev_text), len(seg), 24)
    tail = prev_text[-win:]
    head = seg[:win]
    match = SequenceMatcher(None, tail, head).find_longest_match(0, len(tail), 0, len(head))
    if match.size >= 2 and (match.a + match.size >= len(tail) - 2) and match.b <= 2:
        delta = seg[match.b + match.size:]
        merged = prev_text[: len(prev_text) - (len(tail) - match.a - match.size)] + delta
        return merged, delta.strip()

    base = smooth_seam_period(prev_text, seg)
    merged = base + seg
    return merged, seg


@dataclass(frozen=True)
class AsrChunkResult:
    session_id: str
    is_final: bool
    raw_segment: str
    overlap: float
    duration_sec: float
    asr_ms: float
    error: str = ""


@dataclass(frozen=True)
class _TranscribeJob:
    session_id: str
    samples: np.ndarray
    overlap: float
    is_final: bool
    context: str
    language: str
    cancel_event: threading.Event
    on_result: Callable[[AsrChunkResult], None]
    context_getter: Optional[Callable[[], str]] = None


@dataclass(frozen=True)
class _LoadEngineJob:
    engine_name: str
    use_gpu: bool
    hotwords: List[str]
    on_done: Optional[Callable[[bool, str], None]] = None


@dataclass(frozen=True)
class _UpdateHotwordsJob:
    hotwords: List[str]


@dataclass(frozen=True)
class _WakeJob:
    pass


def is_fullscreen_3d_active() -> bool:
    """Lightweight (<1ms) Win32 check for exclusive fullscreen Direct3D/Vulkan games; safe False fallback."""
    if os.name != "nt":
        return False
    try:
        state = ctypes.c_int(0)
        hr = ctypes.windll.shell32.SHQueryUserNotificationState(ctypes.byref(state))
        # QUNS_RUNNING_D3D_FULL_SCREEN = 3
        return hr == 0 and state.value == 3
    except Exception:
        return False


class AsrWorker:
    """
    Single serial worker thread guarding native C++ ASR engines.
    Completely exception-isolated: a single failing inference can never kill the worker thread.
    """

    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        engine_factory: Callable[..., AsrEngine] = create_asr_engine,
        on_status: Optional[Callable[[str, str], None]] = None,
        fullscreen_3d_probe: Callable[[], bool] = is_fullscreen_3d_active,
    ):
        self._models_dir = models_dir
        self._factory = engine_factory
        self._on_status = on_status
        self._fullscreen_3d_probe = fullscreen_3d_probe
        self._q: "queue.Queue[object]" = queue.Queue()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._engine: Optional[AsrEngine] = None
        self._engine_name: str = ""
        self._loading_name: str = ""
        self._failed_engine: str = ""
        self._use_gpu: bool = False
        self._active_key: Optional[Tuple[str, bool]] = None
        self._hotwords: List[str] = []
        self._parked_for_idle: bool = False
        self._idle_unload_sec: float = 0.0
        self._last_active: float = time.monotonic()
        self._last_fs_probe: float = 0.0
        self._last_error: str = ""
        self._thread = threading.Thread(target=self._loop, daemon=True, name="vf-asr-worker")
        self._thread.start()

    @property
    def is_ready(self) -> bool:
        return (self._engine is not None or self._parked_for_idle) and not self._stop.is_set()

    @property
    def is_loaded_in_memory(self) -> bool:
        return self._engine is not None

    @property
    def current_engine_name(self) -> str:
        return self._engine_name

    @property
    def loading_engine_name(self) -> str:
        return self._loading_name

    @property
    def failed_engine_name(self) -> str:
        return self._failed_engine

    @property
    def active_key(self) -> Optional[Tuple[str, bool]]:
        return self._active_key

    @property
    def last_error(self) -> str:
        return self._last_error

    def clear_failed_engine(self) -> None:
        self._failed_engine = ""

    def set_idle_unload_minutes(self, minutes: int) -> None:
        self._idle_unload_sec = max(0.0, float(minutes) * 60.0)

    def set_idle_unload_seconds(self, seconds: float) -> None:
        """Fine-grained setter (used by tests & idle VRAM release)."""
        self._idle_unload_sec = max(0.0, float(seconds))

    def load_engine(
        self,
        engine_name: str,
        *,
        use_gpu: bool = False,
        hotwords: Optional[List[str]] = None,
        on_done: Optional[Callable[[bool, str], None]] = None,
    ) -> None:
        self._q.put(_LoadEngineJob(engine_name, use_gpu, list(hotwords or []), on_done))

    def update_hotwords(self, words: List[str]) -> None:
        self._q.put(_UpdateHotwordsJob(list(words)))

    def wake_async(self) -> None:
        """Immediately pre-wake a parked GPU/CPU engine at hotkey-down so reload overlaps with speech."""
        if self._engine is None and self._parked_for_idle and self._engine_name:
            self._q.put(_WakeJob())

    def submit(
        self,
        *,
        session_id: str,
        samples: np.ndarray,
        overlap: float,
        is_final: bool,
        context: str,
        language: str,
        cancel_event: threading.Event,
        on_result: Callable[[AsrChunkResult], None],
        context_getter: Optional[Callable[[], str]] = None,
    ) -> None:
        self._q.put(_TranscribeJob(
            session_id=session_id,
            samples=samples,
            overlap=overlap,
            is_final=is_final,
            context=context,
            language=language,
            cancel_event=cancel_event,
            on_result=on_result,
            context_getter=context_getter,
        ))

    def wait_ready(self, timeout: float = 30.0) -> bool:
        return self._ready.wait(timeout=timeout) and self._engine is not None

    def stop(self) -> None:
        self._stop.set()
        self._q.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout=4.0)

    def _notify(self, state: str, msg: str) -> None:
        if self._on_status:
            try:
                self._on_status(state, msg)
            except Exception:
                pass

    def _should_idle_unload(self, now: float) -> str:
        """Return unload reason string if engine should park now, else empty string."""
        if self._idle_unload_sec <= 0.0 or self._engine is None:
            return ""
        idle_for = now - self._last_active
        if idle_for >= self._idle_unload_sec:
            return f"idle {idle_for:.0f}s"
        # Release GPU VRAM earlier (after 5 min idle) if an exclusive fullscreen 3D game is running
        early_sec = min(self._idle_unload_sec, 300.0)
        if self._use_gpu and idle_for >= early_sec and (now - self._last_fs_probe) >= 15.0:
            self._last_fs_probe = now
            try:
                if self._fullscreen_3d_probe():
                    return f"fullscreen 3D active after {idle_for:.0f}s idle"
            except Exception:
                pass
        return ""

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._q.get(timeout=0.5)
            except queue.Empty:
                reason = self._should_idle_unload(time.monotonic())
                if reason:
                    logger.info(
                        f"[AsrWorker] Unloading {self._engine_name} to free VRAM/RAM ({reason})"
                    )
                    try:
                        self._engine.close()
                    except Exception:
                        pass
                    self._engine = None
                    self._parked_for_idle = True
                    self._notify("ready", "待机")
                continue

            if job is None:
                break

            if isinstance(job, _LoadEngineJob):
                self._handle_load(job)
            elif isinstance(job, _WakeJob):
                if self._engine is None and self._parked_for_idle and self._engine_name:
                    self._handle_load(_LoadEngineJob(self._engine_name, self._use_gpu, list(self._hotwords)))
            elif isinstance(job, _UpdateHotwordsJob):
                self._hotwords = list(job.hotwords)
                if self._engine is not None:
                    try:
                        self._engine.update_hotwords(job.hotwords)
                    except Exception as e:
                        logger.warning(f"[AsrWorker] hotword update failed: {e}")
            elif isinstance(job, _TranscribeJob):
                self._handle_transcribe(job)

        # Clean shutdown
        if self._engine is not None:
            try:
                self._engine.close()
            except Exception:
                pass
            self._engine = None

    def _handle_load(self, job: _LoadEngineJob) -> None:
        """Load and validate replacement engine before releasing the working engine."""
        self._loading_name = job.engine_name
        self._notify("loading", "正在加载模型")
        t0 = time.perf_counter()
        try:
            new_eng = self._factory(
                job.engine_name,
                models_dir=self._models_dir,
                use_gpu=job.use_gpu,
                hotwords=job.hotwords,
            )
            old_eng = self._engine
            self._engine = new_eng
            self._engine_name = job.engine_name
            self._use_gpu = job.use_gpu
            self._active_key = (job.engine_name, job.use_gpu)
            self._hotwords = list(job.hotwords)
            self._parked_for_idle = False
            self._last_active = time.monotonic()
            self._last_error = ""
            self._failed_engine = ""
            self._loading_name = ""
            self._ready.set()
            if old_eng is not None and old_eng is not new_eng:
                try:
                    old_eng.close()
                except Exception:
                    pass
            dt = time.perf_counter() - t0
            logger.info(f"[AsrWorker] Engine loaded: {job.engine_name} (gpu={job.use_gpu}, {dt:.2f}s)")
            self._notify("ready", "可以听写")
            if job.on_done:
                job.on_done(True, job.engine_name)
        except Exception as e:
            self._last_error = str(e)
            self._failed_engine = job.engine_name
            self._loading_name = ""
            self._ready.set()
            logger.error(f"[AsrWorker] Failed to load {job.engine_name} (keeping previous engine={self._engine_name!r}): {e}")
            if self._engine is not None:
                self._notify("ready", "切换失败，继续使用原模型")
            else:
                self._notify("error", "模型加载失败")
            if job.on_done:
                job.on_done(False, str(e))

    def _handle_transcribe(self, job: _TranscribeJob) -> None:
        if job.cancel_event.is_set():
            return
        self._last_active = time.monotonic()
        dur = float(len(job.samples)) / 16000.0 if job.samples is not None else 0.0
        # Auto-wake engine on demand if previously unloaded for idle VRAM savings
        if self._engine is None and self._parked_for_idle and self._engine_name:
            self._handle_load(_LoadEngineJob(self._engine_name, self._use_gpu, list(self._hotwords)))
        if self._engine is None:
            res = AsrChunkResult(
                session_id=job.session_id,
                is_final=job.is_final,
                raw_segment="",
                overlap=job.overlap,
                duration_sec=dur,
                asr_ms=0.0,
                error=self._last_error or "ASR engine not loaded",
            )
            self._deliver(job, res)
            return

        if job.samples is None or len(job.samples) < 320:
            res = AsrChunkResult(
                session_id=job.session_id,
                is_final=job.is_final,
                raw_segment="",
                overlap=job.overlap,
                duration_sec=dur,
                asr_ms=0.0,
            )
            self._deliver(job, res)
            return

        t0 = time.perf_counter()
        try:
            ctx = job.context_getter() if job.context_getter is not None else job.context
            text = self._engine.transcribe(
                job.samples,
                context=ctx,
                language=job.language,
            )
            asr_ms = (time.perf_counter() - t0) * 1000.0
            res = AsrChunkResult(
                session_id=job.session_id,
                is_final=job.is_final,
                raw_segment=text,
                overlap=job.overlap,
                duration_sec=dur,
                asr_ms=asr_ms,
            )
        except Exception as e:
            logger.error(f"[AsrWorker] Inference exception on {job.session_id[:8]}: {e}", exc_info=True)
            res = AsrChunkResult(
                session_id=job.session_id,
                is_final=job.is_final,
                raw_segment="",
                overlap=job.overlap,
                duration_sec=dur,
                asr_ms=(time.perf_counter() - t0) * 1000.0,
                error=str(e),
            )
        self._deliver(job, res)

    @staticmethod
    def _deliver(job: _TranscribeJob, res: AsrChunkResult) -> None:
        if job.cancel_event.is_set():
            return
        try:
            job.on_result(res)
        except Exception as e:
            logger.error(f"[AsrWorker] Result callback error: {e}", exc_info=True)

# coding: utf-8
"""Silero VAD ONNX semantic chunker (preserves tail speech on max-duration interior pause cuts and zero-overlap pauses)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Dict, List, Optional, Protocol, Tuple

import numpy as np

from voiceflow import MODELS_DIR
from voiceflow.logging_setup import logger

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512  # 32ms @ 16kHz

_SESSION_CACHE_LOCK = threading.Lock()
_SESSION_CACHE: Dict[str, Tuple[object, str]] = {}


def _get_cached_silero_session(model_path: Path) -> Tuple[object, str]:
    """Compile and smoke-test Silero ONNX session ONCE per path; each take allocates only lightweight (h, c) state."""
    key = str(model_path.resolve())
    with _SESSION_CACHE_LOCK:
        cached = _SESSION_CACHE.get(key)
        if cached is not None:
            return cached

        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        sess = ort.InferenceSession(key, sess_options=opts, providers=["CPUExecutionProvider"])
        in_names = frozenset(i.name for i in sess.get_inputs())
        if {"input", "state", "sr"}.issubset(in_names):
            variant = "v5"
        elif {"x", "h", "c"}.issubset(in_names):
            variant = "v4_xhc"
        elif {"input", "h", "c", "sr"}.issubset(in_names):
            variant = "v4_input_sr"
        else:
            raise ValueError(f"Unsupported Silero VAD ONNX input signature: {sorted(in_names)}")

        # One-time zero-frame smoke verification before caching
        z = np.zeros((1, FRAME_SAMPLES), dtype=np.float32)
        sr = np.array(SAMPLE_RATE, dtype=np.int64)
        if variant == "v5":
            sess.run(None, {"input": np.zeros((1, FRAME_SAMPLES + 64), dtype=np.float32), "state": np.zeros((2, 1, 128), dtype=np.float32), "sr": sr})
        elif variant == "v4_xhc":
            sess.run(None, {"x": z, "h": np.zeros((2, 1, 64), dtype=np.float32), "c": np.zeros((2, 1, 64), dtype=np.float32)})
        else:
            sess.run(None, {"input": z, "h": np.zeros((2, 1, 64), dtype=np.float32), "c": np.zeros((2, 1, 64), dtype=np.float32), "sr": sr})

        _SESSION_CACHE[key] = (sess, variant)
        return sess, variant


class FrameVad(Protocol):
    def reset(self) -> None: ...
    def speech_prob(self, frame_512: np.ndarray) -> float: ...


class SileroOnnxVad:
    """
    Lightweight per-take Silero VAD handle sharing a cached read-only ONNX InferenceSession.
    Zero per-take ONNX load overhead while preserving isolated recurrent (h, c) / state arrays.
    """

    def __init__(self, model_path: Path):
        self._sess, self._variant = _get_cached_silero_session(model_path)
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self._context_size = 64
        self.reset()

    def reset(self) -> None:
        if self._variant == "v5":
            self._state = np.zeros((2, 1, 128), dtype=np.float32)
            self._context = np.zeros((1, self._context_size), dtype=np.float32)
        else:
            self._h = np.zeros((2, 1, 64), dtype=np.float32)
            self._c = np.zeros((2, 1, 64), dtype=np.float32)

    def speech_prob(self, frame_512: np.ndarray) -> float:
        x = np.ascontiguousarray(frame_512, dtype=np.float32).reshape(1, FRAME_SAMPLES)
        # Gentle quiet-speech safeguard: prevent low-gain RDP/mic input (0.003..0.018 RMS) from dropping below VAD
        # while leaving digital silence (<0.003) and normal speech (>=0.018) completely untouched.
        frame_rms = float(np.sqrt(np.mean(x * x)))
        if 0.003 <= frame_rms < 0.018:
            gain = min(3.0, 0.025 / frame_rms)
            x = np.clip(x * gain, -1.0, 1.0)
        if self._variant == "v5":
            inp = np.concatenate([self._context, x], axis=1)
            out, self._state = self._sess.run(None, {"input": inp, "state": self._state, "sr": self._sr})
            self._context = inp[:, -self._context_size:]
            return float(out[0][0])
        if self._variant == "v4_xhc":
            out, self._h, self._c = self._sess.run(None, {"x": x, "h": self._h, "c": self._c})
            return float(out[0][0])
        out, self._h, self._c = self._sess.run(None, {"input": x, "h": self._h, "c": self._c, "sr": self._sr})
        return float(out[0][0])


class EnergyFallbackVad:
    """Zero-dependency RMS energy fallback if silero_vad.onnx is missing or incompatible."""

    def __init__(self, rms_threshold: float = 0.012):
        self._th = rms_threshold

    def reset(self) -> None:
        pass

    def speech_prob(self, frame_512: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(frame_512 * frame_512)))
        return 0.9 if rms >= self._th else 0.05


def create_vad(model_path: Optional[Path] = None) -> FrameVad:
    p = model_path or (MODELS_DIR / "silero_vad.onnx")
    if p.is_file():
        try:
            return SileroOnnxVad(p)
        except Exception as e:
            logger.warning(f"[VAD] Failed to load/verify {p}, falling back to energy VAD: {e}")
    return EnergyFallbackVad()


@dataclass(frozen=True)
class AudioSegment:
    samples: np.ndarray
    overlap_sec: float
    has_speech: bool = True

    @property
    def duration_sec(self) -> float:
        return float(len(self.samples)) / SAMPLE_RATE


class VadSegmenter:
    """
    Semantic phrase segmenter driven by Silero VAD:
    - Natural pause cut once duration >= min_seg_sec (incoming overlap accurately tracked).
    - At max_seg_sec, searches interior pause; discards silence-only windows so ASR never hallucinates on silence.
    """

    def __init__(
        self,
        vad: Optional[FrameVad] = None,
        *,
        min_seg_sec: float = 3.0,
        max_seg_sec: float = 9.0,
        silence_ms: int = 420,
        threshold: float = 0.5,
        hard_overlap: float = 0.6,
        trailing_min_seg_sec: float = 3.0,
        trailing_silence_ms: int = 500,
    ):
        self._vad = vad or create_vad()
        self._min_frames = max(1, int(round(min_seg_sec * SAMPLE_RATE / FRAME_SAMPLES)))
        self._max_frames = max(self._min_frames + 1, int(round(max_seg_sec * SAMPLE_RATE / FRAME_SAMPLES)))
        self._silence_frames = max(1, int(round(silence_ms * SAMPLE_RATE / 1000.0 / FRAME_SAMPLES)))
        self._trailing_min_frames = max(1, int(round(trailing_min_seg_sec * SAMPLE_RATE / FRAME_SAMPLES)))
        self._trailing_silence_frames = max(1, int(round(trailing_silence_ms * SAMPLE_RATE / 1000.0 / FRAME_SAMPLES)))
        self._threshold = float(threshold)
        self._hard_overlap_frames = int(round(max(0.0, float(hard_overlap)) * SAMPLE_RATE / FRAME_SAMPLES))
        self._min_speech_frames = 3
        self.reset()

    def reset(self) -> None:
        self._vad.reset()
        self._remainder = np.empty(0, dtype=np.float32)
        self._frames: List[np.ndarray] = []
        self._frame_speech: List[bool] = []
        self._frame_probs: List[float] = []
        self._speech_frames = 0
        self._total_speech_frames = 0
        self._trailing_silence = 0
        self._post_cut_silence_ms: float = 0.0
        self._emitted_segments = 0
        self._incoming_overlap_frames = 0

    @property
    def has_seen_speech(self) -> bool:
        """True once any confirmed or soft-envelope speech frame has been observed in this take."""
        if self._emitted_segments > 0 or self._speech_frames > 0:
            return True
        soft = min(0.15, self._threshold * 0.3)
        return any(p >= soft for p in self._frame_probs)

    @property
    def total_speech_frames(self) -> int:
        return self._total_speech_frames

    @property
    def trailing_silence_ms(self) -> float:
        """Trailing duration (ms) below the soft speech-envelope threshold (protects fading consonants)."""
        if not self._frame_probs:
            return self._post_cut_silence_ms
        soft = min(0.15, self._threshold * 0.3)
        sil = 0
        for p in reversed(self._frame_probs):
            if p >= soft:
                break
            sil += 1
        return sil * FRAME_SAMPLES * 1000.0 / SAMPLE_RATE

    def _rebuild_tail_state(self) -> None:
        self._speech_frames = sum(1 for s in self._frame_speech if s)
        sil = 0
        for s in reversed(self._frame_speech):
            if s:
                break
            sil += 1
        self._trailing_silence = sil

    def _find_best_pause_frame(self) -> Optional[int]:
        """Locate longest interior silence run >= 5 frames (~160ms) in the latter 75% of buffer."""
        n = len(self._frame_speech)
        start_search = max(self._min_frames // 2, int(n * 0.25))
        best_len = 0
        best_end = -1
        cur_len = 0
        for idx in range(start_search, n):
            if not self._frame_speech[idx]:
                cur_len += 1
            else:
                if cur_len >= 5 and cur_len > best_len:
                    best_len = cur_len
                    best_end = idx
                cur_len = 0
        if cur_len >= 5 and cur_len > best_len:
            best_len = cur_len
            best_end = n
        return best_end if best_end > 0 else None

    def push(self, pcm_float32: np.ndarray) -> List[AudioSegment]:
        x = np.asarray(pcm_float32, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return []
        buf = np.concatenate([self._remainder, x]) if self._remainder.size > 0 else x
        segments: List[AudioSegment] = []

        pos = 0
        total = buf.size
        while pos + FRAME_SAMPLES <= total:
            frame = buf[pos : pos + FRAME_SAMPLES]
            pos += FRAME_SAMPLES
            prob = float(self._vad.speech_prob(frame))
            is_speech = prob >= self._threshold

            self._frames.append(frame)
            self._frame_speech.append(is_speech)
            self._frame_probs.append(prob)
            if is_speech:
                self._speech_frames += 1
                self._total_speech_frames += 1
                self._trailing_silence = 0
            else:
                self._trailing_silence += 1

            n_frames = len(self._frames)
            min_f = self._min_frames if self._emitted_segments == 0 else self._trailing_min_frames
            sil_f = self._silence_frames if self._emitted_segments == 0 else self._trailing_silence_frames

            # 1) Natural pause cut (zero outgoing overlap)
            if self._speech_frames >= self._min_speech_frames and n_frames >= min_f and self._trailing_silence >= sil_f:
                seg = self._consume_prefix(n_frames, outgoing_overlap_frames=0)
                if seg is not None:
                    segments.append(seg)
            # 2) Max duration reached
            elif n_frames >= self._max_frames:
                if self._speech_frames < self._min_speech_frames:
                    self._discard_prefix(n_frames)
                else:
                    pause_idx = self._find_best_pause_frame()
                    if pause_idx is not None and pause_idx <= n_frames:
                        seg = self._consume_prefix(pause_idx, outgoing_overlap_frames=0)
                    else:
                        seg = self._consume_prefix(n_frames, outgoing_overlap_frames=self._hard_overlap_frames)
                    if seg is not None:
                        segments.append(seg)

        self._remainder = buf[pos:].copy() if pos < total else np.empty(0, dtype=np.float32)
        return segments

    def _discard_prefix(self, cut_frames: int) -> None:
        cut_frames = max(0, min(cut_frames, len(self._frames)))
        self._frames = self._frames[cut_frames:]
        self._frame_speech = self._frame_speech[cut_frames:]
        self._frame_probs = self._frame_probs[cut_frames:]
        self._incoming_overlap_frames = 0
        self._rebuild_tail_state()

    @staticmethod
    def _trim_silence_frames(
        frames: List[np.ndarray],
        frame_speech: List[bool],
        *,
        allow_trim_head: bool,
        frame_probs: Optional[List[float]] = None,
        soft_threshold: float = 0.15,
        pad_frames: int = 5,
    ) -> np.ndarray:
        """Dual-threshold silence trim: expand outward across low-probability onset/decay frames, then keep ~160ms pad."""
        n = len(frames)
        if n == 0:
            return np.empty(0, dtype=np.float32)
        first = next((i for i, s in enumerate(frame_speech) if s), None)
        if first is None:
            return np.concatenate(frames)
        last = n - 1 - next(i for i, s in enumerate(reversed(frame_speech)) if s)

        if frame_probs is not None and len(frame_probs) == n:
            # Expand outward from confirmed speech across soft onset/tail frames (bridging up to 2 dip frames)
            gap = 0
            i = first - 1
            while i >= 0:
                if frame_probs[i] >= soft_threshold:
                    first = i
                    gap = 0
                else:
                    gap += 1
                    if gap > 2:
                        break
                i -= 1
            gap = 0
            j = last + 1
            while j < n:
                if frame_probs[j] >= soft_threshold:
                    last = j
                    gap = 0
                else:
                    gap += 1
                    if gap > 2:
                        break
                j += 1

        start = max(0, first - pad_frames) if allow_trim_head else 0
        end = min(n, last + pad_frames + 1)
        return np.concatenate(frames[start:end])

    def _consume_prefix(self, cut_frames: int, outgoing_overlap_frames: int) -> Optional[AudioSegment]:
        cut_frames = max(1, min(cut_frames, len(self._frames)))
        prefix_speech = sum(1 for s in self._frame_speech[:cut_frames] if s)
        incoming_ov_sec = (self._incoming_overlap_frames * FRAME_SAMPLES) / SAMPLE_RATE

        seg: Optional[AudioSegment] = None
        if prefix_speech >= self._min_speech_frames:
            pcm = self._trim_silence_frames(
                self._frames[:cut_frames],
                self._frame_speech[:cut_frames],
                allow_trim_head=(self._incoming_overlap_frames == 0),
                frame_probs=self._frame_probs[:cut_frames],
                soft_threshold=min(0.15, self._threshold * 0.3),
            )
            seg = AudioSegment(samples=pcm, overlap_sec=incoming_ov_sec, has_speech=True)
            self._emitted_segments += 1

        retained = min(outgoing_overlap_frames, cut_frames) if seg is not None else 0
        # Preserve trailing silence memory across clean natural-pause cuts so immediate release still sees silence
        if retained == 0 and cut_frames == len(self._frame_probs):
            self._post_cut_silence_ms = self.trailing_silence_ms
        else:
            self._post_cut_silence_ms = 0.0
        keep_from = cut_frames - retained
        self._frames = self._frames[keep_from:]
        self._frame_speech = self._frame_speech[keep_from:]
        self._frame_probs = self._frame_probs[keep_from:]
        self._incoming_overlap_frames = retained
        self._rebuild_tail_state()
        return seg

    def flush(self) -> AudioSegment:
        if self._remainder.size >= FRAME_SAMPLES // 2:
            padded = np.zeros(FRAME_SAMPLES, dtype=np.float32)
            padded[: self._remainder.size] = self._remainder
            prob = float(self._vad.speech_prob(padded))
            self._frames.append(self._remainder.copy())
            self._frame_speech.append(prob >= self._threshold)
            self._frame_probs.append(prob)
            self._remainder = np.empty(0, dtype=np.float32)
            self._rebuild_tail_state()

        new_speech_frames = sum(1 for s in self._frame_speech[self._incoming_overlap_frames:] if s)
        has_real_tail_speech = (
            (self._emitted_segments == 0 and self._speech_frames >= self._min_speech_frames)
            or (self._emitted_segments > 0 and new_speech_frames >= 2)
        )

        if has_real_tail_speech and self._frames:
            pcm = self._trim_silence_frames(
                self._frames,
                self._frame_speech,
                allow_trim_head=(self._incoming_overlap_frames == 0),
                frame_probs=self._frame_probs,
                soft_threshold=min(0.15, self._threshold * 0.3),
            )
            if self._remainder.size > 0 and self._frame_speech[-1]:
                pcm = np.concatenate([pcm, self._remainder])
            ov_sec = (self._incoming_overlap_frames * FRAME_SAMPLES) / SAMPLE_RATE
            seg = AudioSegment(samples=pcm, overlap_sec=ov_sec, has_speech=True)
        else:
            seg = AudioSegment(samples=np.empty(0, dtype=np.float32), overlap_sec=0.0, has_speech=False)
        self.reset()
        return seg

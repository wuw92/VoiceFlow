# coding: utf-8
"""Decoupled async ring-buffer evaluation store: writes 16kHz WAV + bound metadata off hot path with cap eviction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import queue
import threading
import time
from typing import Any, Dict, List, Optional
import wave

import numpy as np

from voiceflow import DATA_DIR
from voiceflow.logging_setup import logger

DEFAULT_EVAL_DIR = DATA_DIR / "eval_ring"


@dataclass(frozen=True)
class EvalSampleMeta:
    take_id: str
    timestamp: float
    wav_file: str
    duration_sec: float
    engine: str
    provider: str
    app_name: str
    context: str
    asr_raw: str
    lexicon_text: str
    final_text: str
    asr_ms: float
    polish_ms: float
    total_ms: float
    hit_speculative: bool
    aborted: bool
    guardrail_reason: str = "ok"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def write_pcm16k_wav(path: Path, samples_f32: np.ndarray, sample_rate: int = 16000) -> None:
    arr = np.asarray(samples_f32, dtype=np.float32).reshape(-1)
    pcm16 = np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".wav.tmp")
    with wave.open(str(tmp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    tmp.replace(path)


class EvalRingStore:
    """
    Fully automatic, zero-hot-path-I/O ring buffer for offline model/VAD/polish evaluation.
    - Enqueues (pcm, meta) in O(1) without blocking dictation delivery.
    - Background writer persists <take_id>.wav + manifest.jsonl and evicts oldest beyond max_items.
    """

    def __init__(
        self,
        root_dir: Path = DEFAULT_EVAL_DIR,
        *,
        enabled: bool = True,
        max_items: int = 50,
    ):
        self.root_dir = root_dir
        self._manifest = root_dir / "manifest.jsonl"
        self._lock = threading.Lock()
        self._enabled = bool(enabled)
        self._max_items = max(5, int(max_items))
        self._generation = 0
        self._q: "queue.Queue[Optional[tuple[int, np.ndarray, EvalSampleMeta]]]" = queue.Queue(maxsize=64)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="vf-eval-ring")
        self._thread.start()

    def current_generation(self) -> int:
        with self._lock:
            return self._generation

    def configure(self, *, enabled: bool, max_items: int) -> None:
        with self._lock:
            was_enabled = self._enabled
            self._enabled = bool(enabled)
            self._max_items = max(5, int(max_items))
            if was_enabled and not self._enabled:
                self._generation += 1

    def record_async(self, samples_f32: np.ndarray, meta: EvalSampleMeta, *, captured_gen: Optional[int] = None) -> bool:
        with self._lock:
            if not self._enabled:
                return False
            gen = self._generation
            if captured_gen is not None and captured_gen != gen:
                return False
        if samples_f32 is None or samples_f32.size < 1600:
            return False
        try:
            self._q.put_nowait((gen, samples_f32.copy(), meta))
            return True
        except queue.Full:
            return False

    def flush(self, timeout: float = 3.0) -> None:
        done = threading.Event()
        t = threading.Thread(target=lambda: (self._q.join(), done.set()), daemon=True)
        t.start()
        done.wait(timeout=timeout)

    def stats(self) -> Dict[str, Any]:
        entries = self.list_entries()
        total_bytes = sum(
            (self.root_dir / e["wav_file"]).stat().st_size
            for e in entries
            if (self.root_dir / e["wav_file"]).is_file()
        )
        with self._lock:
            return {
                "enabled": self._enabled,
                "max_items": self._max_items,
                "count": len(entries),
                "size_mb": round(total_bytes / (1024 ** 2), 2),
                "dir": str(self.root_dir),
            }

    def list_entries(self) -> List[Dict[str, Any]]:
        if not self._manifest.is_file():
            return []
        rows: List[Dict[str, Any]] = []
        try:
            for line in self._manifest.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
        except Exception:
            return []
        return rows

    def clear(self) -> int:
        removed = 0
        with self._lock:
            # Bump generation so any in-flight or queued pre-clear samples are dropped (P1-26)
            self._generation += 1
            if self.root_dir.is_dir():
                for p in list(self.root_dir.glob("*.wav*")):
                    try:
                        p.unlink()
                        removed += 1
                    except Exception:
                        pass
                try:
                    self._manifest.unlink(missing_ok=True)
                except Exception:
                    pass
        return removed

    def stop(self) -> None:
        self._stop.set()
        try:
            self._q.put_nowait(None)
        except Exception:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                self._q.task_done()
                break
            item_gen, samples, meta = item
            try:
                self._persist_and_evict(item_gen, samples, meta)
            except Exception as e:
                logger.warning(f"[EvalRingStore] Background write failed: {e}")
            finally:
                self._q.task_done()

    def _persist_and_evict(self, item_gen: int, samples: np.ndarray, meta: EvalSampleMeta) -> None:
        with self._lock:
            if not self._enabled or item_gen != self._generation:
                return
            max_items = self._max_items
            self.root_dir.mkdir(parents=True, exist_ok=True)
            wav_path = self.root_dir / meta.wav_file
            write_pcm16k_wav(wav_path, samples, 16000)

            entries = self.list_entries()
            entries.append(meta.to_dict())
            if len(entries) > max_items:
                evict = entries[:-max_items]
                entries = entries[-max_items:]
                for old in evict:
                    wf = old.get("wav_file", "")
                    if wf:
                        try:
                            (self.root_dir / wf).unlink(missing_ok=True)
                        except Exception:
                            pass

            tmp = self._manifest.with_suffix(".jsonl.tmp")
            tmp.write_text(
                "\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n",
                encoding="utf-8",
            )
            tmp.replace(self._manifest)

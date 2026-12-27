# coding: utf-8
"""Offline WAV replay benchmark against %LOCALAPPDATA%\\VoiceFlow\\eval_ring\\ samples."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import time
import wave

import numpy as np

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

from voiceflow.asr.engine import create_asr_engine
from voiceflow.config import SUPPORTED_ENGINES
from voiceflow.storage.eval_ring import DEFAULT_EVAL_DIR, EvalRingStore


def read_wav_f32(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        return arr


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay VoiceFlow eval_ring WAV samples against an ASR engine.")
    parser.add_argument("--engine", default="fun_asr_nano", choices=list(SUPPORTED_ENGINES))
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    store = EvalRingStore(args.dir, enabled=False)
    entries = store.list_entries()[-args.limit:]
    store.stop()
    if not entries:
        print(f"No evaluation samples found in {args.dir}")
        return

    print(f"Loading engine={args.engine} (gpu={args.gpu})...")
    eng = create_asr_engine(args.engine, use_gpu=args.gpu)
    processed = 0
    total_dur = 0.0
    total_ms = 0.0
    try:
        for i, e in enumerate(entries, 1):
            wav_path = args.dir / e["wav_file"]
            if not wav_path.is_file():
                continue
            pcm = read_wav_f32(wav_path)
            dur = len(pcm) / 16000.0
            t0 = time.perf_counter()
            out = eng.transcribe(pcm, context=e.get("context", ""))
            ms = (time.perf_counter() - t0) * 1000.0
            processed += 1
            total_dur += dur
            total_ms += ms
            print(f"[{i:02d}] {dur:4.1f}s | {ms:6.0f}ms | prev={e.get('asr_raw', '')!r} -> new={out!r}")
    finally:
        eng.close()

    if total_dur > 0:
        print(f"\nSummary: {processed} samples, audio={total_dur:.1f}s, infer={total_ms/1000:.2f}s, RTF={(total_ms/1000)/total_dur:.3f}")


if __name__ == "__main__":
    main()

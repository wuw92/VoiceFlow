# coding: utf-8
"""Zero-PyTorch, pure onnxruntime + NumPy inference engine for X-ASR Zipformer2 Transducer (zh-en + punctuation)."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Dict, List, Optional

import numpy as np
import onnxruntime as ort
import psutil

_CJK_SPACE_RE = re.compile(
    r"(?<=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])\s+|\s+(?=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])"
)
_ASCII_PUNCT_SPACE_RE = re.compile(r"\s+([.,!?;:])")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
# Match sherpa-onnx log-zero floor (-23.02585 = ln(1e-10)) so Zipformer2 never sees a high-energy 0.0 tail cliff
_ZIPFORMER_LOG_PAD = -23.02585
# Deterministic ultra-low ambient dither (~-80 dBFS) avoids exact 0.0 flat-cliff blank suppression at speech edges
_EDGE_RNG = np.random.default_rng(42)
_HEAD_SILENCE = (_EDGE_RNG.standard_normal(4000) * 1e-4).astype(np.float32)
_TAIL_SILENCE = (_EDGE_RNG.standard_normal(5600) * 1e-4).astype(np.float32)


class KaldiFbank80:
    """Exact pure-NumPy 80-dim Kaldi Povey Fbank (matching kaldi-native-fbank / sherpa-onnx defaults)."""

    def __init__(
        self,
        sr: int = 16000,
        num_bins: int = 80,
        low_freq: float = 20.0,
        high_freq: float = 7600.0,
    ):
        self.sr = sr
        self.num_bins = num_bins
        self.frame_len = 400      # 25 ms @ 16 kHz
        self.frame_shift = 160    # 10 ms @ 16 kHz
        self.n_fft = 512
        self.preemph = 0.97

        n = np.arange(self.frame_len, dtype=np.float64)
        self.window = np.power(
            0.5 - 0.5 * np.cos(2.0 * np.pi * n / (self.frame_len - 1)),
            0.85,
        ).astype(np.float32)

        mel_lo = 1127.0 * np.log(1.0 + low_freq / 700.0)
        mel_hi = 1127.0 * np.log(1.0 + high_freq / 700.0)
        mel_delta = (mel_hi - mel_lo) / (num_bins + 1)
        freqs = np.arange(self.n_fft // 2 + 1, dtype=np.float64) * (sr / self.n_fft)
        mels = 1127.0 * np.log(1.0 + freqs / 700.0)

        fb = np.zeros((len(freqs), num_bins), dtype=np.float32)
        for b in range(num_bins):
            left = mel_lo + b * mel_delta
            center = left + mel_delta
            right = center + mel_delta
            fb[:, b] = np.maximum(
                0.0,
                np.minimum((mels - left) / (center - left), (right - mels) / (right - center)),
            ).astype(np.float32)
        self.fb = fb

    def extract(self, samples: np.ndarray) -> np.ndarray:
        """Extract (T, 80) float32 log-mel frames with Kaldi snip_edges=False mirror padding."""
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        n = len(x)
        if n == 0:
            return np.zeros((0, self.num_bins), dtype=np.float32)
        num_frames = (n + self.frame_shift // 2) // self.frame_shift
        if num_frames <= 0:
            return np.zeros((0, self.num_bins), dtype=np.float32)

        starts = (
            np.arange(num_frames, dtype=np.int64) * self.frame_shift
            + (self.frame_shift // 2)
            - (self.frame_len // 2)
        )
        idx = starts[:, None] + np.arange(self.frame_len, dtype=np.int64)[None, :]
        if n == 1:
            idx.fill(0)
        else:
            while np.any((idx < 0) | (idx >= n)):
                idx = np.where(idx < 0, -idx - 1, idx)
                idx = np.where(idx >= n, 2 * n - 1 - idx, idx)

        frames = x[idx].copy()
        frames -= frames.mean(axis=1, keepdims=True)
        pe = np.empty_like(frames)
        pe[:, 0] = frames[:, 0] * (1.0 - self.preemph)
        pe[:, 1:] = frames[:, 1:] - self.preemph * frames[:, :-1]
        pe *= self.window[None, :]

        spec = np.fft.rfft(pe, n=self.n_fft, axis=1)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
        mel_e = np.dot(power, self.fb)
        return np.log(np.maximum(mel_e, np.finfo(np.float32).eps)).astype(np.float32)


def detokenize_x_asr_tokens(tokens: List[str]) -> str:
    """Join SentencePiece U+2581 tokens, removing redundant spaces around CJK chars/punctuation and before ASCII punct."""
    raw = "".join(tokens).replace("\u2581", " ").strip()
    if not raw:
        return ""
    cleaned = _CJK_SPACE_RE.sub("", raw)
    cleaned = _ASCII_PUNCT_SPACE_RE.sub(r"\1", cleaned)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def _pad_zipformer_features(feat: np.ndarray) -> np.ndarray:
    """Pad feature length T so T >= 23 and (T - 7) // 2 is divisible by 8 (Zipformer2 downsampling constraint)."""
    t_len = feat.shape[0]
    min_t = max(t_len, 23)
    after = (min_t - 7) // 2
    rem = after % 8
    new_t = ((after + (8 - rem)) * 2 + 7) if rem else (after * 2 + 7)
    if new_t < min_t:
        new_t += 16
    if new_t > t_len:
        feat = np.pad(feat, ((0, new_t - t_len), (0, 0)), mode="constant", constant_values=_ZIPFORMER_LOG_PAD)
    return np.ascontiguousarray(feat, dtype=np.float32)


class XAsrInference:
    """Pure ONNX Runtime CPU inference for X-ASR Zipformer2 Transducer (int8)."""

    def __init__(self, model_dir: Path, *, num_threads: Optional[int] = None):
        mdir = Path(model_dir)
        phys = psutil.cpu_count(logical=False) or 4
        threads = max(1, int(num_threads or min(4, phys)))

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")

        self._enc = ort.InferenceSession(
            str(mdir / "encoder-epoch-99-avg-1.int8.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        # Decoder and joiner run per-frame/per-token tiny matmuls; 1 thread avoids barrier overhead
        dec_opts = ort.SessionOptions()
        dec_opts.log_severity_level = 3
        dec_opts.intra_op_num_threads = 1
        dec_opts.inter_op_num_threads = 1
        dec_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._dec = ort.InferenceSession(
            str(mdir / "decoder-epoch-99-avg-1.onnx"),
            sess_options=dec_opts,
            providers=["CPUExecutionProvider"],
        )
        self._joi = ort.InferenceSession(
            str(mdir / "joiner-epoch-99-avg-1.int8.onnx"),
            sess_options=dec_opts,
            providers=["CPUExecutionProvider"],
        )

        self._enc_in_x = self._enc.get_inputs()[0].name
        self._enc_in_len = self._enc.get_inputs()[1].name
        self._enc_len_dtype = np.int64 if "int64" in self._enc.get_inputs()[1].type else np.int32

        self._dec_in = self._dec.get_inputs()[0].name
        self._dec_dtype = np.int64 if "int64" in self._dec.get_inputs()[0].type else np.int32
        self._ctx_size = int(self._dec.get_inputs()[0].shape[1])

        self._joi_in_enc = self._joi.get_inputs()[0].name
        self._joi_in_dec = self._joi.get_inputs()[1].name

        self._id2token: Dict[int, str] = {}
        with open(mdir / "tokens.txt", encoding="utf-8") as fp:
            for line in fp:
                parts = line.strip().split()
                if len(parts) == 2:
                    self._id2token[int(parts[1])] = parts[0]

        self._fbank = KaldiFbank80()
        # Pre-compute initial blank decoder state once
        self._init_dec_out = self._dec.run(
            None,
            {self._dec_in: np.zeros((1, self._ctx_size), dtype=self._dec_dtype)},
        )[0]

    def transcribe(self, samples: np.ndarray) -> str:
        if samples is None or len(samples) < 1600:
            return ""
        core = np.asarray(samples, dtype=np.float32).reshape(-1)
        # Gentle peak-safe gain for very quiet speech (e.g. low-gain RDP mic) already confirmed by Silero VAD
        rms = float(np.sqrt(np.mean(core * core)))
        peak = float(np.max(np.abs(core))) if core.size else 0.0
        if 0.001 <= rms < 0.012 and peak > 1e-4:
            gain = min(3.5, 0.025 / rms, 0.85 / peak)
            if gain > 1.05:
                core = core * gain
        # Pad 250ms head + 350ms tail with -80 dBFS ambient dither so Zipformer2 never suppresses boundary syllables
        wav = np.concatenate([_HEAD_SILENCE, core, _TAIL_SILENCE])
        feat = self._fbank.extract(wav)
        t_real = feat.shape[0]
        if t_real == 0:
            return ""
        x = _pad_zipformer_features(feat)[None]
        x_len = np.array([t_real], dtype=self._enc_len_dtype)
        enc_out, enc_out_len = self._enc.run(None, {self._enc_in_x: x, self._enc_in_len: x_len})
        num_frames = int(enc_out_len[0]) if enc_out_len is not None else int(enc_out.shape[1])

        hyp: List[int] = [0] * self._ctx_size
        dec_out = self._init_dec_out
        for k in range(num_frames):
            logits = self._joi.run(
                None,
                {self._joi_in_enc: enc_out[:, k, :], self._joi_in_dec: dec_out},
            )[0]
            tid = int(np.argmax(logits))
            if tid != 0:
                hyp.append(tid)
                dec_out = self._dec.run(
                    None,
                    {self._dec_in: np.array([hyp[-self._ctx_size:]], dtype=self._dec_dtype)},
                )[0]

        toks = [self._id2token[i] for i in hyp[self._ctx_size:] if i in self._id2token]
        return detokenize_x_asr_tokens(toks)

    def close(self) -> None:
        self._enc = None
        self._dec = None
        self._joi = None
        self._init_dec_out = None

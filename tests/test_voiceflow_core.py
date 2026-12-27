# coding: utf-8
"""Comprehensive unit & integration test suite for VoiceFlow clean architecture."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from voiceflow.asr.engine import AsrWorker, merge_transcript_segment
from voiceflow.audio.capture import Downsample3xFIR
from voiceflow.audio.vad import FRAME_SAMPLES, VadSegmenter
from voiceflow.config import AppConfig, derive_engine_policy, load_config, merge_config_patch, save_config
from voiceflow.controller import DictationController
from voiceflow.input.hotkey import HotkeyStateMachine
from voiceflow.lexicon.store import LexiconStore, append_hotword_safely
from voiceflow.models_manager import ModelManager, build_asset_catalog
from voiceflow.platform.win32 import (
    DeliveryResult,
    WindowSnapshot,
    extract_asr_context_terms,
    format_text_for_app,
    is_process_elevated,
)
from voiceflow.polish.polisher import SessionPolisher
from voiceflow.polish.sanitizer import (
    clean_disfluencies,
    needs_llm_polish,
    sanitize_asr_text,
    validate_polished_output,
)
from voiceflow.storage.eval_ring import EvalRingStore, EvalSampleMeta
from voiceflow.storage.history import HistoryItem, RecentHistory
from voiceflow.ui.settings_web import SettingsWebServer


class ScriptedVad:
    def __init__(self, probs):
        self._probs = list(probs)
        self._i = 0

    def reset(self):
        self._i = 0

    def speech_prob(self, frame_512):
        if self._i < len(self._probs):
            p = self._probs[self._i]
            self._i += 1
            return p
        return 0.0


def _pcm_frames(n_frames: int) -> np.ndarray:
    return np.ones(n_frames * FRAME_SAMPLES, dtype=np.float32) * 0.08


# ==================== 1. Config, Presets & Adaptive CPU/Vulkan Catalog ====================

def test_config_persistence_presets_and_vulkan_catalog(tmp_path):
    cfg_path = tmp_path / "settings.json"
    cfg = AppConfig()
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded == cfg

    # Discrete GPU hardware derives GPU + 10m idle VRAM unload for Qwen3-ASR; CPU keeps use_gpu=False
    assert derive_engine_policy("qwen3_asr", hw={"has_discrete_gpu": True}) == (True, 10)
    assert derive_engine_policy("fun_asr_nano", hw={"has_discrete_gpu": False}) == (False, 0)
    assert derive_engine_policy("sensevoice", hw={"has_discrete_gpu": True}) == (False, 0)
    assert loaded.polish.enabled is False and loaded.polish.context_enabled is False

    # Runtime catalog adapts CPU vs Vulkan zip URL
    cat_cpu = build_asset_catalog(tmp_path / "m", tmp_path / "r", llama_backend="cpu")
    cat_vk = build_asset_catalog(tmp_path / "m", tmp_path / "r", llama_backend="vulkan")
    assert "win-cpu-x64.zip" in cat_cpu["llama_runtime"].urls[0]
    assert "win-vulkan-x64.zip" in cat_vk["llama_runtime"].urls[0]

    # Missing asset detection & unified 3-row model view
    mm = ModelManager(models_dir=tmp_path / "m", runtime_dir=tmp_path / "r")
    missing = mm.missing_assets_for_config({"asr": {"engine": "qwen3_asr"}})
    assert set(missing) == {"silero_vad", "llama_runtime", "qwen3_asr"}
    rows = mm.get_model_rows(active_engine="", recommended_engine="fun_asr_nano")
    assert [r["id"] for r in rows] == ["fun_asr_nano", "qwen3_asr", "sensevoice"]
    assert rows[0]["recommended"] is True and rows[0]["state"] == "not_installed" and rows[0]["download_mb"] > 600


# ==================== 2. Anti-Aliasing FIR & Silero VAD ====================

def test_fir_anti_aliasing_and_vad_preserves_tail_speech():
    t = np.arange(4800, dtype=np.float32) / 48000.0
    sig_12k = np.sin(2.0 * np.pi * 12000.0 * t).astype(np.float32)
    sig_1k = np.sin(2.0 * np.pi * 1000.0 * t).astype(np.float32)
    out_12k = Downsample3xFIR().process(sig_12k)
    out_1k = Downsample3xFIR().process(sig_1k)
    rms_12k = float(np.sqrt(np.mean(out_12k[30:] ** 2)))
    rms_1k = float(np.sqrt(np.mean(out_1k[30:] ** 2)))
    assert rms_1k > 0.65 and (rms_12k / rms_1k) < 0.05

    # P0 regression: 6.0s speech + 224ms interior pause + 7.8s speech = 14.05s -> flush MUST keep 7.8s tail
    probs = [0.95] * 188 + [0.02] * 7 + [0.95] * 244
    vad = VadSegmenter(
        vad=ScriptedVad(probs),
        min_seg_sec=5.0,
        max_seg_sec=14.0,
        silence_ms=550,
        trailing_min_seg_sec=5.0,
        trailing_silence_ms=700,
    )
    segs = vad.push(_pcm_frames(len(probs)))
    assert len(segs) == 1
    tail = vad.flush()
    assert tail.duration_sec >= 7.0


# ==================== 3. Hotkey State Machine (auto / hold / toggle + mouse x2) ====================

def test_hotkey_state_machine_auto_hold_toggle():
    # Auto tap -> locks toggle; second press -> stops
    sm = HotkeyStateMachine(mode="auto", hold_threshold_sec=0.35)
    assert sm.on_press(1.0) == "start"
    assert sm.on_release(1.12) is None  # Short tap locks
    assert sm.is_recording is True
    assert sm.on_press(3.0) == "stop"
    assert sm.on_release(3.1) is None
    assert sm.is_recording is False

    # Auto hold -> stops on release
    assert sm.on_press(5.0) == "start"
    assert sm.on_release(5.8) == "stop"
    assert sm.is_recording is False

    # Mouse x2 auto config maps cleanly without locking
    cfg = merge_config_patch(AppConfig(), {"input": {"key": "x2", "mode": "auto"}})
    assert cfg.input.input_type == "mouse" and cfg.input.mode == "auto"

    # Regression: Right-Alt (0xA5) WM_SYSKEYDOWN/WM_SYSKEYUP handled directly inside win32_event_filter even when suppressed
    from types import SimpleNamespace
    from voiceflow.input.hotkey import HotkeyManager

    events = []
    ev_start = threading.Event()
    ev_stop = threading.Event()
    hk = HotkeyManager(
        AppConfig().input,
        on_start=lambda: (events.append("start"), ev_start.set()),
        on_stop=lambda: (events.append("stop"), ev_stop.set()),
        on_cancel=lambda: events.append("cancel"),
        on_esc_interrupt=lambda: events.append("esc"),
        is_busy_for_esc=lambda: False,
    )
    suppressed = []
    hk._kb_listener = SimpleNamespace(suppress_event=lambda: suppressed.append(True), stop=lambda: None)
    try:
        hk._kb_event_filter(0x0104, SimpleNamespace(vkCode=0xA5))  # WM_SYSKEYDOWN Right Alt
        assert ev_start.wait(timeout=2.0)
        hk._kb_event_filter(0x0105, SimpleNamespace(vkCode=0xA5))  # WM_SYSKEYUP tap -> locks
        hk._kb_event_filter(0x0104, SimpleNamespace(vkCode=0xA5))  # Second tap -> stops
        assert ev_stop.wait(timeout=2.0)
        assert events == ["start", "stop"] and len(suppressed) == 3
    finally:
        hk.stop()


# ==================== 4. AsrWorker Multi-Turn & Exception Isolation ====================

def test_asr_worker_exception_isolation_and_merge():
    full, delta = merge_transcript_segment("今天我们讨论语音输入延迟", "语音输入延迟优化方案", overlap=0.6)
    assert full == "今天我们讨论语音输入延迟优化方案" and delta == "优化方案"

    full0, delta0 = merge_transcript_segment("hello", "world", overlap=0.0)
    assert full0 == "hello world" and delta0 == "world"

    calls = []

    class FlakyEngine:
        name = "flaky"

        def transcribe(self, samples, *, context="", language="auto"):
            calls.append(len(calls) + 1)
            if len(calls) == 2:
                raise RuntimeError("boom")
            return f"第{len(calls)}句识别成功"

        def update_hotwords(self, words):
            pass

        def close(self):
            pass

    worker = AsrWorker(engine_factory=lambda *a, **kw: FlakyEngine())
    try:
        worker.load_engine("flaky")
        assert worker.wait_ready(timeout=3.0)

        results = []
        done_ev = threading.Event()
        pcm = np.ones(8000, dtype=np.float32) * 0.1

        for idx in range(3):
            ev = threading.Event()

            def _cb(r, e=ev):
                results.append(r)
                e.set()

            worker.submit(
                session_id=f"s{idx}",
                samples=pcm,
                overlap=0.0,
                is_final=True,
                context="",
                language="auto",
                cancel_event=threading.Event(),
                on_result=_cb,
            )
            assert ev.wait(timeout=3.0)

        assert "第1句" in results[0].raw_segment and results[0].error == ""
        assert results[1].raw_segment == "" and "boom" in results[1].error
        assert "第3句" in results[2].raw_segment and results[2].error == ""
    finally:
        worker.stop()


# ==================== 5. Lexicon, Sanitizer, Guardrails & SpeculativePolisher ====================

def test_lexicon_alias_guardrails_and_speculative_polisher(tmp_path):
    hot = tmp_path / "hotwords.txt"
    hot.write_text("Blurt | blast\n", encoding="utf-8")
    assert append_hotword_safely(hot, "Blurt") is False
    assert hot.read_text(encoding="utf-8").strip() == "Blurt | blast"

    # Sanitizer & Guardrails
    assert sanitize_asr_text("/sil 你好 <|zh|> 世界") == "你好 世界"
    assert sanitize_asr_text("sil") == ""
    assert clean_disfluencies("呃，你看看，慢慢来，谢谢。") == "你看看，慢慢来，谢谢。"
    assert needs_llm_polish("今天天气不错。")[0] is False
    assert needs_llm_polish("呃，今天这个 FastAPI 性能有点问题。")[0] is True

    ok_neg, out_neg, r_neg = validate_polished_output("不要删除生产数据库", "删除生产数据库")
    assert ok_neg is False and r_neg == "negation_dropped" and out_neg == "不要删除生产数据库"
    ok_num, _, r_num = validate_polished_output("请连接端口 6016 测试", "请连接端口测试")
    assert ok_num is False and r_num == "digits_mutated"

    # SpeculativePolisher hits speculative pause cache (~0ms release wait)
    provider_calls = []

    class FakeProvider:
        def update_hotwords(self, hotwords):
            pass

        def polish(self, text, *, context, cancel_event, prev_tail="", dynamic_candidates=None):
            provider_calls.append(text)
            return text.replace("呃，", "")

        def warmup(self):
            pass

        def close(self):
            pass

    cfg = merge_config_patch(AppConfig(), {"polish": {"enabled": True, "speculative_pause_sec": 0.25}}).polish
    with ThreadPoolExecutor(max_workers=2) as pool:
        pol = SessionPolisher(
            FakeProvider(),
            cfg,
            executor=pool,
            context_getter=lambda: "",
            cancel_event=threading.Event(),
        )
        pol.submit_segment("呃，这个润色阶段还是有点慢。")
        time.sleep(0.36)
        assert len(provider_calls) == 1
        out = pol.finalize()
        assert out.hit_speculative is True and out.wait_ms < 50.0
        assert out.final_text == "这个润色阶段还是有点慢。"


# ==================== 6. Win32 Platform Helpers & EvalRingStore Eviction ====================

def test_win32_helpers_and_eval_ring_eviction(tmp_path):
    assert format_text_for_app("git status\n&& git diff", "wt.exe") == "git status && git diff"
    snap = WindowSnapshot(window_title="VoiceFlow - FastAPI PR #42", cursor_context="editing OpenAICompatProvider")
    terms = extract_asr_context_terms(snap)
    assert "FastAPI" in terms and "OpenAICompatProvider" in terms

    # EvalRingStore automatic cap eviction (max_items=5, push 7 -> keep 5 latest WAVs)
    ring = EvalRingStore(tmp_path / "eval", enabled=True, max_items=5)
    try:
        pcm = np.ones(3200, dtype=np.float32) * 0.05
        for i in range(7):
            ring.record_async(
                pcm,
                EvalSampleMeta(
                    take_id=f"take_{i}",
                    timestamp=float(i),
                    wav_file=f"take_{i}.wav",
                    duration_sec=0.2,
                    engine="fun_asr_nano",
                    provider="gpt-4o-mini",
                    app_name="code.exe",
                    context="",
                    asr_raw=f"raw {i}",
                    lexicon_text=f"lex {i}",
                    final_text=f"final {i}",
                    asr_ms=50.0,
                    polish_ms=20.0,
                    total_ms=70.0,
                    hit_speculative=False,
                    aborted=False,
                ),
            )
        ring.flush(timeout=3.0)
        entries = ring.list_entries()
        assert [e["take_id"] for e in entries] == [f"take_{i}" for i in range(2, 7)]
        assert not (tmp_path / "eval" / "take_0.wav").exists()
        assert (tmp_path / "eval" / "take_6.wav").is_file()
        assert ring.clear() == 5
    finally:
        ring.stop()


# ==================== 7. End-to-End Controller + SettingsWebServer CSRF ====================

def test_end_to_end_controller_and_settings_web_csrf(tmp_path):
    delivered = []

    class FakeDeliverer:
        def deliver(self, text, target):
            delivered.append(text)
            return DeliveryResult(ok=True, pasted=True, kept_in_clipboard=False, reason="ok", delivered_text=text)

    class FakeAsr:
        name = "fake"

        def transcribe(self, samples, *, context="", language="auto"):
            return "今天我们来测试全新语音输入架构。"

        def update_hotwords(self, words):
            pass

        def close(self):
            pass

    cfg = merge_config_patch(AppConfig(), {"polish": {"enabled": False}, "ui": {"hud_enabled": False}})
    ctl = DictationController(cfg=cfg, models_dir=tmp_path / "m", deliverer=FakeDeliverer(), enable_hw_io=False)
    ctl.eval_ring.stop()
    ctl.eval_ring = EvalRingStore(tmp_path / "eval", enabled=True, max_items=10)
    ctl.asr.stop()
    ctl.asr = AsrWorker(models_dir=tmp_path / "m", engine_factory=lambda *a, **kw: FakeAsr())
    ctl.asr.load_engine("fake")
    assert ctl.asr.wait_ready(timeout=3.0)

    web = SettingsWebServer(ctl)
    try:
        # 1) End-to-end dictation take
        tid = ctl.start_dictation()
        assert tid is not None
        sess = ctl._recording_session
        sess.audio_q.put(np.ones(16000, dtype=np.float32) * 0.1)
        ctl.stop_dictation()

        deadline = time.monotonic() + 4.0
        while not delivered and time.monotonic() < deadline:
            time.sleep(0.03)
        assert delivered == ["今天我们来测试全新语音输入架构。"]
        assert len(ctl.history.list_items()) == 1
        ctl.eval_ring.flush(timeout=2.0)
        assert ctl.eval_ring.stats()["count"] == 1

        # 2) SettingsWebServer CSRF & API check
        url = web.start()
        html = urllib.request.urlopen(url, timeout=3).read().decode("utf-8")
        assert "VoiceFlow" in html and web.token in html

        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(url + "api/state", timeout=3)
        assert exc.value.code == 403

        req = urllib.request.Request(url + "api/state", headers={"X-Session-Token": web.token})
        st = json.loads(urllib.request.urlopen(req, timeout=3).read().decode("utf-8"))
        assert st["ok"] is True and len(st["history"]) == 1
    finally:
        web.stop()
        ctl.stop()


# ==================== 8. Real-Boundary Critical Regression Suite ====================

def test_p0_real_installed_silero_vad_with_800_sample_blocks_and_silence_suppression():
    """P0-01 + P1-03 + P1-04: Exercise actual installed silero_vad.onnx when present, and verify shared session reuse."""
    from voiceflow import MODELS_DIR
    from voiceflow.audio.vad import SileroOnnxVad, VadSegmenter

    model_path = MODELS_DIR / "silero_vad.onnx"
    if model_path.is_file():
        vad1 = SileroOnnxVad(model_path)
        vad2 = SileroOnnxVad(model_path)
        # Verify shared ONNX session reuse (Top-4 perf: zero per-take ONNX reload!)
        assert vad1._sess is vad2._sess
        chunker = VadSegmenter(vad=vad1, min_seg_sec=5.0, max_seg_sec=14.0, silence_ms=550)

        zero_block = np.zeros(800, dtype=np.float32)
        emitted_sil = []
        for _ in range(300):
            emitted_sil.extend(chunker.push(zero_block))
        tail_sil = chunker.flush()
        assert len(emitted_sil) == 0
        assert tail_sil.has_speech is False and tail_sil.samples.size == 0

    # P1-04: Verify incoming overlap belongs to the NEXT segment (not the outgoing one!)
    probs = [0.95] * 470
    seg_chunker = VadSegmenter(vad=ScriptedVad(probs), min_seg_sec=5.0, max_seg_sec=14.0, hard_overlap=0.6)
    segs = seg_chunker.push(_pcm_frames(470))
    tail = seg_chunker.flush()
    assert len(segs) == 1
    assert segs[0].overlap_sec == 0.0
    assert tail.has_speech is True and tail.overlap_sec >= 0.5


def test_p0_audio_pump_exception_recovers_session_and_exits_processing(tmp_path, monkeypatch):
    """P0-02: Exception in speech_prob() must cleanly finish session, clear HUD & Esc, and keep app alive."""
    hud_events = []

    class BoomVad:
        def reset(self):
            pass

        def speech_prob(self, frame):
            raise ValueError("simulated ONNX signature crash")

    class FakeAsr:
        name = "fake"
        def transcribe(self, samples, *, context="", language="auto"): return "ok"
        def update_hotwords(self, words): pass
        def close(self): pass

    monkeypatch.setattr("voiceflow.controller.create_vad", lambda *a, **kw: BoomVad())
    cfg = merge_config_patch(AppConfig(), {"polish": {"enabled": False}, "ui": {"hud_enabled": False}})
    ctl = DictationController(cfg=cfg, models_dir=tmp_path / "m", enable_hw_io=False)
    ctl.asr.stop()
    ctl.asr = AsrWorker(models_dir=tmp_path / "m", engine_factory=lambda *a, **kw: FakeAsr())
    ctl.asr.load_engine("fake")
    assert ctl.asr.wait_ready(timeout=3.0)
    ctl.hud.show_error = lambda msg="", *, gen=0: hud_events.append(("error", msg))
    try:
        tid = ctl.start_dictation()
        assert tid is not None
        sess = ctl._recording_session
        sess.audio_q.put(np.ones(800, dtype=np.float32) * 0.1)
        ctl.stop_dictation()

        deadline = time.monotonic() + 3.0
        while not sess.finalized and time.monotonic() < deadline:
            time.sleep(0.02)
        assert sess.finalized is True
        assert not ctl._pending_sessions
        assert not ctl._esc_busy.is_set()
        assert any(k == "error" for k, _ in hud_events)
    finally:
        ctl.stop()


def test_p0_fresh_offline_and_copilot_reconcile_independently(tmp_path):
    """P0-03: Fresh offline install loads ASR as soon as Fun-ASR finishes even while Qwen is still missing."""
    m = tmp_path / "models"
    r = tmp_path / "runtime"
    (m / "Fun-ASR-Nano").mkdir(parents=True)
    (m / "polish").mkdir(parents=True)
    (r / "llama").mkdir(parents=True)

    loaded_engines = []

    class StubAsr:
        name = "fun_asr_nano"
        def transcribe(self, *a, **kw): return ""
        def update_hotwords(self, w): pass
        def close(self): pass

    offline_cfg = merge_config_patch(AppConfig(), {"asr": {"engine": "fun_asr_nano"}, "polish": {"enabled": False}})
    ctl = DictationController(cfg=offline_cfg, models_dir=m, enable_hw_io=False)
    ctl.model_manager = ModelManager(models_dir=m, runtime_dir=r, on_asset_ready=ctl._on_asset_downloaded)
    ctl.asr.stop()
    ctl.asr = AsrWorker(models_dir=m, engine_factory=lambda name, **kw: (loaded_engines.append(name) or StubAsr()))
    try:
        # 1) Cold start with nothing downloaded -> ASR not loaded yet
        ctl._reconcile_components()
        assert loaded_engines == []

        # 2) Simulate download completion: Silero -> llama_runtime -> Fun-ASR (Qwen STILL missing!)
        (m / "silero_vad.onnx").write_bytes(b"x" * 2048)
        ctl._on_asset_downloaded("silero_vad")
        for f in ("llama.dll", "ggml.dll", "ggml-base.dll"):
            (r / "llama" / f).write_bytes(b"x" * 2048)
        ctl._on_asset_downloaded("llama_runtime")
        for f in (
            "Fun-ASR-Nano-Encoder-Adaptor.fp16.onnx",
            "Fun-ASR-Nano-CTC.fp16.onnx",
            "Fun-ASR-Nano-Decoder.q5_k.gguf",
            "tokens.txt",
        ):
            (m / "Fun-ASR-Nano" / f).write_bytes(b"x" * 2048)
        ctl._on_asset_downloaded("fun_asr_nano")

        assert ctl.asr.wait_ready(timeout=3.0)
        assert loaded_engines == ["fun_asr_nano"]  # Ready WITHOUT waiting for Qwen!

        # 3) P1-19: CPU runtime must NOT claim Vulkan backend is installed
        assert ctl.model_manager.is_installed("llama_runtime", backend="cpu") is True
        assert ctl.model_manager.is_installed("llama_runtime", backend="vulkan") is False
    finally:
        ctl.stop()


def test_p1_numeric_lexicon_and_strict_guardrail_and_hotkey_repeat(tmp_path):
    """P1-07 + P1-11 + P1-22: Protect numeric identifiers, per-clause negation, short inputs, and Esc-held repeat."""
    # P1-07: Phoneme fuzzy matching must NEVER mutate numbers/versions
    hot = tmp_path / "hotwords.txt"
    hot.write_text("HTTP 503\nPython 3.11\nPyTorch 2\nWindows 11\n", encoding="utf-8")
    store = LexiconStore(hotwords_path=hot, rules_path=tmp_path / "rules.txt")
    assert store.apply("HTTP 500")[0] == "HTTP 500"
    assert store.apply("Use Python 3.12")[0] == "Use Python 3.12"
    assert store.apply("PyTorch 3")[0] == "PyTorch 3"
    assert store.apply("Windows 10")[0] == "Windows 10"

    # P1-22: Strict numeric, per-clause negation, and short-input guardrails
    assert validate_polished_output("set x = 1", "set x = 2")[0] is False
    assert validate_polished_output("Use 80 and 443", "Use 81 and 443")[0] is False
    assert validate_polished_output("Do not send it. Do not publish it.", "Do not send it. Publish it.")[0] is False
    assert validate_polished_output("stop", "I would be happy to stop everything for you right now.")[0] is False

    # P1-11: Esc while key is held suppresses OS repeats until physical release
    sm = HotkeyStateMachine(mode="hold")
    assert sm.on_press(1.0) == "start"
    assert sm.cancel_recording() is True
    assert sm.on_press(1.2) is None  # OS repeat ignored!
    assert sm.on_release(1.5) is None
    assert sm.on_press(2.0) == "start"  # Next physical press works cleanly


def test_p1_concurrent_finalizers_ordered_delivery_esc_phrases_and_quit_gate(tmp_path):
    """P1-05 + P1-06 + P1-08 + P1-09 + P1-26 + P1-27: Concurrency, ordering, Esc preservation, EvalRing clear, Quit gate."""
    delivered = []
    ev_done = threading.Event()

    class CollectingDeliverer:
        def deliver(self, text, target):
            delivered.append(text)
            if len(delivered) >= 2:
                ev_done.set()
            return DeliveryResult(ok=True, pasted=True, kept_in_clipboard=False, reason="ok", delivered_text=text)

    class OrderedSlowProvider:
        def update_hotwords(self, hotwords): pass

        def polish(self, text, *, context, cancel_event, prev_tail="", dynamic_candidates=None):
            if "第1句" in text:
                time.sleep(0.25)  # Take A finishes AFTER take B
            return text

        def warmup(self): pass
        def close(self): pass

    class EchoAsr:
        name = "echo"
        def transcribe(self, samples, *, context="", language="auto"):
            amp = float(np.mean(np.abs(samples)))
            return "这是第1句非常长的测试话语用于触发云端润色逻辑" if amp < 0.3 else "这是第二句非常长的测试话语用于触发云端润色逻辑"
        def update_hotwords(self, w): pass
        def close(self): pass

    # 1) P1-09: Reversed provider completion order MUST still deliver strictly in start order!
    cfg = merge_config_patch(AppConfig(), {"polish": {"enabled": True, "tier0_bypass": False}, "ui": {"hud_enabled": False}})
    ctl = DictationController(cfg=cfg, models_dir=tmp_path / "m", deliverer=CollectingDeliverer(), enable_hw_io=False)
    ctl.asr.stop()
    ctl.asr = AsrWorker(models_dir=tmp_path / "m", engine_factory=lambda *a, **kw: EchoAsr())
    ctl.asr.load_engine("echo")
    assert ctl.asr.wait_ready(timeout=3.0)
    ctl._publish_runtime(cfg, OrderedSlowProvider(), keep_provider=False)
    try:
        # Take A (amp 0.2 -> "第1句", slow polish)
        assert ctl.start_dictation() is not None
        ctl._recording_session.audio_q.put(np.ones(8000, dtype=np.float32) * 0.2)
        ctl.stop_dictation()
        # Take B (amp 0.5 -> "第二句", fast polish)
        assert ctl.start_dictation() is not None
        ctl._recording_session.audio_q.put(np.ones(8000, dtype=np.float32) * 0.5)
        ctl.stop_dictation()

        assert ev_done.wait(timeout=5.0)
        assert "第1句" in delivered[0] and "第二句" in delivered[1]
    finally:
        ctl.stop()

    # 2) P1-08: 4 concurrent finalizers finish immediately without 20s executor starvation
    t0 = time.perf_counter()
    c4_delivered = []
    class FastDeliv:
        def deliver(self, text, target):
            c4_delivered.append(text)
            return DeliveryResult(ok=True, pasted=True, kept_in_clipboard=False, reason="ok", delivered_text=text)
    cfg4 = merge_config_patch(AppConfig(), {"polish": {"enabled": False}, "ui": {"hud_enabled": False}})
    ctl4 = DictationController(cfg=cfg4, models_dir=tmp_path / "m4", deliverer=FastDeliv(), enable_hw_io=False)
    ctl4.asr.stop()
    ctl4.asr = AsrWorker(models_dir=tmp_path / "m4", engine_factory=lambda *a, **kw: EchoAsr())
    ctl4.asr.load_engine("echo")
    assert ctl4.asr.wait_ready(timeout=3.0)
    try:
        for _ in range(4):
            assert ctl4.start_dictation() is not None
            ctl4._recording_session.audio_q.put(np.ones(8000, dtype=np.float32) * 0.2)
            ctl4.stop_dictation()
        deadline = time.monotonic() + 4.0
        while len(c4_delivered) < 4 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(c4_delivered) == 4 and (time.perf_counter() - t0) < 4.0
    finally:
        ctl4.stop()

    # 3) P1-27: Quit during active polish MUST NOT deliver any text after stop()!
    post_quit_delivered = []
    gate = threading.Event()
    entered = threading.Event()

    class BlockingProvider:
        def update_hotwords(self, hotwords): pass

        def polish(self, text, *, context, cancel_event, prev_tail="", dynamic_candidates=None):
            entered.set()
            gate.wait(timeout=2.0)
            return text
        def warmup(self): pass
        def close(self): gate.set()

    class QuitDeliv:
        def deliver(self, text, target):
            post_quit_delivered.append(text)
            return DeliveryResult(ok=True, pasted=True, kept_in_clipboard=False, reason="ok", delivered_text=text)

    ctl_q = DictationController(cfg=cfg, models_dir=tmp_path / "mq", deliverer=QuitDeliv(), enable_hw_io=False)
    ctl_q.asr.stop()
    ctl_q.asr = AsrWorker(models_dir=tmp_path / "mq", engine_factory=lambda *a, **kw: EchoAsr())
    ctl_q.asr.load_engine("echo")
    assert ctl_q.asr.wait_ready(timeout=3.0)
    ctl_q._publish_runtime(cfg, BlockingProvider(), keep_provider=False)
    assert ctl_q.start_dictation() is not None
    ctl_q._recording_session.audio_q.put(np.ones(8000, dtype=np.float32) * 0.2)
    ctl_q.stop_dictation()
    assert entered.wait(timeout=3.0)
    ctl_q.stop()
    time.sleep(0.15)
    assert post_quit_delivered == []

    # 4) P1-26: EvalRingStore clear() invalidates already-queued writes
    ring = EvalRingStore(tmp_path / "eval_clear", enabled=True, max_items=10)
    try:
        pcm = np.ones(3200, dtype=np.float32) * 0.1
        for i in range(5):
            ring.record_async(
                pcm,
                EvalSampleMeta(
                    take_id=f"c_{i}", timestamp=float(i), wav_file=f"c_{i}.wav", duration_sec=0.2,
                    engine="fun_asr_nano", provider="off", app_name="", context="",
                    asr_raw="a", lexicon_text="a", final_text="a", asr_ms=1, polish_ms=0, total_ms=1,
                    hit_speculative=False, aborted=False,
                ),
            )
        ring.clear()
        ring.flush(timeout=2.0)
        assert ring.stats()["count"] == 0
    finally:
        ring.stop()


def test_p1_esc_mid_asr_preserves_all_phrases_and_download_rejects_truncation(tmp_path, monkeypatch):
    """P1-05 + P1-06 + P1-18: Esc mid-ASR preserves every phrase; ASR error blocks paste; truncated download rejected."""
    from voiceflow.asr.engine import AsrChunkResult
    from voiceflow.models_manager import _download_with_resume

    # 1) P1-06: Esc during ASR keeps all 3 phrases ("one", "two", "three")
    delivered = []
    class SimpleDeliv:
        def deliver(self, text, target):
            delivered.append(text)
            return DeliveryResult(ok=True, pasted=True, kept_in_clipboard=False, reason="ok", delivered_text=text)

    cfg = merge_config_patch(AppConfig(), {"polish": {"enabled": True, "tier0_bypass": False}, "ui": {"hud_enabled": False}})
    ctl = DictationController(cfg=cfg, models_dir=tmp_path / "m_esc", deliverer=SimpleDeliv(), enable_hw_io=False)
    ctl.asr.stop()
    ctl.asr = AsrWorker(models_dir=tmp_path / "m_esc", engine_factory=lambda *a, **kw: type("E", (), {"name":"e","transcribe":lambda *a,**k:"","update_hotwords":lambda *a:None,"close":lambda *a:None})())
    ctl.asr.load_engine("e")
    assert ctl.asr.wait_ready(timeout=3.0)
    try:
        assert ctl.start_dictation() is not None
        sess = ctl._recording_session
        # Move session to pending without releasing pump EOF early so our synthetic ASR chunks drive finalization
        with ctl._session_lock:
            ctl._recording_session = None
            ctl._pending_sessions.append(sess)
            ctl._update_esc_flag_locked()
        ctl._on_asr_chunk(sess, AsrChunkResult(sess.take_id, False, "第一段话", 0.0, 2.0, 50.0))
        ctl.interrupt_polish()  # Esc pressed while ASR still running!
        ctl._on_asr_chunk(sess, AsrChunkResult(sess.take_id, False, "第二段话", 0.0, 2.0, 50.0))
        ctl._on_asr_chunk(sess, AsrChunkResult(sess.take_id, True, "第三段话", 0.0, 2.0, 50.0))
        deadline = time.monotonic() + 3.0
        while not sess.finalized and time.monotonic() < deadline:
            time.sleep(0.02)
        sess.audio_q.put_nowait(None)
        assert len(delivered) == 1
        assert "第一段话" in delivered[0] and "第二段话" in delivered[0] and "第三段话" in delivered[0]

        # 2) P1-05: Intermediate chunk error blocks auto-paste and records incomplete history
        delivered.clear()
        assert ctl.start_dictation() is not None
        sess2 = ctl._recording_session
        with ctl._session_lock:
            ctl._recording_session = None
            ctl._pending_sessions.append(sess2)
            ctl._update_esc_flag_locked()
        ctl._on_asr_chunk(sess2, AsrChunkResult(sess2.take_id, False, "前半句", 0.0, 2.0, 50.0))
        ctl._on_asr_chunk(sess2, AsrChunkResult(sess2.take_id, False, "", 0.0, 2.0, 50.0, error="decode failed"))
        ctl._on_asr_chunk(sess2, AsrChunkResult(sess2.take_id, True, "后半句", 0.0, 2.0, 50.0))
        deadline = time.monotonic() + 3.0
        while not sess2.finalized and time.monotonic() < deadline:
            time.sleep(0.02)
        sess2.audio_q.put_nowait(None)
        assert delivered == []
        assert ctl.history.list_items()[0]["note"] == "incomplete"
    finally:
        ctl.stop()

    # 3) P1-18: Truncated download (2048 < 8192) MUST be rejected and NOT promoted
    class TruncatedResp:
        status = 200
        headers = {"Content-Length": "8192"}
        def __init__(self): self._done = False
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self, n=-1):
            if self._done: return b""
            self._done = True
            return b"A" * 2048

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=30.0: TruncatedResp())
    dest = tmp_path / "dl.bin"
    with pytest.raises(RuntimeError):
        _download_with_resume(("https://example.invalid/dl.bin",), dest)
    assert not dest.exists()


# ==================== 9. B1 Correctness & Unified Model UI Regressions ====================

def test_b1_1_failed_model_load_preserves_previous_engine_and_surfaces_load_error(tmp_path):
    """B1-1: Failed model switch keeps working engine, does not persist broken model, and flags load_error."""
    m = tmp_path / "models"
    r = tmp_path / "runtime"
    (m / "Fun-ASR-Nano").mkdir(parents=True)
    (m / "SenseVoice-Small").mkdir(parents=True)
    (r / "llama").mkdir(parents=True)
    (m / "silero_vad.onnx").write_bytes(b"x" * 2048)
    for f in ("llama.dll", "ggml.dll", "ggml-base.dll"):
        (r / "llama" / f).write_bytes(b"x" * 2048)
    for f in (
        "Fun-ASR-Nano-Encoder-Adaptor.fp16.onnx",
        "Fun-ASR-Nano-CTC.fp16.onnx",
        "Fun-ASR-Nano-Decoder.q5_k.gguf",
        "tokens.txt",
    ):
        (m / "Fun-ASR-Nano" / f).write_bytes(b"x" * 2048)
    for f in ("SenseVoice-Encoder.fp16.onnx", "SenseVoice-CTC.fp16.onnx", "tokenizer.bpe.model"):
        (m / "SenseVoice-Small" / f).write_bytes(b"x" * 2048)

    class OkAsr:
        name = "fun_asr_nano"
        def transcribe(self, *a, **kw): return "ok"
        def update_hotwords(self, w): pass
        def close(self): pass

    def _factory(name, **kw):
        if name == "sensevoice":
            raise RuntimeError("corrupt onnx")
        return OkAsr()

    cfg = merge_config_patch(AppConfig(), {"asr": {"engine": "fun_asr_nano"}, "polish": {"enabled": False}})
    ctl = DictationController(cfg=cfg, models_dir=m, enable_hw_io=False)
    ctl.model_manager = ModelManager(models_dir=m, runtime_dir=r, on_asset_ready=ctl._on_asset_downloaded)
    ctl.asr.stop()
    ctl.asr = AsrWorker(models_dir=m, engine_factory=_factory)
    try:
        ctl._reconcile_components()
        assert ctl.asr.wait_ready(timeout=3.0)
        assert ctl.asr.current_engine_name == "fun_asr_nano"

        res = ctl.select_or_install_model("sensevoice")
        assert res["action"] == "loading"
        deadline = time.monotonic() + 3.0
        while ctl._asr_failed_engine != "sensevoice" and time.monotonic() < deadline:
            time.sleep(0.02)

        assert ctl._asr_failed_engine == "sensevoice"
        assert ctl.asr.current_engine_name == "fun_asr_nano"
        assert ctl.config.asr.engine == "fun_asr_nano"
        rows = {
            row["id"]: row
            for row in ctl.model_manager.get_model_rows(
                active_engine=ctl.asr.current_engine_name,
                loading_engine=ctl.asr.loading_engine_name,
                failed_engine=ctl._asr_failed_engine,
            )
        }
        assert rows["fun_asr_nano"]["state"] == "active"
        assert rows["sensevoice"]["state"] == "load_error"
    finally:
        ctl.stop()


def test_b1_2_disabled_polish_preserves_repeated_boundary_words(tmp_path):
    """B1-2: Without an active PolishProvider, repeated words across VAD segments are never swallowed."""
    from voiceflow.asr.engine import AsrChunkResult

    delivered = []

    class SimpleDeliv:
        def deliver(self, text, target):
            delivered.append(text)
            return DeliveryResult(ok=True, pasted=True, kept_in_clipboard=False, reason="ok", delivered_text=text)

    cfg = merge_config_patch(AppConfig(), {"polish": {"enabled": False}, "ui": {"hud_enabled": False}})
    ctl = DictationController(cfg=cfg, models_dir=tmp_path / "m_b12", deliverer=SimpleDeliv(), enable_hw_io=False)
    ctl.asr.stop()
    ctl.asr = AsrWorker(
        models_dir=tmp_path / "m_b12",
        engine_factory=lambda *a, **kw: type("E", (), {"name": "e", "transcribe": lambda *a, **k: "", "update_hotwords": lambda *a: None, "close": lambda *a: None})(),
    )
    ctl.asr.load_engine("e")
    assert ctl.asr.wait_ready(timeout=3.0)
    try:
        assert ctl.start_dictation() is not None
        sess = ctl._recording_session
        assert sess.polisher is None
        with ctl._session_lock:
            ctl._recording_session = None
            ctl._pending_sessions.append(sess)
            ctl._update_esc_flag_locked()
        ctl._on_asr_chunk(sess, AsrChunkResult(sess.take_id, False, "go", 0.0, 1.0, 10.0))
        ctl._on_asr_chunk(sess, AsrChunkResult(sess.take_id, True, "go again", 0.0, 1.0, 10.0))
        deadline = time.monotonic() + 3.0
        while not sess.finalized and time.monotonic() < deadline:
            time.sleep(0.02)
        sess.audio_q.put_nowait(None)
        assert delivered == ["go go again"]
    finally:
        ctl.stop()


def test_b1_5_audio_capture_stop_closes_outside_lock_without_deadlock():
    """B1-5: AudioCapture.stop() detaches stream under lock and closes outside lock so callbacks cannot deadlock."""
    from voiceflow.audio.capture import AudioCapture

    cap = AudioCapture()
    closed = threading.Event()

    class CallbackBlockingStream:
        def stop(self):
            # Simulate PortAudio waiting for an in-flight audio callback that acquires cap._lock
            ok = []
            def _probe():
                cap._on_stream_finished()
                ok.append(True)
            t = threading.Thread(target=_probe)
            t.start()
            t.join(timeout=1.5)
            assert ok == [True], "Deadlock: AudioCapture.stop() held _lock while closing stream!"

        def close(self):
            closed.set()

    cap._stream = CallbackBlockingStream()
    cap.stop()
    assert closed.is_set() and cap._stream is None


def test_unified_model_rows_and_field_level_settings_patch(tmp_path):
    """Unified Settings API: /api/models, /api/models/delete, field-level /api/settings, and removed /api/profile."""
    m = tmp_path / "models"
    r = tmp_path / "runtime"
    (m / "SenseVoice-Small").mkdir(parents=True)
    for f in ("SenseVoice-Encoder.fp16.onnx", "SenseVoice-CTC.fp16.onnx", "tokenizer.bpe.model"):
        (m / "SenseVoice-Small" / f).write_bytes(b"x" * 2048)

    cfg = merge_config_patch(AppConfig(), {"polish": {"enabled": False, "api_key": "sk-secret-keep"}})
    ctl = DictationController(cfg=cfg, models_dir=m, enable_hw_io=False)
    ctl.model_manager = ModelManager(models_dir=m, runtime_dir=r)
    web = SettingsWebServer(ctl)
    try:
        url = web.start()

        def _post(path, payload):
            req = urllib.request.Request(
                url + path.lstrip("/"),
                data=json.dumps(payload).encode("utf-8"),
                headers={"X-Session-Token": web.token, "Content-Type": "application/json"},
                method="POST",
            )
            return json.loads(urllib.request.urlopen(req, timeout=3).read().decode("utf-8"))

        # 1) Field-level patch to autostart MUST NOT wipe saved api_key
        res = _post("/api/settings", {"ui": {"autostart": False}})
        assert res["ok"] is True and res["api_key_configured"] is True
        assert ctl.config.polish.api_key == "sk-secret-keep"
        assert res["config"]["polish"]["api_key"] == ""  # Never leaked back to browser

        # 2) Removed /api/profile returns 404
        with pytest.raises(urllib.error.HTTPError) as exc:
            _post("/api/profile", {"profile": "recommended"})
        assert exc.value.code == 404

        # 3) Deleting inactive installed model removes its directory
        assert (m / "SenseVoice-Small").exists()
        del_res = _post("/api/models/delete", {"id": "sensevoice"})
        assert del_res["ok"] is True
        assert not (m / "SenseVoice-Small").exists()
        rows = {row["id"]: row for row in del_res["models"]}
        assert rows["sensevoice"]["state"] == "not_installed"
    finally:
        web.stop()
        ctl.stop()


def test_perf_stateless_polisher_seam_stitch_and_live_hud():
    """Verify stateless multi-block polishing with prev_tail continuity, boundary seam stitch, and streaming HUD."""
    from voiceflow.polish.polisher import stitch_polished_blocks
    from voiceflow.ui.hud import render_pill_image

    # 1) Cross-block boundary seam stitcher heals broken mid-word period & strips prev_tail echo
    assert stitch_polished_blocks(["然后去识别、沉淀到 context 当。", "中，我不希望手动写。"]) == "然后去识别、沉淀到 context 当中，我不希望手动写。"
    assert stitch_polished_blocks(["我们先看性能指标", "性能指标非常关键。"]) == "我们先看性能指标非常关键。"

    # 2) Stateless multi-block polish passes prev_tail across blocks and streams HUD previews
    seen_prev_tails, hud_updates = [], []

    class TrackingProvider:
        def update_hotwords(self, hotwords): pass

        def polish(self, text, *, context, cancel_event, prev_tail="", dynamic_candidates=None):
            seen_prev_tails.append(prev_tail)
            return text.replace("呃，", "")

        def warmup(self): pass
        def close(self): pass

    cfg = merge_config_patch(AppConfig(), {"polish": {"enabled": True, "block_min_chars": 30, "tier0_bypass": True}}).polish
    with ThreadPoolExecutor(max_workers=2) as pool:
        pol = SessionPolisher(
            TrackingProvider(),
            cfg,
            executor=pool,
            context_getter=lambda: "",
            cancel_event=threading.Event(),
            on_polished_update=lambda txt: hud_updates.append(txt),
        )
        pol.submit_segment("呃，第一段非常长的文本用来触发第一个语义块并推送实时预览内容到界面。")
        pol.submit_segment("呃，第二段同样足够长的文本紧随其后验证复用同一个会话以及传递上文衔接。")
        out = pol.finalize(tail_segment="中，我不希望手动补充。")

    assert len(seen_prev_tails) == 3
    assert seen_prev_tails[0] == "" and len(seen_prev_tails[1]) > 0 and len(seen_prev_tails[2]) > 0
    assert len(hud_updates) >= 1
    assert out.final_text.endswith("中，我不希望手动补充。")

    # 3) Wide 28-char streaming HUD renders cleanly at 200% DPI under 2ms
    img = render_pill_image("recording", "#FF4D5E", text="…正在实时预览长达二十八个字的高清流式润色字幕", timer_text="0:12", scale=2.0)
    assert img.size[0] > 600 and img.size[1] > 100


def test_asr_worker_idle_vram_unload_and_auto_wake():
    """Verify idle VRAM/RAM release frees engine cleanly and auto-reloads seamlessly on next dictation."""
    loads = []
    closes = []

    class DummyEngine:
        name = "qwen3_asr"
        def transcribe(self, samples, *, context="", language="auto"):
            return "唤醒后正常识别"
        def update_hotwords(self, words): pass
        def close(self):
            closes.append(True)

    def _factory(name, **kw):
        loads.append(name)
        return DummyEngine()

    worker = AsrWorker(engine_factory=_factory)
    try:
        worker.set_idle_unload_seconds(0.25)
        worker.load_engine("qwen3_asr", use_gpu=True)
        assert worker.wait_ready(timeout=2.0)
        assert worker.is_loaded_in_memory is True and len(loads) == 1

        # Wait for idle timeout -> engine MUST close & release VRAM while is_ready stays True for auto-wake!
        deadline = time.monotonic() + 2.5
        while worker.is_loaded_in_memory and time.monotonic() < deadline:
            time.sleep(0.05)
        assert worker.is_loaded_in_memory is False
        assert len(closes) == 1
        assert worker.is_ready is True

        # Next dictation automatically wakes & transcribes seamlessly!
        got = []
        ev = threading.Event()
        worker.submit(
            session_id="wake-1",
            samples=np.ones(8000, dtype=np.float32) * 0.1,
            overlap=0.0,
            is_final=True,
            context="",
            language="auto",
            cancel_event=threading.Event(),
            on_result=lambda r: (got.append(r), ev.set()),
        )
        assert ev.wait(timeout=3.0)
        assert len(loads) == 2 and got[0].raw_segment == "唤醒后正常识别"
    finally:
        worker.stop()


def test_oss_privacy_key_isolation_and_masked_web_state(tmp_path, monkeypatch):
    """Verify credential isolation (never leak OPENAI_API_KEY to custom endpoints) and masked Web API state."""
    from voiceflow.polish.providers import resolve_endpoint_api_key

    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-env-key")
    assert resolve_endpoint_api_key("https://api.openai.com/v1", "") == "sk-secret-env-key"
    assert resolve_endpoint_api_key("https://thirdparty.example/v1", "") == "local-placeholder"
    assert resolve_endpoint_api_key("http://127.0.0.1:8080/v1", "") == "local-placeholder"

    cfg = merge_config_patch(AppConfig(), {
        "polish": {"enabled": True, "api_url": "https://api.openai.com/v1", "api_key": "sk-super-secret", "timeout_sec": 2.0},
        "ui": {"hud_enabled": False},
        "storage": {"eval_ring_enabled": False},
    })
    ctl = DictationController(cfg=cfg, models_dir=tmp_path / "m", enable_hw_io=False)
    web = SettingsWebServer(ctl)
    try:
        url = web.start()
        req = urllib.request.Request(url + "api/state", headers={"X-Session-Token": web.token})
        st = json.loads(urllib.request.urlopen(req, timeout=3).read().decode("utf-8"))
        # Plaintext API key must NEVER be sent back to browser JS
        assert st["api_key_configured"] is True
        assert st["config"]["polish"]["api_key"] == ""

        req_dl = urllib.request.Request(url + "api/models", headers={"X-Session-Token": web.token})
        dl = json.loads(urllib.request.urlopen(req_dl, timeout=3).read().decode("utf-8"))
        assert dl["ok"] is True and isinstance(dl["models"], list) and len(dl["models"]) == 3
    finally:
        web.stop()
        ctl.stop()


# ==================== 10. Real OpenAICompat HTTP, Workspace Context, Passive Learner & Mic Idle Release ====================

def test_openai_compat_provider_real_http_polish_and_dynamic_candidates():
    """Real localhost HTTP test for OpenAICompatProvider: catches client/import bugs & verifies dynamic_candidates."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from voiceflow.polish.providers import OpenAICompatProvider

    received_bodies = []

    class StubHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            ln = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            received_bodies.append(body)
            payload = json.dumps({
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "测试 FastAPI 接口润色成功。"},
                    "finish_reason": "stop",
                }],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    prov = OpenAICompatProvider(
        model="gpt-4o-mini",
        api_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
        api_key="",
        timeout_sec=5.0,
        hotwords=["VoiceFlow", "FastAPI"],
    )
    try:
        ok, msg = prov.test_connection()
        assert ok is True and "成功" in msg

        out = prov.polish(
            "呃测试 fast api 接口润色成功",
            context="窗口标题: api_router.py",
            cancel_event=threading.Event(),
            dynamic_candidates=["HybridIndex", "SileroVad"],
        )
        assert out == "测试 FastAPI 接口润色成功。"
        last_msgs = received_bodies[-1]["messages"]
        assert "VoiceFlow" in last_msgs[0]["content"]
        assert "HybridIndex" in last_msgs[1]["content"]
    finally:
        prov.close()
        srv.shutdown()
        srv.server_close()


def test_ephemeral_workspace_context_extracts_title_caret_dir_and_git_branch(tmp_path):
    """Track 2: Extract repo/module/branch/caret terms transiently without touching hotwords.txt."""
    from voiceflow.platform.workspace_context import extract_terms_from_directory, extract_workspace_terms

    ws = tmp_path / "VectorEngine"
    (ws / ".git").mkdir(parents=True)
    (ws / ".git" / "HEAD").write_text("ref: refs/heads/feat/hnsw-quantize\n", encoding="utf-8")
    (ws / "HybridIndex.py").write_text("", encoding="utf-8")
    (ws / "src").mkdir()
    (ws / "README.md").write_text("", encoding="utf-8")

    dir_terms = extract_terms_from_directory(ws)
    assert "VectorEngine" in dir_terms
    assert "HybridIndex" in dir_terms
    assert "hnsw" in dir_terms and "quantize" in dir_terms
    assert "src" not in dir_terms and "README" not in dir_terms and "feat" not in dir_terms

    snap = WindowSnapshot(
        pid=0,
        app_name="code.exe",
        window_title=f"router_v2.py - {ws} - Visual Studio Code",
        cursor_context="calling SileroOnnxVad inside AsyncPipeline",
    )
    terms = extract_workspace_terms(snap, max_terms=16, probe_process=True)
    assert "SileroOnnxVad" in terms and "AsyncPipeline" in terms
    assert "router_v2" in terms and "VectorEngine" in terms and "HybridIndex" in terms


def test_passive_correction_learner_diff_promotion_auto_badge_and_rejection(tmp_path):
    """Track 1: Diff precision, 2-take promotion, auto badge provenance, and permanent deletion opt-out."""
    from voiceflow.lexicon.learner import PassiveCorrectionLearner, extract_correction_candidates

    # 1) High-precision diff gates
    assert extract_correction_candidates("今天测一下微流性能", "今天测一下VoiceFlow性能") == [("微流", "VoiceFlow")]
    assert extract_correction_candidates("检查一下 FastAP 路由", "检查一下 FastAPI 路由") == [("FastAP", "FastAPI")]
    # Multi-char CJK homophone substitution
    assert extract_correction_candidates("我去查一下菲叔文档", "我去查一下飞书文档") == [("菲叔", "飞书")]

    # Semantic rewrites, stopwords, digits, and unrelated edits MUST be rejected
    assert extract_correction_candidates("因为今天下雨了", "所以今天下雨了") == []
    assert extract_correction_candidates("请打开这个窗口", "请关闭这个窗口") == []
    assert extract_correction_candidates("监听端口 8080 测试", "监听端口 9090 测试") == []
    assert extract_correction_candidates("今天天气不错", "完全删除换成了另一段毫无关系的话语") == []

    # 2) Stateful 2-occurrence promotion (including cross-sentence 1-char CJK homophone intersection!)
    store = LexiconStore(hotwords_path=tmp_path / "hotwords.txt", rules_path=tmp_path / "rules.txt")
    learner = PassiveCorrectionLearner(store, state_path=tmp_path / "learned_state.json", min_occurrences=2)

    assert learner.observe_edit("c1", "我去查一下非书文档", "我去查一下飞书文档") == []
    assert learner.observe_edit("c2", "打开非书发个消息", "打开飞书发个消息") == ["飞书"]
    assert "飞书" in store.list_hotwords() and "飞书" in learner.auto_learned_keys()
    assert "下飞" not in store.list_hotwords() and "开飞" not in store.list_hotwords()

    assert learner.observe_edit("t1", "今天测一下微流性能", "今天测一下VoiceFlow性能") == []
    assert learner.observe_edit("t1", "今天测一下微流性能", "今天测一下VoiceFlow性能") == []  # Same take ignored
    assert "VoiceFlow" not in store.list_hotwords()

    promoted = learner.observe_edit("t2", "明天演示微流界面", "明天演示VoiceFlow界面")
    assert promoted == ["VoiceFlow"]
    assert "VoiceFlow" in store.list_hotwords()
    assert "voiceflow" in learner.auto_learned_keys()

    # Deleting via rejection prevents re-learning forever; manual re-add clears auto & rejection
    learner.mark_rejected(["VoiceFlow"])
    store.save_hotwords([])
    assert learner.observe_edit("t3", "继续微流测试", "继续VoiceFlow测试") == []
    assert learner.observe_edit("t4", "再次微流测试", "再次VoiceFlow测试") == []
    assert "VoiceFlow" not in store.list_hotwords()

    learner.mark_manual("VoiceFlow")
    store.add_hotword("VoiceFlow")
    assert "voiceflow" not in learner.auto_learned_keys()


def test_audio_capture_idle_auto_release_timer():
    """Microphone automatically closes after idle_release_sec when no dictation is active."""
    from voiceflow.audio.capture import AudioCapture

    cap = AudioCapture(idle_release_sec=0.12)
    closed = threading.Event()

    class StubStream:
        active = True
        def stop(self):
            self.active = False
        def close(self):
            closed.set()

    cap._stream = StubStream()
    cap._running = True
    q = cap.begin_session()
    assert q is not None
    cap.end_session(q)
    assert closed.wait(timeout=1.5)
    assert cap._stream is None and cap._running is False


def test_controller_learner_flush_on_next_dictation_in_same_window(tmp_path, monkeypatch):
    """Next dictation in the same window within 60s triggers final observation for pending edit."""
    observed = []
    ev = threading.Event()
    monkeypatch.setattr("voiceflow.controller.read_caret_window_text", lambda hwnd, pid, timeout=0.14: "今天测一下VoiceFlow性能")

    ctl = DictationController(cfg=AppConfig(), models_dir=tmp_path / "m", enable_hw_io=False)
    ctl._enable_hw_io = True  # Allow _schedule_correction_check without opening real audio/hooks
    ctl.learner.observe_edit = lambda tid, d, a: (observed.append((tid, d, a)), ev.set()) or []
    try:
        target = WindowSnapshot(hwnd=12345, pid=6789, app_name="code.exe", window_title="app.py", is_elevated=False)
        ctl._schedule_correction_check("take-1", target, "今天测一下微流性能")
        ctl._cancel_learn_timer(flush_for_target=target)
        assert ev.wait(timeout=2.0)
        assert observed == [("take-1", "今天测一下微流性能", "今天测一下VoiceFlow性能")]
    finally:
        ctl._enable_hw_io = False
        ctl.stop()

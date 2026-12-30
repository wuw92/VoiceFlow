# coding: utf-8
"""Tests for DictationController orchestration, concurrency/ordering, UIPI feedback, and SettingsWebServer."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from voiceflow.asr.engine import AsrWorker
from voiceflow.config import AppConfig, merge_config_patch
from voiceflow.controller import DictationController
from voiceflow.models_manager import ModelManager
from voiceflow.platform.win32 import DeliveryResult, WindowSnapshot
from voiceflow.storage.eval_ring import EvalRingStore, EvalSampleMeta
from voiceflow.ui.settings_web import SettingsWebServer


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
        assert delivered == ["今天我们来测试全新语音输入架构"]
        assert len(ctl.history.list_items()) == 1
        ctl.eval_ring.flush(timeout=2.0)
        assert ctl.eval_ring.stats()["count"] == 1

        # 2) SettingsWebServer CSRF & API check
        url = web.start()
        html = urllib.request.urlopen(url, timeout=3).read().decode("utf-8")
        assert "VoiceFlow" in html and web.token in html
        assert "__VF_HK_TABLES__" not in html and '"ControlRight"' in html

        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(url + "api/state", timeout=3)
        assert exc.value.code == 403

        req = urllib.request.Request(url + "api/state", headers={"X-Session-Token": web.token})
        st = json.loads(urllib.request.urlopen(req, timeout=3).read().decode("utf-8"))
        assert st["ok"] is True and len(st["history"]) == 1
    finally:
        web.stop()
        ctl.stop()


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


def test_b1_1_failed_model_load_preserves_previous_engine_and_surfaces_load_error(tmp_path):
    """B1-1: Failed model switch keeps working engine, does not persist broken model, and flags load_error."""
    m = tmp_path / "models"
    r = tmp_path / "runtime"
    (m / "Fun-ASR-Nano").mkdir(parents=True)
    (m / "X-ASR").mkdir(parents=True)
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
    for f in (
        "encoder-epoch-99-avg-1.int8.onnx",
        "decoder-epoch-99-avg-1.onnx",
        "joiner-epoch-99-avg-1.int8.onnx",
        "tokens.txt",
    ):
        (m / "X-ASR" / f).write_bytes(b"x" * 2048)

    class OkAsr:
        name = "fun_asr_nano"
        def transcribe(self, *a, **kw): return "ok"
        def update_hotwords(self, w): pass
        def close(self): pass

    def _factory(name, **kw):
        if name == "x_asr":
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

        res = ctl.select_or_install_model("x_asr")
        assert res["action"] == "loading"
        deadline = time.monotonic() + 3.0
        while ctl.asr.failed_engine_name != "x_asr" and time.monotonic() < deadline:
            time.sleep(0.02)

        assert ctl.asr.failed_engine_name == "x_asr"
        assert ctl.asr.current_engine_name == "fun_asr_nano"
        assert ctl.config.asr.engine == "fun_asr_nano"
        rows = {row["id"]: row for row in ctl.list_model_rows()}
        assert rows["fun_asr_nano"]["state"] == "active"
        assert rows["x_asr"]["state"] == "load_error"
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


def test_unified_model_rows_and_field_level_settings_patch(tmp_path):
    """Unified Settings API: /api/models, /api/models/delete, field-level /api/settings, and removed /api/profile."""
    m = tmp_path / "models"
    r = tmp_path / "runtime"
    (m / "X-ASR").mkdir(parents=True)
    for f in (
        "encoder-epoch-99-avg-1.int8.onnx",
        "decoder-epoch-99-avg-1.onnx",
        "joiner-epoch-99-avg-1.int8.onnx",
        "tokens.txt",
    ):
        (m / "X-ASR" / f).write_bytes(b"x" * 2048)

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

        # 1b) Custom hotkey normalization & validation
        hk_res = _post("/api/settings", {"input": {"key": "win+ctrl"}})
        assert hk_res["ok"] is True
        assert hk_res["config"]["input"]["key"] == "ctrl+win"
        assert hk_res["hotkey_label"] == "Ctrl + Win"
        assert hk_res["hotkey_bare_alt"] is False
        assert _post("/api/hotkey/capture", {"active": True})["ok"] is True
        assert _post("/api/hotkey/capture", {"active": False})["ok"] is True
        with pytest.raises(urllib.error.HTTPError) as hk_exc:
            _post("/api/settings", {"input": {"key": "a"}})
        assert hk_exc.value.code == 400

        # 2) Removed /api/profile returns 404
        with pytest.raises(urllib.error.HTTPError) as exc:
            _post("/api/profile", {"profile": "recommended"})
        assert exc.value.code == 404

        # 3) Deleting inactive installed model removes its directory
        assert (m / "X-ASR").exists()
        del_res = _post("/api/models/delete", {"id": "x_asr"})
        assert del_res["ok"] is True
        assert not (m / "X-ASR").exists()
        rows = {row["id"]: row for row in del_res["models"]}
        assert rows["x_asr"]["state"] == "not_installed"

        # 4) Query-string GET routes, non-dict POST validation, uninstalled engine guard, and cross-host key isolation
        with urllib.request.urlopen(url + "?tab=settings", timeout=3) as r_root:
            assert r_root.status == 200
        req_st = urllib.request.Request(url + "api/state?ts=123", headers={"X-Session-Token": web.token})
        with urllib.request.urlopen(req_st, timeout=3) as r_st:
            assert r_st.status == 200
        with pytest.raises(urllib.error.HTTPError) as arr_exc:
            _post("/api/settings", ["not-a-dict"])
        assert arr_exc.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as uninst_exc:
            _post("/api/settings", {"asr": {"engine": "x_asr"}})
        assert uninst_exc.value.code == 400
    finally:
        web.stop()
        ctl.stop()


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


def test_settings_web_history_select_to_fix_learns_hotword_alias(tmp_path):
    """Select-to-Fix POST /api/history/correct updates history in-place, learns `right | wrong` in 1 shot, and rejects 1-char edits."""
    from voiceflow.storage.history import HistoryItem

    ctl = DictationController(cfg=AppConfig(), models_dir=tmp_path / "m", enable_hw_io=False)
    ctl.history.add(HistoryItem(
        take_id="take-fix-1",
        timestamp=time.time(),
        raw_text="sync voicecode to latest",
        final_text="sync voicecode to latest",
        app_name="github.exe",
        duration_sec=2.0,
        total_ms=120.0,
        pasted=True,
    ))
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

        res = _post("/api/history/correct", {"take_id": "take-fix-1", "wrong": "voicecode", "right": "VoiceFlow"})
        assert res["ok"] is True
        assert res["entry"] == "VoiceFlow | voicecode"
        assert res["changed"] is True
        assert res["history"][0]["final_text"] == "sync VoiceFlow to latest"
        assert {"text": "VoiceFlow | voicecode"} in res["hotword_items"]
        assert "VoiceFlow | voicecode" in ctl.lexicon.list_hotwords()

        # Single-char replacement rejected so 1-char tokens cannot pollute hotwords.txt
        with pytest.raises(urllib.error.HTTPError) as exc:
            _post("/api/history/correct", {"take_id": "take-fix-1", "wrong": "非", "right": "飞"})
        assert exc.value.code == 400
    finally:
        web.stop()
        ctl.stop()


def test_uipi_elevated_and_window_switched_delivery_feedback(tmp_path):
    """Verify distinct HUD messages and history notes when UIPI or window switch blocks auto-paste."""
    from voiceflow.asr.engine import AsrChunkResult

    def _run_case(reason: str):
        hud_msgs = []

        class StubDeliv:
            def deliver(self, text, target):
                return DeliveryResult(ok=True, pasted=False, kept_in_clipboard=True, reason=reason, delivered_text=text)

        cfg = merge_config_patch(AppConfig(), {"polish": {"enabled": False}, "ui": {"hud_enabled": False}})
        ctl = DictationController(cfg=cfg, models_dir=tmp_path / f"m_{reason}", deliverer=StubDeliv(), enable_hw_io=False)
        ctl.asr.stop()
        ctl.asr = AsrWorker(
            models_dir=tmp_path / f"m_{reason}",
            engine_factory=lambda *a, **kw: type("E", (), {"name": "e", "transcribe": lambda *a, **k: "", "update_hotwords": lambda *a: None, "close": lambda *a: None})(),
        )
        ctl.asr.load_engine("e")
        assert ctl.asr.wait_ready(timeout=3.0)
        ctl.hud.show_copied = lambda msg="", *, gen=0: hud_msgs.append(msg)
        try:
            assert ctl.start_dictation() is not None
            sess = ctl._recording_session
            with ctl._session_lock:
                ctl._recording_session = None
                ctl._pending_sessions.append(sess)
                ctl._update_esc_flag_locked()
            ctl._on_asr_chunk(sess, AsrChunkResult(sess.take_id, True, "测试管理员窗口输出", 0.0, 1.0, 10.0))
            deadline = time.monotonic() + 3.0
            while not sess.finalized and time.monotonic() < deadline:
                time.sleep(0.02)
            sess.audio_q.put_nowait(None)
            return hud_msgs, ctl.history.list_items()[0]
        finally:
            ctl.stop()

    uipi_hud, uipi_hist = _run_case("uipi_elevated")
    assert len(uipi_hud) == 1 and "管理员窗口" in uipi_hud[0]
    assert uipi_hist["pasted"] is False and uipi_hist["note"] == "uipi_elevated"

    sw_hud, sw_hist = _run_case("window_switched")
    assert len(sw_hud) == 1 and "窗口已切换" in sw_hud[0]
    assert sw_hist["pasted"] is False and sw_hist["note"] == "copied"


def test_custom_shiba_icon_assets_tray_and_web_favicons(tmp_path, monkeypatch):
    """Verify transparent RGBA Shiba icon assets, tray rendering with status dot + fallback, and Web UI favicons."""
    from pathlib import Path
    from PIL import Image
    from voiceflow.ui import tray as tray_mod

    assets_dir = Path(tray_mod.__file__).resolve().parent.parent / "assets"
    png_path = assets_dir / "voiceflow.png"
    tray_png_path = assets_dir / "voiceflow_tray.png"
    ico_path = assets_dir / "voiceflow.ico"
    assert png_path.is_file() and tray_png_path.is_file() and ico_path.is_file()

    for img_path in (png_path, tray_png_path):
        with Image.open(img_path) as im:
            assert im.size == (256, 256) and im.mode == "RGBA"
            # All 4 outer corners must be fully transparent (no opaque background box)
            for cx, cy in ((0, 0), (255, 0), (0, 255), (255, 255)):
                assert im.getpixel((cx, cy))[3] == 0

    with Image.open(ico_path) as ico:
        sizes = set(ico.ico.sizes())
        for expected in ((16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)):
            assert expected in sizes

    # Tray icon renders 64x64 RGBA with transparent corners and bottom-right status dot + fallback
    rendered = tray_mod._make_tray_icon("#22C55E")
    assert rendered.size == (64, 64) and rendered.mode == "RGBA"
    assert rendered.getpixel((0, 0))[3] == 0  # transparent background preserved from voiceflow_tray.png
    assert rendered.getpixel((51, 51))[:3] == (34, 197, 94)  # green status dot

    monkeypatch.setattr(tray_mod, "_BASE_ICON_CACHE", None)
    monkeypatch.setattr(tray_mod, "_TRAY_ICON_ASSET", tmp_path / "missing.png")
    fallback = tray_mod._make_tray_icon("#EF4444")
    assert fallback.size == (64, 64) and fallback.getpixel((51, 51))[:3] == (239, 68, 68)

    # Settings Web UI serves /favicon.png and /favicon.ico without requiring X-Session-Token
    cfg = merge_config_patch(AppConfig(), {"ui": {"hud_enabled": False}, "storage": {"eval_ring_enabled": False}})
    ctl = DictationController(cfg=cfg, models_dir=tmp_path / "m", enable_hw_io=False)
    web = SettingsWebServer(ctl)
    try:
        url = web.start()
        html = urllib.request.urlopen(url, timeout=3).read().decode("utf-8")
        assert 'href="/favicon.png"' in html and 'href="/favicon.ico"' in html
        for path, ctype in (("favicon.png", "image/png"), ("favicon.ico", "image/x-icon")):
            with urllib.request.urlopen(url + path, timeout=3) as resp:
                assert resp.status == 200
                assert ctype in resp.headers.get("Content-Type", "")
                assert len(resp.read()) > 1024
    finally:
        web.stop()
        ctl.stop()


def test_config_respects_persisted_gpu_policy_and_rollback_safe_autostart(tmp_path, monkeypatch):
    """Verify persisted asr.use_gpu/idle_unload_minutes are honored and autostart failure does not persist."""
    m = tmp_path / "models"
    r = tmp_path / "runtime"
    (m / "Fun-ASR-Nano").mkdir(parents=True)
    (r / "llama").mkdir(parents=True)
    (m / "silero_vad.onnx").write_bytes(b"x" * 2048)
    for f in ("llama.dll", "ggml.dll", "ggml-base.dll"):
        (r / "llama" / f).write_bytes(b"x" * 2048)
    for f in ("Fun-ASR-Nano-Encoder-Adaptor.fp16.onnx", "Fun-ASR-Nano-CTC.fp16.onnx", "Fun-ASR-Nano-Decoder.q5_k.gguf", "tokens.txt"):
        (m / "Fun-ASR-Nano" / f).write_bytes(b"x" * 2048)

    seen_load = []
    cfg = merge_config_patch(AppConfig(), {
        "asr": {"engine": "fun_asr_nano", "use_gpu": False, "idle_unload_minutes": 7},
        "ui": {"hud_enabled": False, "autostart": False},
    })
    ctl = DictationController(cfg=cfg, models_dir=m, enable_hw_io=False)
    ctl.model_manager = ModelManager(models_dir=m, runtime_dir=r)
    ctl.asr.stop()
    ctl.asr = AsrWorker(
        models_dir=m,
        engine_factory=lambda name, **kw: (
            seen_load.append((name, kw.get("use_gpu"))) or
            type("E", (), {"name": name, "transcribe": lambda *a, **k: "", "update_hotwords": lambda *a: None, "close": lambda *a: None})()
        ),
    )
    try:
        ctl._reconcile_components()
        assert ctl.asr.wait_ready(timeout=3.0)
        deadline = time.monotonic() + 2.0
        while ctl.asr._idle_unload_sec != 7 * 60 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert seen_load == [("fun_asr_nano", False)]
        assert ctl.asr._idle_unload_sec == 7 * 60

        # Autostart registry failure MUST NOT persist autostart=True
        monkeypatch.setattr("voiceflow.controller.set_windows_autostart", lambda enabled: False)
        with pytest.raises(RuntimeError):
            ctl.patch_config({"ui": {"autostart": True}})
        assert ctl.config.ui.autostart is False
    finally:
        ctl.stop()


def test_main_startup_ordering_tray_setup_and_early_activate(monkeypatch):
    """Verify TrayManager setup/status sync, duplicate-click retry, and deferred early activate after ctl.start()."""
    from unittest.mock import MagicMock
    import voiceflow.__main__ as vf_main
    import voiceflow.controller as vf_ctl
    import voiceflow.platform.win32 as vf_win32
    import voiceflow.ui.settings_web as vf_web
    import voiceflow.ui.tray as vf_tray

    # 1) TrayManager shows icon before on_ready and flushes pre-visible status changes without redundant redraw
    tray_events: list[str] = []

    class StubIcon:
        def __init__(self, name, icon, title, menu):
            self.icon = icon
            self.title = title
            self.visible = False

        def run(self, setup=None):
            if setup is not None:
                setup(self)

        def stop(self):
            tray_events.append("icon_stop")

    monkeypatch.setattr(vf_tray.pystray, "Icon", StubIcon)
    tray_mgr = vf_tray.TrayManager(on_open_settings=lambda a="": None, on_copy_last=lambda: None)
    tray_mgr.set_status("loading", "正在加载模型")

    def _on_ready():
        assert tray_mgr._icon is not None and tray_mgr._icon.visible is True
        assert tray_mgr._icon.title == "VoiceFlow · 正在加载模型"
        tray_mgr.set_status("ready", "可以听写")
        assert tray_mgr._icon.title == "VoiceFlow · 可以听写"
        tray_events.append("on_ready")
        tray_mgr.stop()

    tray_mgr.run(on_ready=_on_ready)
    assert tray_events == ["on_ready", "icon_stop"]

    # 2) Duplicate-instance activate retries briefly until primary registers the named event
    attempts = {"n": 0}
    assert vf_main._signal_existing_instance(
        lambda _n: (attempts.__setitem__("n", attempts["n"] + 1) or attempts["n"] >= 3),
        "Local\\Dummy",
        retries=5,
        delay_sec=0.001,
    ) is True
    assert attempts["n"] == 3

    # 3) Primary entrypoint starts IPC -> tray.run -> ctl.start() before publishing web and replaying early activate
    order: list[str] = []
    handlers_ref: dict = {}

    def _fake_ipc(handlers):
        handlers_ref.update(handlers)
        m = MagicMock()
        m.start.side_effect = lambda: order.append("ipc_start")
        m.stop.side_effect = lambda: order.append("ipc_stop")
        return m

    def _fake_tray(*, on_open_settings, on_copy_last):
        m = MagicMock()
        def _run(*, on_ready=None):
            order.append("tray_run")
            handlers_ref[vf_win32.EVENT_ACTIVATE]()  # Fires before ctl/web exist
            if on_ready:
                on_ready()
        m.run.side_effect = _run
        return m

    ctl_mock = MagicMock()
    ctl_mock.start.side_effect = lambda: (order.append("ctl_start"), ["fun_asr_nano"])[1]
    ctl_mock.stop.side_effect = lambda: order.append("ctl_stop")

    web_mock = MagicMock()
    web_mock.open_in_browser.side_effect = lambda anchor="": order.append(f"web_open:{anchor}")
    web_mock.stop.side_effect = lambda: order.append("web_stop")

    monkeypatch.setattr(vf_main, "_acquire_single_instance_mutex", lambda: 12345)
    monkeypatch.setattr(vf_main, "_release_single_instance_mutex", lambda h: order.append("mutex_release"))
    monkeypatch.setattr(vf_win32, "NamedEventListener", _fake_ipc)
    monkeypatch.setattr(vf_tray, "TrayManager", _fake_tray)
    monkeypatch.setattr(vf_ctl, "DictationController", lambda **kw: (order.append("ctl_init"), ctl_mock)[1])
    monkeypatch.setattr(vf_web, "SettingsWebServer", lambda ctl: web_mock)

    vf_main.main()
    assert order.index("ipc_start") < order.index("tray_run") < order.index("ctl_init") < order.index("ctl_start") < order.index("web_open:")
    # Early activate + missing assets must open Settings only once (not two browser tabs)
    assert order.count("web_open:") == 1
    assert "ctl_stop" in order and "mutex_release" in order


def test_cross_window_delivery_does_not_block_on_earlier_slow_window(tmp_path):
    """Slow pending take targeting window A must not stall delivery of a completed take targeting window B."""
    from voiceflow.controller import DictationSession, _RuntimeSnapshot

    cfg = merge_config_patch(AppConfig(), {"polish": {"enabled": False}, "ui": {"hud_enabled": False}})
    ctl = DictationController(cfg=cfg, models_dir=tmp_path / "m", enable_hw_io=False)
    try:
        rt = _RuntimeSnapshot(cfg=cfg, provider=None)
        s_a = DictationSession(
            take_id="a", hud_gen=1, runtime=rt,
            target=WindowSnapshot(hwnd=1001, pid=10, app_name="code.exe"),
            asr_context="", audio_q=ctl._recording_session or __import__("queue").Queue(),
            polisher=None, eval_allowed=False, eval_gen=0,
        )
        s_b = DictationSession(
            take_id="b", hud_gen=2, runtime=rt,
            target=WindowSnapshot(hwnd=2002, pid=20, app_name="notepad.exe"),
            asr_context="", audio_q=__import__("queue").Queue(),
            polisher=None, eval_allowed=False, eval_gen=0,
        )
        s_a2 = DictationSession(
            take_id="a2", hud_gen=3, runtime=rt,
            target=WindowSnapshot(hwnd=1001, pid=10, app_name="code.exe"),
            asr_context="", audio_q=__import__("queue").Queue(),
            polisher=None, eval_allowed=False, eval_gen=0,
        )
        with ctl._session_lock:
            ctl._pending_sessions.extend([s_a, s_b, s_a2])

        # Different window B proceeds immediately without waiting for A
        t0 = time.perf_counter()
        assert ctl._wait_for_delivery_turn(s_b) is True
        assert (time.perf_counter() - t0) < 0.05

        # Same window A2 waits until A finishes, then immediately proceeds
        a2_done = threading.Event()
        t_wait = threading.Thread(target=lambda: (ctl._wait_for_delivery_turn(s_a2) and a2_done.set()), daemon=True)
        t_wait.start()
        assert not a2_done.wait(timeout=0.08)
        with ctl._delivery_cond:
            ctl._pending_sessions.remove(s_a)
            ctl._delivery_cond.notify_all()
        assert a2_done.wait(timeout=1.0)
    finally:
        ctl.stop()


def test_hud_self_healing_restart_and_clipboard_owner_recreation(monkeypatch):
    """StatusHUD auto-restarts after unexpected thread exit (but never after stop()); stale clip HWND recreates."""
    from voiceflow.platform import win32 as win32_mod
    from voiceflow.ui.hud import StatusHUD

    # 1) StatusHUD restarts after unexpected exit when _allow_restart=True, and stays stopped after stop()
    launches = {"n": 0}
    hud = StatusHUD(enabled=True)
    hud.enabled = True

    def _fake_launch():
        launches["n"] += 1
        hud._started = True

    monkeypatch.setattr(hud, "_launch_thread_locked", _fake_launch)
    hud.start()
    assert launches["n"] == 1
    hud._started = False  # Simulate Win32 loop crash on display/DPI change
    hud._last_restart_at = 0.0
    hud.show_done()
    assert launches["n"] == 2
    hud.stop()
    hud._started = False
    hud._last_restart_at = 0.0
    hud.show_done()
    assert launches["n"] == 2  # Never restarts after explicit stop()

    # 2) Stale _CLIP_OWNER_HWND (IsWindow -> False) is discarded and recreated cleanly
    created = {"n": 0}
    monkeypatch.setattr(win32_mod, "_CLIP_OWNER_HWND", 99999)
    monkeypatch.setattr(win32_mod._U32, "IsWindow", lambda h: False)
    monkeypatch.setattr(
        win32_mod._U32,
        "CreateWindowExW",
        lambda *a: (created.__setitem__("n", created["n"] + 1) or 54321),
    )
    assert win32_mod._get_clip_owner_hwnd() == 54321
    assert created["n"] == 1

    # 3) Multi-process WebView2/Electron UIA ownership accepts child renderer windows/PIDs and rejects unrelated apps
    monkeypatch.setattr(win32_mod._U32, "GetAncestor", lambda h, fl: 777 if h == 888 else 0)
    assert win32_mod._element_belongs_to_window(el_pid=2002, el_hwnd=888, target_pid=1001, target_hwnd=777) is True
    assert win32_mod._element_belongs_to_window(el_pid=999999, el_hwnd=111, target_pid=1001, target_hwnd=777) is False

    # 4) current_asr_context retains technical terms from earlier in a long take (beyond the 18-char tail)
    from voiceflow.controller import DictationSession, _RuntimeSnapshot
    sess = DictationSession(
        take_id="ctx1", hud_gen=1, runtime=_RuntimeSnapshot(cfg=AppConfig(), provider=None),
        target=WindowSnapshot(), asr_context="Copilot",
        audio_q=__import__("queue").Queue(), polisher=None, eval_allowed=False, eval_gen=0,
        asr_raw="我们基于这两个PR和PowerShell脚本做了很长很长的一段测试然后继续讨论后面的问题",
    )
    asr_ctx = sess.current_asr_context()
    assert "PR" in asr_ctx and "PowerShell" in asr_ctx and "继续讨论后面的问题" in asr_ctx


def test_adaptive_tail_drain_zero_wait_when_silent_and_captures_in_flight_speech(tmp_path, monkeypatch):
    """Adaptive tail drain exits with 0ms wait if already silent, captures post-release tail if speaking, and yields on back-to-back start."""
    import queue as _q
    from voiceflow.audio.capture import AudioCapture

    # Fake VAD: high amplitude (>0.2) -> prob 0.9, low amplitude -> prob 0.01
    class AmpVad:
        def reset(self): pass
        def speech_prob(self, frame):
            return 0.9 if float(np.max(np.abs(frame))) > 0.2 else 0.01

    monkeypatch.setattr("voiceflow.controller.create_vad", lambda *a, **kw: AmpVad())

    submitted_lens = []
    done_ev = threading.Event()

    class StubAudio:
        def __init__(self):
            self.queues = []
            self.ended = []
        def begin_session(self):
            q = _q.Queue()
            if self.queues:
                self.queues[-1].put_nowait(None)
            self.queues.append(q)
            return q
        def end_session(self, q):
            self.ended.append(q)
            q.put_nowait(None)
        def stop(self): pass

    class StubAsr:
        name = "x_asr"
        def transcribe(self, samples, **kw):
            submitted_lens.append(len(samples))
            done_ev.set()
            return "测试"
        def update_hotwords(self, w): pass
        def close(self): pass

    cfg = merge_config_patch(AppConfig(), {"polish": {"enabled": False}, "ui": {"hud_enabled": False}})
    ctl = DictationController(
        cfg=cfg,
        models_dir=tmp_path / "m_tail",
        deliverer=type("D", (), {"deliver": lambda self, t, tgt: DeliveryResult(True, True, False, "ok", t)})(),
        enable_hw_io=False,
    )
    stub_audio = StubAudio()
    ctl._audio = stub_audio
    ctl.asr.stop()
    ctl.asr = AsrWorker(models_dir=tmp_path / "m_tail", engine_factory=lambda *a, **kw: StubAsr())
    ctl.asr.load_engine("x_asr")
    assert ctl.asr.wait_ready(timeout=3.0)
    try:
        # 1) Already silent (>=120ms) at release -> closes immediately without waiting 250ms cap
        assert ctl.start_dictation() is not None
        q1 = stub_audio.queues[-1]
        q1.put(np.full(512 * 8, 0.5, dtype=np.float32))   # 256ms speech
        q1.put(np.zeros(512 * 6, dtype=np.float32))       # 192ms silence (>= 120ms)
        time.sleep(0.05)  # let pump process speech + trailing silence
        done_ev.clear()
        t0 = time.perf_counter()
        ctl.stop_dictation()
        assert done_ev.wait(timeout=2.0)
        assert (time.perf_counter() - t0) < 0.15  # Proves 0ms drain wait (well below 250ms cap)
        assert q1 in stub_audio.ended

        # 2) Mid-speech at release -> drains post-release tail frames until speech decays (< 250ms)
        submitted_lens.clear()
        done_ev.clear()
        assert ctl.start_dictation() is not None
        q2 = stub_audio.queues[-1]
        q2.put(np.full(512 * 8, 0.5, dtype=np.float32))   # 256ms active speech right up to key release
        time.sleep(0.04)
        ctl.stop_dictation()
        # Simulate in-flight WASAPI/RDP tail audio arriving 30ms & 70ms AFTER key release
        time.sleep(0.03)
        q2.put(np.full(512 * 4, 0.5, dtype=np.float32))   # 128ms extra in-flight speech syllable!
        time.sleep(0.03)
        q2.put(np.zeros(512 * 4, dtype=np.float32))       # 128ms decay silence -> triggers early exit
        assert done_ev.wait(timeout=2.0)
        # Must include BOTH pre-release 8 frames AND post-release 4 speech frames (>= 12 frames = 6144 samples)
        assert submitted_lens and submitted_lens[-1] >= 12 * 512

        # 3) In-flight short phrase where ZERO speech has arrived yet at release -> MUST NOT exit at 0ms
        submitted_lens.clear()
        done_ev.clear()
        stub_audio.is_slow_open_device = True
        assert ctl.start_dictation() is not None
        q3 = stub_audio.queues[-1]
        q3.put(np.zeros(512 * 10, dtype=np.float32))      # 320ms silence so far (has_seen_speech=False!)
        time.sleep(0.03)
        ctl.stop_dictation()
        # Short phrase finally arrives 60ms after key release -> must be captured instead of dropped!
        time.sleep(0.06)
        q3.put(np.full(512 * 5, 0.5, dtype=np.float32))   # 160ms in-flight short word
        q3.put(np.zeros(512 * 4, dtype=np.float32))       # 128ms decay silence -> early exit
        assert done_ev.wait(timeout=2.0)
        assert submitted_lens and submitted_lens[-1] >= 5 * 512

        # 4) Cold mic shows connecting HUD until first real PCM frame arrives, then flips to recording
        hud_calls = []
        monkeypatch.setattr(ctl.hud, "show_connecting_mic", lambda **kw: hud_calls.append("connecting"))
        monkeypatch.setattr(ctl.hud, "show_recording", lambda **kw: hud_calls.append("recording"))
        monkeypatch.setattr(ctl.hud, "show_waking_model", lambda **kw: hud_calls.append("waking"))
        stub_audio.has_live_frames = False
        done_ev.clear()
        assert ctl.start_dictation() is not None
        assert hud_calls == ["connecting"]
        q4 = stub_audio.queues[-1]
        q4.put(np.full(512 * 6, 0.5, dtype=np.float32))
        deadline = time.monotonic() + 2.0
        while "recording" not in hud_calls and time.monotonic() < deadline:
            time.sleep(0.01)
        assert hud_calls == ["connecting", "recording"]
        # Parked ASR engine triggers explicit "waking" HUD on stop
        ctl.asr._engine = None
        ctl.asr._parked_for_idle = True
        ctl.stop_dictation()
        assert "waking" in hud_calls
        ctl.asr._engine = StubAsr()
        ctl.asr._parked_for_idle = False
        q4.put(np.zeros(512 * 4, dtype=np.float32))
        assert done_ev.wait(timeout=2.0)

        # 5) X-ASR with polish.context_enabled=False skips workspace term extraction completely; re-entrant start preserves active take
        ws_calls = []
        monkeypatch.setattr("voiceflow.controller.extract_workspace_terms", lambda *a, **kw: ws_calls.append(1) or [])
        stub_audio.has_live_frames = True
        done_ev.clear()
        tid_a = ctl.start_dictation()
        assert tid_a is not None and ws_calls == []
        q_a = stub_audio.queues[-1]
        # Duplicate start_dictation() while recording MUST NOT call begin_session() or kill active queue
        assert ctl.start_dictation() == tid_a
        assert stub_audio.queues[-1] is q_a and q_a.empty()
        ctl.cancel_dictation()

        # 6) AudioCapture.begin_session immediately sends EOF to any prior draining queue on back-to-back start
        cap = AudioCapture()
        cap._running = True
        cap._stream = type("S", (), {"active": True})()
        cap._last_callback_at = time.monotonic()
        first_q = cap.begin_session()
        second_q = cap.begin_session()
        assert first_q is not None and second_q is not None and first_q is not second_q
        assert first_q.get_nowait() is None  # Prior draining queue instantly finalized!

        # 7) HUD renders 'connecting' mode cleanly without errors
        from voiceflow.ui.hud import render_pill_image
        img = render_pill_image(mode="connecting", accent_hex="#FBBF24", text="正在连接麦克风…")
        assert img.size[0] > 100 and img.size[1] > 40
    finally:
        ctl._audio = None
        ctl.stop()


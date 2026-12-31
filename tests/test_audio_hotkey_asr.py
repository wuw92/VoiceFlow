# coding: utf-8
"""Tests for FIR downsampling, Silero VAD, AudioCapture lifecycle, Hotkey state machine, and AsrWorker."""

from __future__ import annotations

import threading
import time

import numpy as np

from voiceflow.asr.engine import AsrWorker, merge_transcript_segment
from voiceflow.audio.capture import Downsample3xFIR
from voiceflow.audio.vad import FRAME_SAMPLES, VadSegmenter
from voiceflow.config import AppConfig, merge_config_patch
from voiceflow.input.hotkey import HotkeyStateMachine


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


def test_fir_anti_aliasing_and_vad_preserves_tail_speech():
    t = np.arange(4800, dtype=np.float32) / 48000.0
    sig_12k = np.sin(2.0 * np.pi * 12000.0 * t).astype(np.float32)
    sig_1k = np.sin(2.0 * np.pi * 1000.0 * t).astype(np.float32)
    out_12k = Downsample3xFIR().process(sig_12k)
    out_1k = Downsample3xFIR().process(sig_1k)
    rms_12k = float(np.sqrt(np.mean(out_12k[30:] ** 2)))
    rms_1k = float(np.sqrt(np.mean(out_1k[30:] ** 2)))
    assert rms_1k > 0.65 and (rms_12k / rms_1k) < 0.05

    # P0 regression: 6.0s speech + 224ms interior pause + 7.8s speech = 14.05s -> safety cut preserves 7.8s tail
    probs = [0.95] * 188 + [0.02] * 7 + [0.95] * 244
    vad = VadSegmenter(vad=ScriptedVad(probs), max_seg_sec=14.0)
    segs = vad.push(_pcm_frames(len(probs)))
    assert len(segs) == 1 and segs[0].overlap_sec == 0.0
    tail = vad.flush()
    assert tail.duration_sec >= 7.0

    # Whole-take invariant: long mid-sentence pauses (0.8s, 1.5s) under max_seg_sec NEVER split the take
    paused_probs = [0.95] * 160 + [0.02] * 25 + [0.95] * 160 + [0.02] * 47 + [0.95] * 160  # ~17.7s
    vad_whole = VadSegmenter(vad=ScriptedVad(paused_probs), max_seg_sec=28.0)
    assert vad_whole.push(_pcm_frames(len(paused_probs))) == []
    whole_tail = vad_whole.flush()
    assert whole_tail.has_speech is True and whole_tail.overlap_sec == 0.0 and whole_tail.duration_sec >= 17.0

    # Leading-silence cap: 10s dead air before 20s speech must NOT prematurely trip the 28s safety ceiling
    lead_sil_probs = [0.02] * 313 + [0.95] * 625  # 10s silence + 20s speech
    vad_lead = VadSegmenter(vad=ScriptedVad(lead_sil_probs), max_seg_sec=28.0)
    assert vad_lead.push(_pcm_frames(len(lead_sil_probs))) == []
    lead_tail = vad_lead.flush()
    assert lead_tail.has_speech is True and 19.5 <= lead_tail.duration_sec <= 21.0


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


def test_hotkey_spec_parsing_validation_and_combos():
    import pytest
    from types import SimpleNamespace
    from voiceflow.config import InputConfig
    from voiceflow.input.hotkey import HotkeyManager
    from voiceflow.input.hotkey_spec import parse_hotkey

    # Canonicalization & bare-Alt flag
    s_alt = parse_hotkey("right_alt")
    assert s_alt.canonical == "alt_gr" and s_alt.kind == "single" and s_alt.is_bare_alt is True

    s_rctrl = parse_hotkey("right_ctrl")
    assert s_rctrl.canonical == "right_ctrl" and s_rctrl.kind == "single" and s_rctrl.is_bare_alt is False

    s_chord = parse_hotkey("win+ctrl")
    assert s_chord.canonical == "ctrl+win" and s_chord.kind == "chord" and s_chord.label == "Ctrl + Win" and s_chord.is_bare_alt is False

    s_combo = parse_hotkey("shift+ctrl+space")
    assert s_combo.canonical == "ctrl+shift+space" and s_combo.kind == "combo" and s_combo.label == "Ctrl + Shift + Space"

    s_alt_space = parse_hotkey("alt+space")
    assert s_alt_space.canonical == "alt+space" and s_alt_space.kind == "combo" and s_alt_space.is_bare_alt is False

    s_f13 = parse_hotkey("F13")
    assert s_f13.canonical == "f13" and s_f13.kind == "single"

    # Guardrails reject unsafe or malformed keys
    for bad in ("", "a", "space", "esc", "ctrl+esc", "ctrl", "x2+ctrl", "ctrl+a+b", "unknown_key"):
        with pytest.raises(ValueError):
            parse_hotkey(bad)

    # Chord matching: ctrl+win (hold mode)
    events = []
    ev_start = threading.Event()
    ev_stop = threading.Event()
    hk_chord = HotkeyManager(
        InputConfig(key="ctrl+win", mode="hold", suppress=True),
        on_start=lambda: (events.append("start"), ev_start.set()),
        on_stop=lambda: (events.append("stop"), ev_stop.set()),
        on_cancel=lambda: events.append("cancel"),
        on_esc_interrupt=lambda: events.append("esc"),
        is_busy_for_esc=lambda: False,
    )
    suppressed = []
    hk_chord._kb_listener = SimpleNamespace(suppress_event=lambda: suppressed.append(True), stop=lambda: None)
    try:
        hk_chord._kb_event_filter(0x0100, SimpleNamespace(vkCode=0xA2))  # LCtrl down
        assert not ev_start.is_set()
        hk_chord._kb_event_filter(0x0100, SimpleNamespace(vkCode=0x5B))  # LWin down -> fires start
        assert ev_start.wait(timeout=2.0)
        hk_chord._kb_event_filter(0x0101, SimpleNamespace(vkCode=0x5B))  # LWin up -> fires stop
        assert ev_stop.wait(timeout=2.0)
        hk_chord._kb_event_filter(0x0101, SimpleNamespace(vkCode=0xA2))  # LCtrl up
        assert events == ["start", "stop"] and len(suppressed) == 2

        # Suspended capture mode passes keys through without triggering
        events.clear()
        ev_start.clear()
        hk_chord.set_suspended(True)
        hk_chord._kb_event_filter(0x0100, SimpleNamespace(vkCode=0xA2))
        hk_chord._kb_event_filter(0x0100, SimpleNamespace(vkCode=0x5B))
        assert not ev_start.wait(timeout=0.1) and events == []
    finally:
        hk_chord.stop()

    # Combo matching: ctrl+space rejects extra Shift, stops when Ctrl released early
    events2 = []
    ev_s2 = threading.Event()
    ev_e2 = threading.Event()
    hk_combo = HotkeyManager(
        InputConfig(key="ctrl+space", mode="hold", suppress=True),
        on_start=lambda: (events2.append("start"), ev_s2.set()),
        on_stop=lambda: (events2.append("stop"), ev_e2.set()),
        on_cancel=lambda: events2.append("cancel"),
        on_esc_interrupt=lambda: events2.append("esc"),
        is_busy_for_esc=lambda: False,
    )
    hk_combo._kb_listener = SimpleNamespace(suppress_event=lambda: None, stop=lambda: None)
    try:
        # Ctrl + Shift + Space must NOT trigger ctrl+space
        hk_combo._kb_event_filter(0x0100, SimpleNamespace(vkCode=0xA2))  # LCtrl down
        hk_combo._kb_event_filter(0x0100, SimpleNamespace(vkCode=0xA0))  # LShift down
        hk_combo._kb_event_filter(0x0100, SimpleNamespace(vkCode=0x20))  # Space down
        assert not ev_s2.wait(timeout=0.1)
        hk_combo._kb_event_filter(0x0101, SimpleNamespace(vkCode=0x20))  # Space up
        hk_combo._kb_event_filter(0x0101, SimpleNamespace(vkCode=0xA0))  # LShift up

        # Exact Ctrl + Space triggers; releasing Ctrl first stops recording
        hk_combo._kb_event_filter(0x0100, SimpleNamespace(vkCode=0x20))  # Space down
        assert ev_s2.wait(timeout=2.0)
        hk_combo._kb_event_filter(0x0101, SimpleNamespace(vkCode=0xA2))  # LCtrl up -> stops
        assert ev_e2.wait(timeout=2.0)
        hk_combo._kb_event_filter(0x0101, SimpleNamespace(vkCode=0x20))  # Space up
        assert events2 == ["start", "stop"]
    finally:
        hk_combo.stop()


def test_hotkey_chord_combo_edge_cases(monkeypatch):
    """Regression tests for Esc-while-held, auto-repeat after early mod release, stale VKs, extra mods, and Alt mask."""
    from types import SimpleNamespace
    import voiceflow.input.hotkey as hk_mod
    from voiceflow.config import InputConfig
    from voiceflow.input.hotkey import HotkeyManager

    # 1) Esc-while-held on combo must NOT jam the next trigger
    ev_list = []
    ev_s = threading.Event()
    ev_c = threading.Event()
    hk1 = HotkeyManager(
        InputConfig(key="ctrl+space", mode="hold", suppress=True),
        on_start=lambda: (ev_list.append("start"), ev_s.set()),
        on_stop=lambda: ev_list.append("stop"),
        on_cancel=lambda: (ev_list.append("cancel"), ev_c.set()),
        on_esc_interrupt=lambda: None,
        is_busy_for_esc=lambda: False,
    )
    sup1 = []
    hk1._kb_listener = SimpleNamespace(suppress_event=lambda: sup1.append(True), stop=lambda: None)
    try:
        hk1._kb_event_filter(0x0100, SimpleNamespace(vkCode=0xA2))  # LCtrl down
        hk1._kb_event_filter(0x0100, SimpleNamespace(vkCode=0x20))  # Space down -> start
        assert ev_s.wait(timeout=2.0)
        hk1._kb_event_filter(0x0100, SimpleNamespace(vkCode=0x1B))  # Esc down -> cancel
        assert ev_c.wait(timeout=2.0)
        hk1._kb_event_filter(0x0101, SimpleNamespace(vkCode=0x1B))  # Esc up
        hk1._kb_event_filter(0x0101, SimpleNamespace(vkCode=0x20))  # Space up -> clears _cancelled_while_held
        hk1._kb_event_filter(0x0101, SimpleNamespace(vkCode=0xA2))  # LCtrl up

        ev_s.clear()
        hk1._kb_event_filter(0x0100, SimpleNamespace(vkCode=0xA2))
        hk1._kb_event_filter(0x0100, SimpleNamespace(vkCode=0x20))
        assert ev_s.wait(timeout=2.0)
        assert ev_list == ["start", "cancel", "start"]
        hk1._kb_event_filter(0x0101, SimpleNamespace(vkCode=0x20))
        hk1._kb_event_filter(0x0101, SimpleNamespace(vkCode=0xA2))

        # 2) Auto-repeat of Space after early Ctrl release must stay suppressed until Space up
        sup1.clear()
        hk1._kb_event_filter(0x0100, SimpleNamespace(vkCode=0xA2))  # LCtrl down (not suppressed)
        hk1._kb_event_filter(0x0100, SimpleNamespace(vkCode=0x20))  # Space down (suppressed #1)
        hk1._kb_event_filter(0x0101, SimpleNamespace(vkCode=0xA2))  # LCtrl up (not suppressed)
        hk1._kb_event_filter(0x0100, SimpleNamespace(vkCode=0x20))  # Space repeat down (MUST be suppressed #2)
        hk1._kb_event_filter(0x0101, SimpleNamespace(vkCode=0x20))  # Space up (suppressed #3)
        assert len(sup1) == 3
    finally:
        hk1.stop()

    # 3) Stale LWin after Win+L pruned via is_vk_down, AND extra modifier (Shift+Ctrl+Win) rejected
    phys_down = set()
    ev_c2 = []
    ev_s2 = threading.Event()
    hk2 = HotkeyManager(
        InputConfig(key="ctrl+win", mode="hold", suppress=True),
        on_start=lambda: (ev_c2.append("start"), ev_s2.set()),
        on_stop=lambda: ev_c2.append("stop"),
        on_cancel=lambda: None,
        on_esc_interrupt=lambda: None,
        is_busy_for_esc=lambda: False,
        is_vk_down=lambda vk: vk in phys_down,
    )
    hk2._kb_listener = SimpleNamespace(suppress_event=lambda: None, stop=lambda: None)
    try:
        # Simulate Win+L where LWin WM_KEYUP was lost
        phys_down.add(0x5B)
        hk2._kb_event_filter(0x0100, SimpleNamespace(vkCode=0x5B))  # LWin down
        phys_down.discard(0x5B)  # LWin released while locked, no WM_KEYUP received
        phys_down.add(0xA2)
        hk2._kb_event_filter(0x0100, SimpleNamespace(vkCode=0xA2))  # Bare LCtrl down -> must NOT fire
        assert not ev_s2.wait(timeout=0.1) and ev_c2 == []
        phys_down.discard(0xA2)
        hk2._kb_event_filter(0x0101, SimpleNamespace(vkCode=0xA2))

        # Extra modifier Shift + Ctrl + Win must NOT fire ctrl+win
        phys_down.update({0xA0, 0xA2, 0x5B})
        hk2._kb_event_filter(0x0100, SimpleNamespace(vkCode=0xA0))
        hk2._kb_event_filter(0x0100, SimpleNamespace(vkCode=0xA2))
        hk2._kb_event_filter(0x0100, SimpleNamespace(vkCode=0x5B))
        assert not ev_s2.wait(timeout=0.1) and ev_c2 == []
    finally:
        hk2.stop()

    # 4) Alt+Space and Ctrl+Alt+F5 dispatch send_alt_menu_mask WHILE Alt is still held (before on_start)
    order3 = []
    ev_s3 = threading.Event()
    monkeypatch.setattr(hk_mod, "send_alt_menu_mask", lambda: order3.append("mask"))
    hk3 = HotkeyManager(
        InputConfig(key="ctrl+alt+f5", mode="auto", suppress=True),
        on_start=lambda: (order3.append("start"), ev_s3.set()),
        on_stop=lambda: order3.append("stop"),
        on_cancel=lambda: None,
        on_esc_interrupt=lambda: None,
        is_busy_for_esc=lambda: False,
    )
    hk3._kb_listener = SimpleNamespace(suppress_event=lambda: None, stop=lambda: None)
    try:
        hk3._kb_event_filter(0x0100, SimpleNamespace(vkCode=0xA2))  # LCtrl down
        hk3._kb_event_filter(0x0104, SimpleNamespace(vkCode=0xA4))  # LAlt down
        hk3._kb_event_filter(0x0104, SimpleNamespace(vkCode=0x74))  # F5 down -> mask then start
        assert ev_s3.wait(timeout=2.0)
        assert order3 == ["mask", "start"]
        # Synthetic vkE8 mask events must never pollute _pressed_vks
        hk3._kb_event_filter(0x0100, SimpleNamespace(vkCode=0xE8))
        assert 0xE8 not in hk3._pressed_vks
        hk3._kb_event_filter(0x0105, SimpleNamespace(vkCode=0x74))  # F5 up
        hk3._kb_event_filter(0x0101, SimpleNamespace(vkCode=0xA2))  # LCtrl up before LAlt
        hk3._kb_event_filter(0x0105, SimpleNamespace(vkCode=0xA4))  # LAlt up
    finally:
        hk3.stop()


def test_paste_waits_and_releases_interfering_modifiers():
    """Regression: Ctrl+V must never be corrupted into Ctrl+Alt+V / Ctrl+Shift+V / Ctrl+Win+V."""
    from voiceflow.platform.win32 import (
        _KEYEVENTF_KEYUP,
        _VK_CONTROL,
        _VK_MENU_MASK,
        _VK_V,
        _build_ctrl_v_key_spec,
        _wait_interfering_modifiers_released,
    )

    # Clean state: 0ms wait, standard 4-event Ctrl+V
    assert _wait_interfering_modifiers_released(timeout_sec=0.2, poll_sec=0.005, probe=lambda vk: False) == []
    assert _build_ctrl_v_key_spec([]) == [
        (_VK_CONTROL, 0),
        (_VK_V, 0),
        (_VK_V, _KEYEVENTF_KEYUP),
        (_VK_CONTROL, _KEYEVENTF_KEYUP),
    ]

    # Brief Alt release during tap-to-stop: waits until Alt lifts cleanly
    polls = {"n": 0}
    def _alt_releases_soon(vk: int) -> bool:
        if vk == 0xA4:
            polls["n"] += 1
            return polls["n"] < 3
        return False
    assert _wait_interfering_modifiers_released(timeout_sec=0.2, poll_sec=0.005, probe=_alt_releases_soon) == []
    assert polls["n"] >= 3

    # Still-held Alt + Shift past timeout: emits vkE8 mask + KEYUPs before Ctrl+V
    held = _wait_interfering_modifiers_released(timeout_sec=0.015, poll_sec=0.005, probe=lambda vk: vk in (0xA4, 0xA0))
    assert held == [0xA4, 0xA0]
    spec = _build_ctrl_v_key_spec(held)
    assert spec == [
        (_VK_MENU_MASK, 0),
        (_VK_MENU_MASK, _KEYEVENTF_KEYUP),
        (0xA4, _KEYEVENTF_KEYUP),
        (0xA0, _KEYEVENTF_KEYUP),
        (_VK_CONTROL, 0),
        (_VK_V, 0),
        (_VK_V, _KEYEVENTF_KEYUP),
        (_VK_CONTROL, _KEYEVENTF_KEYUP),
    ]

    # Shift-only held: releases Shift without unnecessary vkE8 menu mask
    assert _build_ctrl_v_key_spec([0xA0]) == [
        (0xA0, _KEYEVENTF_KEYUP),
        (_VK_CONTROL, 0),
        (_VK_V, 0),
        (_VK_V, _KEYEVENTF_KEYUP),
        (_VK_CONTROL, _KEYEVENTF_KEYUP),
    ]


def test_asr_worker_exception_isolation_and_merge():
    full, delta = merge_transcript_segment("今天我们讨论语音输入延迟", "语音输入延迟优化方案", overlap=0.6)
    assert full == "今天我们讨论语音输入延迟优化方案" and delta == "优化方案"

    full0, delta0 = merge_transcript_segment("hello", "world", overlap=0.0)
    assert full0 == "hello world" and delta0 == "world"

    # Hard-cut overlap dedup picks true suffix-prefix boundary even when earlier interior words repeat
    m_ov, d_ov = merge_transcript_segment(
        "一直反馈一下，改一个版本很效率。",
        "效率非常低，一直说这个",
        overlap=0.6,
    )
    assert m_ov == "一直反馈一下，改一个版本很效率非常低，一直说这个" and d_ov == "非常低，一直说这个"

    # Cross-segment seam smoothing: dangling prepositions/verbs & long clause before '去'/'来'
    m1, d1 = merge_transcript_segment("其实。", "都没有针对我们当前的产品", overlap=0.0)
    assert m1 == "其实，都没有针对我们当前的产品" and d1 == "都没有针对我们当前的产品"
    m2, d2 = merge_transcript_segment("我觉得这个方案。", "还需要再改一下", overlap=0.0)
    assert m2 == "我觉得这个方案，还需要再改一下" and d2 == "还需要再改一下"
    m3, _ = merge_transcript_segment("还是从。", "根本上去想一下", overlap=0.0)
    assert m3 == "还是从，根本上去想一下"
    m4, _ = merge_transcript_segment("你可以用一个独立的 session。", "去执行一下测试", overlap=0.0)
    assert m4 == "你可以用一个独立的 session，去执行一下测试"
    # Genuine sentence boundaries must be preserved untouched
    m3, _ = merge_transcript_segment("代码已经提交了。", "明天开始开发。", overlap=0.0)
    assert m3 == "代码已经提交了。明天开始开发。"
    # Context prefix echo stripped safely: respects ASCII word boundaries, preserves new-sentence subjects, avoids '。。'
    m4, d4 = merge_transcript_segment("针对我们当前的产品", "我们当前的产品来优化", overlap=0.0)
    assert m4 == "针对我们当前的产品来优化" and d4 == "来优化"
    m5, _ = merge_transcript_segment("测试", "测试一下", overlap=0.0)
    assert m5 == "测试测试一下"
    assert merge_transcript_segment("open the window", "windows are open", overlap=0.0)[0] == "open the window windows are open"
    assert merge_transcript_segment("我刚装好了Python。", "Python非常好用。", overlap=0.0)[0] == "我刚装好了Python。Python非常好用。"
    assert merge_transcript_segment("这主要是因为内存泄漏。", "内存泄漏会导致程序崩溃。", overlap=0.0)[0] == "这主要是因为内存泄漏。内存泄漏会导致程序崩溃。"
    assert merge_transcript_segment("针对我们当前的产品。", "我们当前的产品。", overlap=0.0) == ("针对我们当前的产品。", "")
    assert merge_transcript_segment("针对我们当前的产品。", "我们当前的产品来优化", overlap=0.0) == ("针对我们当前的产品来优化", "来优化")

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
        chunker = VadSegmenter(vad=vad1, max_seg_sec=14.0)

        zero_block = np.zeros(800, dtype=np.float32)
        emitted_sil = []
        for _ in range(300):
            emitted_sil.extend(chunker.push(zero_block))
        tail_sil = chunker.flush()
        assert len(emitted_sil) == 0
        assert tail_sil.has_speech is False and tail_sil.samples.size == 0

    # P1-04: Verify incoming overlap belongs to the NEXT segment (not the outgoing one!)
    probs = [0.95] * 470
    seg_chunker = VadSegmenter(vad=ScriptedVad(probs), max_seg_sec=14.0, hard_overlap=0.6)
    segs = seg_chunker.push(_pcm_frames(470))
    tail = seg_chunker.flush()
    assert len(segs) == 1
    assert segs[0].overlap_sec == 0.0
    assert tail.has_speech is True and tail.overlap_sec >= 0.5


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


def test_asr_worker_fullscreen_early_unload_and_context_continuity():
    """Fullscreen 3D probe triggers early GPU unload; failing probe falls back safely; context_getter runs lazily."""
    seen_contexts = []
    fs_active = [False]

    class CtxEngine:
        name = "qwen3_asr"

        def transcribe(self, samples, *, context="", language="auto"):
            seen_contexts.append(context)
            return "其实。" if len(seen_contexts) == 1 else "都没有针对我们当前的产品"

        def update_hotwords(self, words): pass
        def close(self): pass

    # 1) Fullscreen 3D early unload vs normal desktop stay-warm
    w = AsrWorker(engine_factory=lambda *a, **kw: CtxEngine(), fullscreen_3d_probe=lambda: fs_active[0])
    try:
        w.load_engine("qwen3_asr", use_gpu=True)
        assert w.wait_ready(timeout=2.0)
        w.set_idle_unload_seconds(1800.0)  # 30 min default
        base = w._last_active
        # After 10 min normal desktop work -> stays warm!
        assert w._should_idle_unload(base + 600.0) == ""
        # When exclusive fullscreen 3D game is active after >=5 min idle -> unloads early!
        fs_active[0] = True
        w._last_fs_probe = 0.0
        assert "fullscreen 3D" in w._should_idle_unload(base + 305.0)
        # After full 30 min idle -> unloads even without fullscreen game
        fs_active[0] = False
        assert "idle" in w._should_idle_unload(base + 1805.0)

        # 2) Failing probe never crashes and falls back to normal idle timeout
        w._fullscreen_3d_probe = lambda: (_ for _ in ()).throw(RuntimeError("probe unavailable"))
        w._last_fs_probe = 0.0
        assert w._should_idle_unload(base + 600.0) == ""
        assert "idle" in w._should_idle_unload(base + 1805.0)

        # 3) Cross-segment context_getter evaluates after Chunk 1 finishes on serial worker thread
        accum = [""]
        done = threading.Event()
        pcm = np.ones(8000, dtype=np.float32) * 0.1

        def _get_ctx():
            tail = accum[0][-18:].rstrip("。")
            return f"VoiceFlow, {tail}" if tail else "VoiceFlow"

        def _on_res(res):
            accum[0], _ = merge_transcript_segment(accum[0], res.raw_segment, res.overlap)
            if res.is_final:
                done.set()

        w.submit(session_id="s-ctx", samples=pcm, overlap=0.0, is_final=False, context=_get_ctx, language="auto", cancel_event=threading.Event(), on_result=_on_res)
        w.submit(session_id="s-ctx", samples=pcm, overlap=0.0, is_final=True, context=_get_ctx, language="auto", cancel_event=threading.Event(), on_result=_on_res)
        assert done.wait(timeout=3.0)
        assert seen_contexts == ["VoiceFlow", "VoiceFlow, 其实"]
        assert accum[0] == "其实，都没有针对我们当前的产品"
    finally:
        w.stop()


def test_result_integrator_class_and_instance_calls_and_platform_boundary():
    """Section 2.2 regression: ResultIntegrator works on both class and instance calls without NameError; 2.1 boundary check."""
    import voiceflow.asr.engine as eng_mod
    from voiceflow.asr.vendor.ctc_hotword import ResultIntegrator
    from voiceflow.input import hotkey_spec
    from voiceflow.platform.win32 import is_fullscreen_3d_active

    # 2.1 boundary: OS probe lives in platform.win32 and dead format_hotkey_label is gone
    assert eng_mod.is_fullscreen_3d_active is is_fullscreen_3d_active
    assert not hasattr(hotkey_spec, "format_hotkey_label")
    tables = hotkey_spec.export_browser_hotkey_tables()
    assert tables["mod_code_map"]["ControlRight"]["token"] == "right_ctrl"
    assert tables["code_key_map"]["Space"] == "space"

    # 2.2: Class-level call (default time_key='start') with hotword replacement & overlap filtering
    sv_greedy = [
        {"text": "我", "start": 0.00},
        {"text": "用", "start": 0.12},
        {"text": "快", "start": 0.30},
        {"text": "思", "start": 0.42},
        {"text": "吧", "start": 0.72},
    ]
    sv_hotwords = [
        {
            "text": "FastAPI",
            "start": 0.28,
            "end": 0.50,
            "tokens": [{"token": "fast", "time": 0.28}, {"token": "api", "time": 0.40}],
        },
        # Overlapping hotword must be discarded
        {"text": "Other", "start": 0.35, "end": 0.60, "tokens": [{"token": "other", "time": 0.35}]},
    ]
    sv_out = ResultIntegrator.integrate(sv_greedy, sv_hotwords)
    assert "".join(x["text"] for x in sv_out) == "我用FastAPI吧"
    assert all("start" in x for x in sv_out)
    assert [x["is_hotword"] for x in sv_out] == [False, False, True, True, False]

    # 2.2: Instance call with custom time_key='timestamp' (Fun-ASR path)
    fa_integrator = ResultIntegrator(time_key="timestamp")
    fa_greedy = [
        {"text": "测", "timestamp": 0.00},
        {"text": "试", "timestamp": 0.18},
        {"text": "完", "timestamp": 0.60},
    ]
    fa_hotwords = [
        {
            "text": "VoiceFlow",
            "timestamp": 0.16,
            "end": 0.40,
            "tokens": [{"token": "voice", "time": 0.16}, {"token": "flow", "time": 0.28}],
        }
    ]
    fa_out = fa_integrator.integrate(fa_greedy, fa_hotwords)
    assert "".join(x["text"] for x in fa_out) == "测VoiceFlow完"
    assert all("timestamp" in x for x in fa_out)
    assert [x["is_hotword"] for x in fa_out] == [False, True, True, False]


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


def test_audio_capture_stereo_active_channel_selection_and_fallback(monkeypatch):
    """Stereo mic with dead/DC-offset ch0 latches onto ch1; start() prefers 2ch across rates, closes failed streams, and handles missing default device."""
    from voiceflow.audio.capture import AudioCapture, select_active_mono

    sig = np.linspace(-0.2, 0.2, 800, dtype=np.float32)
    dead_dc = np.full(800, 0.005, dtype=np.float32)  # DC-offset dead channel

    # 1) Mono & empty passthrough
    out1, ch1 = select_active_mono(sig)
    assert np.allclose(out1, sig) and ch1 == 0
    out2, ch2 = select_active_mono(sig[:, None])
    assert np.allclose(out2, sig) and ch2 == 0
    out_empty, ch_empty = select_active_mono(np.empty((0, 2), dtype=np.float32), preferred_ch=1)
    assert out_empty.size == 0 and ch_empty == 1

    # 2) DC-offset dead ch0 + live ch1 -> latches ch1 at full amplitude; stays latched during quiet frame
    out_s, latched = select_active_mono(np.column_stack([dead_dc, sig]), preferred_ch=0)
    assert np.allclose(out_s, sig) and latched == 1
    quiet_frame = np.column_stack([np.full(800, 2e-4, dtype=np.float32), np.full(800, 1e-4, dtype=np.float32)])
    _, still_latched = select_active_mono(quiet_frame, preferred_ch=latched)
    assert still_latched == 1

    # 3) Balanced stereo -> stays on ch0 (no phase cancellation)
    out_b, ch_b = select_active_mono(np.column_stack([sig, -sig]), preferred_ch=0)
    assert np.allclose(out_b, sig) and ch_b == 0

    # 4) start() tries (16000, 2) -> (48000, 2) before degrading to 1ch, and closes stream if start() fails
    attempts = []
    closed_count = [0]

    class DummyStream:
        def __init__(self, fail_start: bool):
            self.active = False
            self._fail = fail_start
        def start(self):
            if self._fail:
                raise RuntimeError("start failed")
            self.active = True
        def stop(self):
            self.active = False
        def close(self):
            closed_count[0] += 1

    def fake_input_stream(*, samplerate, blocksize, device, channels, dtype, callback, finished_callback):
        attempts.append((samplerate, channels))
        if channels == 2 and samplerate == 16000:
            return DummyStream(fail_start=True)
        return DummyStream(fail_start=False)

    monkeypatch.setattr("sounddevice.query_devices", lambda *a, **kw: {"name": "DualSense", "max_input_channels": 2})
    monkeypatch.setattr("sounddevice.InputStream", fake_input_stream)

    cap = AudioCapture()
    try:
        assert cap.start() is True
        assert attempts == [(16000, 2), (48000, 2)]
        assert closed_count[0] == 1  # Failed 16kHz 2ch stream was properly closed!

        # 5) End-to-end _callback with stereo (2400, 2) @ 48kHz downsamples active ch1 to mono 16kHz and updates level
        q = cap.begin_session()
        assert q is not None
        sig48 = np.sin(2.0 * np.pi * 440.0 * np.arange(2400, dtype=np.float32) / 48000.0) * 0.2
        cap._callback(np.column_stack([np.full(2400, 0.005, dtype=np.float32), sig48]), 2400, None, None)
        cap.end_session(q)
        chunk = q.get_nowait()
        assert chunk is not None and chunk.ndim == 1 and len(chunk) == 800
        assert float(np.sqrt(np.mean(chunk ** 2))) > 0.05
        assert cap.current_level > 0.2
    finally:
        cap.stop()

    # 6) Non-dict return from query_devices (e.g. DeviceList when no default device) never crashes with AttributeError
    monkeypatch.setattr("sounddevice.query_devices", lambda *a, **kw: [])
    monkeypatch.setattr("sounddevice.InputStream", lambda **kw: (_ for _ in ()).throw(RuntimeError("no device")))
    cap2 = AudioCapture()
    assert cap2.start() is False


def test_back_to_back_injected_keyup_rdp_keepalive_and_vad_silence_trim(monkeypatch):
    """Regressions: ignore LLKHF_INJECTED KEYUP, skip modifier wait while recording, RDP warm-hold, and VAD trim."""
    from types import SimpleNamespace
    from voiceflow.audio.capture import AudioCapture
    from voiceflow.config import InputConfig
    from voiceflow.input.hotkey import HotkeyManager
    import voiceflow.platform.win32 as win32_mod

    # 1) VoiceFlow's OWN synthetic LLKHF_INJECTED KEYUP (tagged with VOICEFLOW_SYNTHETIC_EXTRA_INFO) MUST NOT stop Take 2,
    #    while external remappers (VibeController/AHK/PowerToys with dwExtraInfo=0/None) MUST still trigger hotkeys!
    events = []
    ev_start = threading.Event()
    ev_stop = threading.Event()
    hk = HotkeyManager(
        InputConfig(key="alt_gr", mode="hold", suppress=True),
        on_start=lambda: (events.append("start"), ev_start.set()),
        on_stop=lambda: (events.append("stop"), ev_stop.set()),
        on_cancel=lambda: None,
        on_esc_interrupt=lambda: None,
        is_busy_for_esc=lambda: False,
    )
    hk._kb_listener = SimpleNamespace(suppress_event=lambda: None, stop=lambda: None)
    try:
        hk._kb_event_filter(0x0104, SimpleNamespace(vkCode=0xA5, flags=0, dwExtraInfo=None))  # Physical AltGr down
        assert ev_start.wait(timeout=2.0)
        hk._kb_event_filter(
            0x0105,
            SimpleNamespace(vkCode=0xA5, flags=0x10, dwExtraInfo=win32_mod.VOICEFLOW_SYNTHETIC_EXTRA_INFO),
        )  # VoiceFlow's own injected KEYUP from SendInput
        assert not ev_stop.wait(timeout=0.12)
        assert events == ["start"]
        hk._kb_event_filter(0x0105, SimpleNamespace(vkCode=0xA5, flags=0, dwExtraInfo=None))  # Real physical release
        assert ev_stop.wait(timeout=2.0)
        assert events == ["start", "stop"]

        # 1a) External SendInput hotkey (e.g. VibeController sending Ctrl+F5 with flags=0x10, dwExtraInfo=None) MUST work!
        ext_evs = []
        ev_ext_s = threading.Event()
        ev_ext_e = threading.Event()
        hk_ext = HotkeyManager(
            InputConfig(key="ctrl+f5", mode="auto", suppress=True),
            on_start=lambda: (ext_evs.append("start"), ev_ext_s.set()),
            on_stop=lambda: (ext_evs.append("stop"), ev_ext_e.set()),
            on_cancel=lambda: None,
            on_esc_interrupt=lambda: None,
            is_busy_for_esc=lambda: False,
        )
        hk_ext._kb_listener = SimpleNamespace(suppress_event=lambda: None, stop=lambda: None)
        try:
            hk_ext._kb_event_filter(0x0100, SimpleNamespace(vkCode=0xA2, flags=0x10, dwExtraInfo=None))
            hk_ext._kb_event_filter(0x0100, SimpleNamespace(vkCode=0x74, flags=0x10, dwExtraInfo=None))
            assert ev_ext_s.wait(timeout=2.0)
            hk_ext._kb_event_filter(0x0101, SimpleNamespace(vkCode=0x74, flags=0x10, dwExtraInfo=None))
            hk_ext._kb_event_filter(0x0101, SimpleNamespace(vkCode=0xA2, flags=0x10, dwExtraInfo=None))
            # Second tap stops toggle-locked recording
            hk_ext._kb_event_filter(0x0100, SimpleNamespace(vkCode=0xA2, flags=0x10, dwExtraInfo=0))
            hk_ext._kb_event_filter(0x0100, SimpleNamespace(vkCode=0x74, flags=0x10, dwExtraInfo=0))
            assert ev_ext_e.wait(timeout=2.0)
            assert ext_evs == ["start", "stop"]
        finally:
            hk_ext.stop()

        # 1b) Lost WM_KEYUP (Win+L / UAC / RDP disconnect): fresh KEYDOWN after >1.5s gap heals latch & starts cleanly
        events.clear()
        ev_start.clear()
        ev_stop.clear()
        hk._kb_event_filter(0x0104, SimpleNamespace(vkCode=0xA5, flags=0))
        assert ev_start.wait(timeout=2.0)
        hk._last_single_down_at = time.monotonic() - 2.0  # Simulate >1.5s elapsed with lost KEYUP
        ev_start.clear()
        hk._kb_event_filter(0x0104, SimpleNamespace(vkCode=0xA5, flags=0))
        assert ev_stop.wait(timeout=2.0) and ev_start.wait(timeout=2.0)
        assert events == ["start", "stop", "start"]
    finally:
        hk.stop()

    # 1c) Combo lost modifier WM_KEYUP heals _trigger_active + _suppress_up_vks + dispatches stop
    combo_evs = []
    ev_c_stop = threading.Event()
    phys = {0xA2, 0xA4}
    hk_c = HotkeyManager(
        InputConfig(key="ctrl+alt+f5", mode="hold", suppress=True),
        on_start=lambda: combo_evs.append("start"),
        on_stop=lambda: (combo_evs.append("stop"), ev_c_stop.set()),
        on_cancel=lambda: None,
        on_esc_interrupt=lambda: None,
        is_busy_for_esc=lambda: False,
        is_vk_down=lambda vk: vk in phys,
    )
    hk_c._kb_listener = SimpleNamespace(suppress_event=lambda: None, stop=lambda: None)
    try:
        hk_c._kb_event_filter(0x0100, SimpleNamespace(vkCode=0xA2, flags=0))
        hk_c._kb_event_filter(0x0104, SimpleNamespace(vkCode=0xA4, flags=0))
        hk_c._kb_event_filter(0x0104, SimpleNamespace(vkCode=0x74, flags=0))  # F5 down -> start
        assert hk_c._trigger_active is True
        phys.clear()  # Win+L stole KEYUPs for LCtrl/LAlt/F5
        hk_c._kb_event_filter(0x0100, SimpleNamespace(vkCode=0x41, flags=0))  # Next normal key heals state
        assert ev_c_stop.wait(timeout=2.0)
        assert hk_c._trigger_active is False and not hk_c._suppress_up_vks
        assert combo_evs == ["start", "stop"]
    finally:
        hk_c.stop()

    # 2) ClipboardPasteDeliverer skips the 350ms modifier wait when a back-to-back take is actively recording
    seen_timeouts = []
    deliv = win32_mod.ClipboardPasteDeliverer(is_recording=lambda: True)
    monkeypatch.setattr(deliv, "check_safe_paste", lambda t: (True, "ok"))
    monkeypatch.setattr(win32_mod, "_has_non_text_clipboard_format", lambda: False)
    monkeypatch.setattr(win32_mod, "get_clipboard_text", lambda: None)
    monkeypatch.setattr(win32_mod, "set_clipboard_text", lambda txt: True)
    monkeypatch.setattr(
        win32_mod,
        "_wait_interfering_modifiers_released",
        lambda timeout_sec=0.35, **kw: (seen_timeouts.append(timeout_sec), [0xA5])[1],
    )
    monkeypatch.setattr(win32_mod, "_send_ctrl_v", lambda held=None: True)
    res = deliv.deliver("hello", win32_mod.WindowSnapshot(hwnd=100, pid=200, app_name="code.exe"))
    assert res.pasted is True and seen_timeouts == [0.0]

    # 3) Universal audio reconnect, silent-stall detection, hot-plug topology sync, and virtual remote warm-hold
    import voiceflow.audio.capture as cap_mod

    cap = AudioCapture(idle_release_sec=30.0)
    cap._stream = SimpleNamespace(active=True)
    cap._running = True
    cap._started_at = time.monotonic() - 3.0  # Opened 3s ago with zero callbacks -> hung/silent driver!
    assert cap.has_live_frames is False
    assert cap.is_healthy() is False
    cap._last_callback_at = time.monotonic() - 3.5
    assert cap.has_live_frames is True
    assert cap.is_healthy() is True  # Unified 4.5s stale tolerance
    cap._last_callback_at = time.monotonic() - 5.0
    assert cap.is_healthy() is False
    # Adaptive warm-hold driven by measured cold-open latency (no hardcoded Remote Audio check); Bluetooth HFP stays 30s
    cap._cold_open_sec = 0.85
    cap._resolved_device_name = "Virtual Mic"
    assert cap._effective_idle_release_sec() == 900.0
    cap._resolved_device_name = "Headset Hands-Free AG Audio"
    assert cap._effective_idle_release_sec() == 30.0
    cap._cold_open_sec = 0.04
    cap._resolved_device_name = "USB Microphone"
    assert cap._effective_idle_release_sec() == 30.0

    # 3b) Hot-plug topology change auto-refreshes PortAudio before open & list; named-device unplug falls back to default
    refreshed = {"n": 0}
    cur_fp = [("Built-in Mic",)]
    opened_devs = []

    class OkStream:
        active = False
        def start(self): self.active = True
        def stop(self): self.active = False
        def close(self): pass

    fake_devs = [
        {"name": "Built-in Mic", "max_input_channels": 2, "hostapi": 0},
        {"name": "USB Headset", "max_input_channels": 2, "hostapi": 0},
    ]
    monkeypatch.setattr(cap_mod, "_PA_FINGERPRINT", None)
    monkeypatch.setattr(cap_mod, "_ACTIVE_STREAMS", 0)
    monkeypatch.setattr(cap_mod, "_audio_input_fingerprint", lambda: cur_fp[0])
    monkeypatch.setattr(cap_mod, "_refresh_portaudio", lambda: refreshed.__setitem__("n", refreshed["n"] + 1))
    monkeypatch.setattr("sounddevice.query_hostapis", lambda *a, **k: [{"name": "MME", "default_input_device": 0}])
    monkeypatch.setattr("sounddevice.query_devices", lambda dev=None, kind=None: fake_devs if dev is None and kind is None else fake_devs[0 if dev is None else dev])

    # First call records baseline fingerprint (0 refresh)
    assert cap_mod._sync_portaudio_devices(force=False) is False and refreshed["n"] == 0
    # User plugs in USB headset -> fingerprint changes -> refreshes PortAudio once
    cur_fp[0] = ("USB Headset", "Built-in Mic")
    assert cap_mod._sync_portaudio_devices(force=False) is True and refreshed["n"] == 1
    assert cap_mod._sync_portaudio_devices(force=False) is False and refreshed["n"] == 1

    # Named device fails open -> falls back cleanly to non-virtual default mic without needing refresh
    def _fail_named(*, device, **kw):
        opened_devs.append(device)
        if device == 1:
            raise RuntimeError("device unplugged")
        return OkStream()

    monkeypatch.setattr("sounddevice.InputStream", _fail_named)
    cap_fb = AudioCapture(device_name="USB Headset")
    assert cap_fb.start() is True
    assert 1 in opened_devs and opened_devs[-1] == 0 and cap_fb._using_fallback is True and refreshed["n"] == 1
    cap_fb.stop()

    # Same-name reconnect failure (fingerprint unchanged) -> forced refresh recovers cleanly
    before_rf = refreshed["n"]
    def _succeed_after_force(*, device, **kw):
        if refreshed["n"] == before_rf:
            raise RuntimeError("stale audio handle")
        return OkStream()

    monkeypatch.setattr("sounddevice.InputStream", _succeed_after_force)
    cap_rf = AudioCapture()
    assert cap_rf.start() is True and refreshed["n"] == before_rf + 1
    cap_rf.stop()

    # 4) Dual-threshold VadSegmenter preserves soft onset/decay envelopes (>=0.15) plus 5-frame (~160ms) pad
    class PatternVad:
        def __init__(self):
            self.idx = 0
        def reset(self):
            self.idx = 0
        def speech_prob(self, frame):
            self.idx += 1
            # Frames 29..30 soft onset (0.25), 31..45 confirmed speech (0.9), 46..47 soft tail (0.20), rest 0.05
            if 31 <= self.idx <= 45:
                return 0.9
            if self.idx in (29, 30, 46, 47):
                return 0.22
            return 0.05

    seg = VadSegmenter(vad=PatternVad(), max_seg_sec=28.0)
    assert seg.push(np.zeros(80 * 512, dtype=np.float32)) == []
    # 5) Clean single-HostAPI listing, WASAPI-first resolution, virtual-cable avoidance, and fallback reclaim
    fake_hostapis = [
        {"name": "MME", "default_input_device": 1},
        {"name": "Windows DirectSound", "default_input_device": 3},
        {"name": "Windows WASAPI", "default_input_device": 5},
        {"name": "Windows WDM-KS", "default_input_device": 7},
    ]
    multi_devs = [
        {"name": "Microsoft 声音映射器 - Input", "max_input_channels": 2, "hostapi": 0, "default_samplerate": 44100.0},
        {"name": "耳机式麦克风 (2- DualSense Wireless C", "max_input_channels": 2, "hostapi": 0, "default_samplerate": 44100.0},
        {"name": "CABLE Output (VB-Audio Virtual ", "max_input_channels": 8, "hostapi": 0, "default_samplerate": 44100.0},
        {"name": "主声音捕获驱动程序", "max_input_channels": 2, "hostapi": 1, "default_samplerate": 44100.0},
        {"name": "耳机式麦克风 (2- DualSense Wireless Controller)", "max_input_channels": 2, "hostapi": 1, "default_samplerate": 44100.0},
        {"name": "耳机式麦克风 (2- DualSense Wireless Controller)", "max_input_channels": 2, "hostapi": 2, "default_samplerate": 48000.0},
        {"name": "CABLE Output (VB-Audio Virtual Cable)", "max_input_channels": 2, "hostapi": 2, "default_samplerate": 44100.0},
        {"name": "Input ()", "max_input_channels": 2, "hostapi": 3, "default_samplerate": 44100.0},
    ]
    monkeypatch.setattr("sounddevice.query_hostapis", lambda *a, **k: fake_hostapis)
    monkeypatch.setattr("sounddevice.query_devices", lambda dev=None, kind=None: multi_devs if dev is None and kind is None else multi_devs[1 if dev is None else dev])

    listed = AudioCapture.list_input_devices()
    assert listed == [
        {"name": "耳机式麦克风 (2- DualSense Wireless Controller)", "is_default": True},
        {"name": "CABLE Output (VB-Audio Virtual Cable)", "is_default": False},
    ]

    # Named device resolves WASAPI (5) -> DirectSound (4) -> truncated MME (1)
    cap_w = AudioCapture(device_name="耳机式麦克风 (2- DualSense Wireless Controller)")
    plan = cap_w._resolve_device_plan()
    assert [idx for idx, fb in plan if not fb] == [5, 4, 1]

    # Default mode skips virtual CABLE Output when Windows temporarily defaults to it while a real mic exists
    fake_hostapis[2]["default_input_device"] = 6
    cap_def = AudioCapture(device_name="")
    assert cap_def._resolve_device_candidates()[:2] == [5, 6]
    fake_hostapis[2]["default_input_device"] = 5

    # Fallback reclaim: while healthy on fallback CABLE Output, topology change reclaims DualSense immediately
    opened_reclaim = []
    dualsense_online = [False]
    cur_fp[0] = ("CABLE Output",)
    monkeypatch.setattr(cap_mod, "_PA_FINGERPRINT", ("CABLE Output",))

    def _reclaim_stream(*, device, **kw):
        opened_reclaim.append(device)
        if device in (5, 4, 1) and not dualsense_online[0]:
            raise RuntimeError("unplugged")
        return OkStream()

    monkeypatch.setattr("sounddevice.InputStream", _reclaim_stream)
    cap_rc = AudioCapture(device_name="耳机式麦克风 (2- DualSense Wireless Controller)")
    assert cap_rc.start() is True
    assert cap_rc._using_fallback is True
    # DualSense reconnects -> fingerprint changes -> next start() reclaims WASAPI dev=5 even though fallback is healthy!
    dualsense_online[0] = True
    cur_fp[0] = ("DualSense", "CABLE Output")
    assert cap_rc.start() is True
    assert cap_rc._using_fallback is False and opened_reclaim[-1] == 5
    cap_rc.stop()


def test_x_asr_fbank_padding_and_detokenization():
    """Verify pure-NumPy KaldiFbank80, Zipformer2 length padding invariant, and CJK/Latin detokenization."""
    from voiceflow.asr.vendor.x_asr import KaldiFbank80, _pad_zipformer_features, detokenize_x_asr_tokens

    fb = KaldiFbank80()
    # 1.0s sine wave @ 16 kHz -> 100 frames x 80 finite float32 bins
    wav = (np.sin(2.0 * np.pi * 440.0 * np.arange(16000, dtype=np.float32) / 16000.0) * 0.25).astype(np.float32)
    feat = fb.extract(wav)
    assert feat.shape == (100, 80) and feat.dtype == np.float32 and np.all(np.isfinite(feat))
    assert fb.extract(np.zeros(0, dtype=np.float32)).shape == (0, 80)

    # Very short and arbitrary feature lengths pad to T >= 23 with ((T - 7) // 2) % 8 == 0
    for raw_t in (1, 7, 23, 24, 100, 255):
        padded = _pad_zipformer_features(np.zeros((raw_t, 80), dtype=np.float32))
        pt = padded.shape[0]
        assert pt >= max(raw_t, 23) and ((pt - 7) // 2) % 8 == 0

    # SentencePiece U+2581 tokens drop CJK/punctuation spaces and stray spaces before ASCII punct
    toks = ["▁我", "▁们", "▁，", "▁增", "▁加", "▁sub", "▁session", "▁和", "▁hook", "▁。"]
    assert detokenize_x_asr_tokens(toks) == "我们，增加sub session和hook。"
    assert detokenize_x_asr_tokens(["▁Yes", "▁."]) == "Yes."
    assert detokenize_x_asr_tokens([]) == ""
    # Zipformer2 feature pad uses log-zero floor (-23.02585), never high-energy 0.0
    p0 = _pad_zipformer_features(np.full((10, 80), -10.0, dtype=np.float32))
    assert float(p0[-1, 0]) < -20.0


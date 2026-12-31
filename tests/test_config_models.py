# coding: utf-8
"""Tests for configuration, model/runtime catalog, sync downloader, EvalRing, and Win32 helpers/IPC."""

from __future__ import annotations

import runpy
import sys
import threading
from unittest.mock import MagicMock
import uuid

import numpy as np
import pytest

from voiceflow.config import AppConfig, derive_engine_policy, load_config, merge_config_patch, save_config
from voiceflow.models_manager import ModelManager, build_asset_catalog
from voiceflow.platform.win32 import (
    NamedEventListener,
    format_text_for_app,
    set_windows_autostart,
    signal_named_event,
)
from voiceflow.storage.eval_ring import EvalRingStore, EvalSampleMeta


def test_asset_directories_follow_data_dir_unless_overridden(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEFLOW_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("VOICEFLOW_MODELS_DIR", raising=False)
    monkeypatch.delenv("VOICEFLOW_RUNTIME_DIR", raising=False)
    paths = runpy.run_module("voiceflow.__init__")
    assert paths["DATA_DIR"] == tmp_path
    assert paths["MODELS_DIR"] == tmp_path / "models"
    assert paths["RUNTIME_DIR"] == tmp_path / "runtime"

    monkeypatch.setenv("VOICEFLOW_MODELS_DIR", str(tmp_path / "custom models"))
    monkeypatch.setenv("VOICEFLOW_RUNTIME_DIR", str(tmp_path / "custom runtime"))
    paths = runpy.run_module("voiceflow.__init__")
    assert paths["MODELS_DIR"] == tmp_path / "custom models"
    assert paths["RUNTIME_DIR"] == tmp_path / "custom runtime"


def test_windows_autostart_uses_windowless_module_entry(tmp_path, monkeypatch):
    registry = MagicMock()
    monkeypatch.setitem(sys.modules, "winreg", registry)
    app = tmp_path / "Program Files"
    monkeypatch.setattr(sys, "executable", str(app / "python.exe"))
    assert set_windows_autostart(True)
    key = registry.OpenKey.return_value.__enter__.return_value
    registry.SetValueEx.assert_called_once_with(
        key, "VoiceFlow", 0, registry.REG_SZ, f'"{app / "pythonw.exe"}" -m voiceflow'
    )
    assert set_windows_autostart(False)
    registry.DeleteValue.assert_called_once_with(key, "VoiceFlow")


def test_config_persistence_presets_and_vulkan_catalog(tmp_path):
    cfg_path = tmp_path / "settings.json"
    cfg = AppConfig()
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded == cfg

    # Discrete GPU hardware derives GPU + 30m idle VRAM unload for Qwen3-ASR; X-ASR stays CPU-only
    assert derive_engine_policy("qwen3_asr", hw={"has_discrete_gpu": True}) == (True, 30)
    assert derive_engine_policy("fun_asr_nano", hw={"has_discrete_gpu": False}) == (False, 0)
    assert derive_engine_policy("x_asr", hw={"has_discrete_gpu": True}) == (False, 0)
    assert loaded.polish.enabled is False and loaded.polish.context_enabled is False

    # Legacy "sensevoice" and old eager VAD chunking keys migrate cleanly to x_asr + 28s whole-take ceiling
    migrated = AppConfig.from_dict({
        "asr": {
            "engine": "sensevoice",
            "use_gpu": False,
            "idle_unload_minutes": 0,
            "vad_min_seg_sec": 4.5,
            "vad_max_seg_sec": 12.0,
            "vad_silence_ms": 580,
        }
    })
    assert migrated.asr.engine == "x_asr" and migrated.asr.max_segment_sec == 28.0

    # Runtime catalog adapts CPU vs Vulkan zip URL
    cat_cpu = build_asset_catalog(tmp_path / "m", tmp_path / "r", llama_backend="cpu")
    cat_vk = build_asset_catalog(tmp_path / "m", tmp_path / "r", llama_backend="vulkan")
    assert "win-cpu-x64.zip" in cat_cpu["llama_runtime"].urls[0]
    assert "win-vulkan-x64.zip" in cat_vk["llama_runtime"].urls[0]
    assert cat_cpu["x_asr"].archive_format == "tar.bz2"

    # Missing asset detection & unified 3-row model view
    mm = ModelManager(models_dir=tmp_path / "m", runtime_dir=tmp_path / "r")
    missing = mm.missing_assets_for_config({"asr": {"engine": "qwen3_asr"}})
    assert set(missing) == {"silero_vad", "llama_runtime", "qwen3_asr"}
    assert set(mm.missing_assets_for_config({"asr": {"engine": "x_asr"}})) == {"silero_vad", "x_asr"}
    rows = mm.get_model_rows(active_engine="", recommended_engine="qwen3_asr")
    assert [r["id"] for r in rows] == ["qwen3_asr", "fun_asr_nano", "x_asr"]
    assert rows[0]["recommended"] is True and rows[0]["state"] == "not_installed" and rows[0]["download_mb"] > 1000


def test_win32_helpers_and_eval_ring_eviction(tmp_path):
    assert format_text_for_app("git status\n&& git diff", "wt.exe") == "git status && git diff"
    assert format_text_for_app("hello\r\n", "wechat.exe") == "hello"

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


def test_github_release_mirrors_and_sync_model_download(tmp_path, monkeypatch):
    """Verify official-only default URLs, opt-in env mirror override, and synchronous setup downloader."""
    from voiceflow.models_manager import _cli_main, _github_release_urls

    raw = "https://github.com/org/repo/releases/download/v1/asset.zip"
    monkeypatch.delenv("VOICEFLOW_GITHUB_MIRROR", raising=False)
    urls_default = _github_release_urls(raw)
    assert urls_default == (raw,)

    monkeypatch.setenv("VOICEFLOW_GITHUB_MIRROR", "https://mirror.example.local/")
    urls_custom = _github_release_urls(raw)
    assert urls_custom == (f"https://mirror.example.local/{raw}", raw)

    # Sync downloader skips already-installed assets and respects existing settings.json engine
    m = tmp_path / "models"
    r = tmp_path / "runtime"
    (m / "X-ASR").mkdir(parents=True)
    (m / "silero_vad.onnx").write_bytes(b"v" * 2048)
    for f in (
        "encoder-epoch-99-avg-1.int8.onnx",
        "decoder-epoch-99-avg-1.onnx",
        "joiner-epoch-99-avg-1.int8.onnx",
        "tokens.txt",
    ):
        (m / "X-ASR" / f).write_bytes(b"s" * 2048)

    cfg_path = tmp_path / "settings.json"
    save_config(merge_config_patch(AppConfig(), {"asr": {"engine": "x_asr"}}), cfg_path)

    mm = ModelManager(models_dir=m, runtime_dir=r)
    res_ready = mm.download_recommended_sync(settings_path=cfg_path)
    assert res_ready["ok"] is True and res_ready["engine"] == "x_asr" and res_ready["already_ready"] is True

    # Absent settings.json falls back to hardware recommendation; download failure returns ok=False non-blockingly
    mm_empty = ModelManager(models_dir=tmp_path / "empty_m", runtime_dir=tmp_path / "empty_r")
    monkeypatch.setattr(mm_empty, "_download_one", lambda spec, backend, on_progress_cb=None: False)
    res_hw = mm_empty.download_recommended_sync(settings_path=tmp_path / "missing_settings.json")
    assert res_hw["ok"] is False and res_hw["engine"] in ("qwen3_asr", "fun_asr_nano", "x_asr")
    monkeypatch.setattr(mm, "_download_one", lambda spec, backend, on_progress_cb=None: False)
    res_fail = mm.download_recommended_sync(model_id="qwen3_asr", settings_path=cfg_path)
    assert res_fail["ok"] is False and "qwen3_asr" in res_fail["failed"]

    with pytest.raises(ValueError):
        mm.download_recommended_sync(model_id="invalid_model", settings_path=cfg_path)
    assert _cli_main(["--model", "invalid_model", "--quiet"]) == 2

    # Staged tar.bz2 extraction validates required files and rejects path traversal
    import io, tarfile
    from voiceflow.models_manager import _safe_extract_staged

    good_tar = tmp_path / "x_asr.tar.bz2"
    with tarfile.open(good_tar, "w:bz2") as tf:
        for name in ("sub/a.onnx", "sub/tokens.txt"):
            info = tarfile.TarInfo(name=name)
            payload = b"ok-data"
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    dest = tmp_path / "extracted_x_asr"
    _safe_extract_staged(good_tar, dest, ("a.onnx", "tokens.txt"), archive_format="tar.bz2")
    assert (dest / "a.onnx").read_bytes() == b"ok-data" and (dest / "tokens.txt").is_file()

    bad_tar = tmp_path / "bad.tar.bz2"
    with tarfile.open(bad_tar, "w:bz2") as tf:
        info = tarfile.TarInfo(name="../escape.onnx")
        info.size = 4
        tf.addfile(info, io.BytesIO(b"evil"))
    with pytest.raises(RuntimeError, match="Unsafe archive path"):
        _safe_extract_staged(bad_tar, tmp_path / "bad_out", ("escape.onnx",), archive_format="tar.bz2")


def test_named_event_ipc_activate_and_quit():
    """Verify Win32 NamedEventListener wakes on activate/quit signals with zero open ports or disk files."""
    suffix = uuid.uuid4().hex[:10]
    ev_act_name = f"Local\\VoiceFlowTestActivate_{suffix}"
    ev_quit_name = f"Local\\VoiceFlowTestQuit_{suffix}"
    act_hit = threading.Event()
    quit_hit = threading.Event()

    # Non-existent event returns False cleanly
    assert signal_named_event(ev_act_name) is False

    listener = NamedEventListener({
        ev_act_name: act_hit.set,
        ev_quit_name: quit_hit.set,
    })
    listener.start()
    try:
        assert signal_named_event(ev_act_name) is True
        assert act_hit.wait(timeout=2.0)

        assert signal_named_event(ev_quit_name) is True
        assert quit_hit.wait(timeout=2.0)
    finally:
        listener.stop()

    # After stop(), handles are closed so signaling returns False
    assert signal_named_event(ev_act_name) is False


def test_startup_avoids_hardware_probe_for_persisted_config(tmp_path, monkeypatch):
    """Persisted config + installed-asset checks must not spawn hardware probing during cold start."""
    def _boom(*a, **kw):
        raise AssertionError("detect_hardware should not run on persisted startup path")

    monkeypatch.setattr("voiceflow.config.detect_hardware", _boom)
    monkeypatch.setattr("voiceflow.models_manager.detect_hardware", _boom)

    cfg = AppConfig.from_dict(AppConfig().to_dict())
    assert cfg.asr.engine == "qwen3_asr"

    mm = ModelManager(models_dir=tmp_path / "m", runtime_dir=tmp_path / "r")
    assert mm.is_installed("qwen3_asr") is False
    assert mm.is_installed("llama_runtime") is False
    assert set(mm.missing_assets_for_config(cfg.to_dict())) == {"silero_vad", "llama_runtime", "qwen3_asr"}

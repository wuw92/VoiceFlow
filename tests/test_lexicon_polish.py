# coding: utf-8
"""Tests for LexiconStore, PassiveCorrectionLearner, WorkspaceContext, sanitizer, and OpenAI polishers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time

from voiceflow.config import AppConfig, merge_config_patch
from voiceflow.input.hotkey import HotkeyStateMachine
from voiceflow.lexicon.store import LexiconStore, append_hotword_safely
from voiceflow.platform.win32 import WindowSnapshot
from voiceflow.polish.polisher import SessionPolisher
from voiceflow.polish.sanitizer import (
    clean_disfluencies,
    needs_llm_polish,
    sanitize_asr_text,
    validate_polished_output,
)


def test_lexicon_alias_guardrails_and_speculative_polisher(tmp_path):
    hot = tmp_path / "hotwords.txt"
    hot.write_text("Blurt | blast\n", encoding="utf-8")
    assert append_hotword_safely(hot, "Blurt") is False
    assert hot.read_text(encoding="utf-8").strip() == "Blurt | blast"

    # Sanitizer & Guardrails
    assert sanitize_asr_text("/sil 你好 <|zh|> 世界") == "你好 世界"
    assert sanitize_asr_text("sil") == ""
    assert clean_disfluencies("呃，你看看，慢慢来，谢谢。") == "你看看，慢慢来，谢谢。"
    assert clean_disfluencies("哎，那个，帮我看一下，嗯。") == "帮我看一下"
    assert clean_disfluencies("我觉得，哎。这个方案不能删，呃。") == "我觉得，这个方案不能删"
    assert clean_disfluencies("真的吗？嗯。") == "真的吗？"
    assert clean_disfluencies("这个方案行不行，嗯？") == "这个方案行不行？"
    assert clean_disfluencies("太离谱了，哎！") == "太离谱了！"
    assert clean_disfluencies("好啊") == "好啊"
    assert clean_disfluencies("嗯") == "嗯"
    assert clean_disfluencies("哎呀，出错了") == "哎呀，出错了"
    from voiceflow.polish.sanitizer import trim_trailing_period
    assert trim_trailing_period("今天天气不错。") == "今天天气不错"
    assert trim_trailing_period("我觉得不需要新开关，默认处理即可。") == "我觉得不需要新开关，默认处理即可"
    assert trim_trailing_period("第一句。第二句。") == "第一句。第二句。"
    assert trim_trailing_period("太好了！我们马上开始。") == "太好了！我们马上开始。"
    assert trim_trailing_period("第一行\n第二行。") == "第一行\n第二行。"
    assert trim_trailing_period("真的吗？") == "真的吗？"
    assert trim_trailing_period("太棒了！") == "太棒了！"
    assert trim_trailing_period("等等……") == "等等……"
    assert trim_trailing_period("无语。。") == "无语。。"
    assert needs_llm_polish("今天天气不错。")[0] is False
    assert needs_llm_polish("当前的App和Remote保持了最新")[0] is False
    assert needs_llm_polish("这种我建议触发review")[0] is False
    assert needs_llm_polish("I missed anything.")[0] is False
    # Clean well-punctuated medium sentences bypass LLM (including '是不是'/'而不是' without false self-correction)
    assert needs_llm_polish("我觉得当前的文档有很多重复的内容，你可以帮我看一下，它是不是可以做一些简化工作呢？")[0] is False
    assert needs_llm_polish("我觉得这个应该覆盖所有重连的场景，而不是说 RDP 啊什么的，相当于设计是否合理简洁。")[0] is False
    # Unpunctuated long run-on (>28 chars) and CJK-adjacent multi-word lowercase English still trigger LLM
    assert needs_llm_polish("这是一段超过二十八个字但是完全没有任何逗号句号的连续长句子需要标点")[0] is True
    assert needs_llm_polish("帮我看一下这个fast api路由")[0] is True
    assert needs_llm_polish("帮我看一下 fast api 路由")[0] is True
    assert needs_llm_polish("呃，今天这个 FastAPI 性能有点问题。")[0] is True
    assert clean_disfluencies("当前的App和Remote保持了最新") == "当前的 App 和 Remote 保持了最新"
    assert clean_disfluencies("这种我建议触发review") == "这种我建议触发 review"
    assert clean_disfluencies("这是第1句测试") == "这是第1句测试"
    from voiceflow.polish.sanitizer import is_filler_only
    assert is_filler_only("嗯。") is True and is_filler_only("うん。") is True and is_filler_only("好啊") is False

    # Short 2-char CJK aliases & <=5-letter English terms must not falsely corrupt everyday words
    alias_hot = tmp_path / "hotwords_alias.txt"
    alias_hot.write_text(
        "hook | 后课\ndiff | 力幅\nRust\nlint\nGraphQL | GQL\nPowerShell | power sharp ~~~ PowerSharp\nVoiceFlow\n",
        encoding="utf-8",
    )
    alias_rules = tmp_path / "rules_alias.txt"
    alias_rules.write_text("C++ = CPlusPlus\nfoo.bar=baz\n", encoding="utf-8")
    alias_store = LexiconStore(hotwords_path=alias_hot, rules_path=alias_rules)
    assert alias_store.apply("最后最后的这个好像不是。")[0] == "最后最后的这个好像不是。"
    assert alias_store.apply("几天之后的定时任务")[0] == "几天之后的定时任务"
    assert alias_store.apply("买件衣服和礼物")[0] == "买件衣服和礼物"
    assert alias_store.apply("我去 look 一下那本 book")[0] == "我去 look 一下那本 book"
    assert alias_store.apply("我 just 想 rest 一下，你 must trust linked list")[0] == "我 just 想 rest 一下，你 must trust linked list"
    assert alias_store.apply("这两种后课和新的力幅")[0] == "这两种hook和新的diff"
    # Literal rule escaping & '=' without spaces (no regex corruption on C++ or foo.bar)
    assert alias_store.apply("C++ is great and fooXbar != foo.bar")[0] == "CPlusPlus is great and fooXbar != baz"
    assert alias_store.list_polish_hotwords() == [
        "hook(误听: 后课)",
        "diff(误听: 力幅)",
        "Rust",
        "lint",
        "GraphQL(误听: GQL)",
        "PowerShell(误听: power sharp)",
        "VoiceFlow",
    ]

    ok_neg, out_neg, r_neg = validate_polished_output("不要删除生产数据库", "删除生产数据库")
    assert ok_neg is False and r_neg == "negation_dropped" and out_neg == "不要删除生产数据库"
    # Real negations ('没有'/'不是') caught while Chinese A-not-A questions ('能不能'/'要不要') are allowed
    assert validate_polished_output("这里没有测试更大的值，不是预期行为。", "这里测试了更大的值，是预期行为。")[2] == "negation_dropped"
    assert validate_polished_output("测试一下方案一能不能可行吗？", "测试一下方案一是否可行？")[0] is True
    assert validate_polished_output("我们要不要重构一下？", "我们是否要重构一下？")[0] is True
    # Natural spoken prefixes preserved when already present in raw; invented chat prefixes still rejected
    assert validate_polished_output("好的，我们开始吧。", "好的，我们开始吧。")[0] is True
    assert validate_polished_output("我们开始吧。", "好的，我们开始吧。")[2] == "chat_prefix"
    # Short stutter dedup & self-correction digit retraction pass cleanly; real digit drop still rejected
    assert validate_polished_output("可以的可以的。", "可以的。")[0] is True
    assert validate_polished_output("我们先执行方案1，不对，改成方案2吧。", "我们先执行方案 2 吧。")[0] is True
    ok_num, _, r_num = validate_polished_output("请连接端口 6016 测试", "请连接端口测试")
    assert ok_num is False and r_num == "digits_mutated"
    # Anti-translation guardrail: blocks floating->浮动, 2-letter lowercase tech acronyms (ui/pr/ci/go), and extra-EN bypass
    ok_en, out_en, r_en = validate_polished_output(
        "这里面有点多余，我们再floating直接设置不就好了吗？",
        "这里面有点多余，我们直接设置浮动不就好了吗？",
    )
    assert ok_en is False and r_en == "english_translated" and "floating" in out_en
    ok_en2, _, r_en2 = validate_polished_output("我们用 cache 和 PR 验证", "我们用缓存和 PR 验证")
    assert ok_en2 is False and r_en2 == "english_translated"
    assert validate_polished_output("你改一下ui和pr的ci配置，用go写。", "你改一下界面和拉取请求的持续集成配置，用语言写。")[2] == "english_translated"
    assert validate_polished_output("把floating改成固定值，参考api。", "把浮动改成固定值，参考API和Config。")[2] == "english_translated"
    ok_merge, out_merge, r_merge = validate_polished_output("这个 power sharp 导致 token 的 usage", "这个 PowerShell 导致 token 的 usage")
    assert ok_merge is True and r_merge == "ok" and "PowerShell" in out_merge
    ok_ok, _, r_ok = validate_polished_output("OK，我觉得这个方案很不错。", "我觉得这个方案很不错。")
    assert ok_ok is True and r_ok == "ok"
    # Clean disfluencies fixes C++/C# spacing and stray spaces before ASCII punctuation
    assert clean_disfluencies("在C++和C#里测试 Yes .") == "在 C++ 和 C# 里测试 Yes."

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

        # Finished speculative block is reused even when a short clean trailing segment arrives at key release
        provider_calls.clear()
        pol2 = SessionPolisher(
            FakeProvider(),
            cfg,
            executor=pool,
            context_getter=lambda: "",
            cancel_event=threading.Event(),
        )
        pol2.submit_segment("呃，这个润色阶段的等待时间还是有点偏长。")
        time.sleep(0.36)
        assert len(provider_calls) == 1
        out2 = pol2.finalize(tail_segment="没有问题。")
        assert out2.hit_speculative is True and len(provider_calls) == 1
        assert "等待时间还是有点偏长" in out2.final_text and "没有问题" in out2.final_text

        # Isolated trailing filler ('嗯。'/'うん。') is dropped without an extra LLM call or leftover '嗯。'
        provider_calls.clear()
        pol3 = SessionPolisher(
            FakeProvider(),
            cfg,
            executor=pool,
            context_getter=lambda: "",
            cancel_event=threading.Event(),
        )
        pol3.submit_segment("这两种其实不值得。")
        out3 = pol3.finalize(tail_segment="嗯。")
        assert len(provider_calls) == 0 and out3.final_text == "这两种其实不值得。"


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


def test_perf_stateless_polisher_seam_stitch_and_live_hud():
    """Verify stateless multi-block polishing with prev_tail continuity, boundary seam stitch, and streaming HUD."""
    from voiceflow.polish.polisher import stitch_polished_blocks
    from voiceflow.ui.hud import render_pill_image

    # 1) Cross-block boundary seam stitcher heals broken mid-word period & strips prev_tail echo
    assert stitch_polished_blocks(["然后去识别、沉淀到 context 当。", "中，我不希望手动写。"]) == "然后去识别、沉淀到 context 当中，我不希望手动写。"
    assert stitch_polished_blocks(["我们先看性能指标", "性能指标非常关键。"]) == "我们先看性能指标非常关键。"
    assert stitch_polished_blocks(["其实。", "都没有问题。"]) == "其实，都没有问题。"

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

    # 4) Out-of-order concurrent polish completion still emits strictly ordered HUD previews
    ordered_hud = []

    class ReversedDelayProvider:
        def update_hotwords(self, hotwords): pass

        def polish(self, text, *, context, cancel_event, prev_tail="", dynamic_candidates=None):
            if "第一段" in text:
                time.sleep(0.18)
            return text

        def warmup(self): pass
        def close(self): pass

    with ThreadPoolExecutor(max_workers=2) as pool:
        pol2 = SessionPolisher(
            ReversedDelayProvider(),
            cfg,
            executor=pool,
            context_getter=lambda: "",
            cancel_event=threading.Event(),
            on_polished_update=lambda txt: ordered_hud.append(txt),
        )
        pol2.submit_segment("第一段非常长的测试文本用来超过三十字阈值并故意慢一点完成验证顺序拼接。")
        pol2.submit_segment("第二段同样非常长的测试文本用来超过三十字阈值并故意先完成验证不会乱序。")
        pol2.finalize()
    assert len(ordered_hud) == 2
    assert ordered_hud[-1].index("第一段") < ordered_hud[-1].index("第二段")


def test_openai_compat_provider_real_http_polish_and_dynamic_candidates():
    """Real localhost HTTP test for OpenAICompatProvider: URL resolution, polish, HTTP error mapping, and no openai SDK."""
    import sys
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from voiceflow.polish.providers import OpenAICompatProvider, _chat_completions_url

    assert _chat_completions_url("https://api.openai.com/v1") == "https://api.openai.com/v1/chat/completions"
    assert _chat_completions_url("https://api.openai.com/v1/") == "https://api.openai.com/v1/chat/completions"
    assert _chat_completions_url("http://127.0.0.1:8080/v1/chat/completions") == "http://127.0.0.1:8080/v1/chat/completions"
    assert (
        _chat_completions_url("https://example.openai.azure.com/openai/deployments/d1?api-version=2024-06-01")
        == "https://example.openai.azure.com/openai/deployments/d1/chat/completions?api-version=2024-06-01"
    )

    received_bodies = []
    mode = {"kind": "ok"}

    class StubHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            ln = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            received_bodies.append(body)
            if mode["kind"] == "400_no_max_tokens" and "max_tokens" in body:
                err = b'{"error": {"message": "Unsupported parameter: max_tokens"}}'
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            if mode["kind"] == "401":
                self.send_response(401)
                self.end_headers()
                return
            if mode["kind"] == "404":
                self.send_response(404)
                self.end_headers()
                return
            payload = (
                b'{"ok": true}'
                if mode["kind"] == "bad_json_shape"
                else json.dumps({
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "测试 FastAPI 接口润色成功。"},
                        "finish_reason": "stop",
                    }],
                }).encode("utf-8")
            )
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
        assert "openai" not in sys.modules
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
        assert isinstance(received_bodies[-1].get("max_tokens"), int) and received_bodies[-1]["max_tokens"] >= 128

        mode["kind"] = "400_no_max_tokens"
        out_adapt = prov.polish("测试自适应参数", context="", cancel_event=threading.Event())
        assert out_adapt == "测试 FastAPI 接口润色成功。"
        assert "max_tokens" not in received_bodies[-1]
        # Subsequent request remembers _omit_max_tokens without an extra 400 round-trip
        before_n = len(received_bodies)
        assert prov.polish("二次验证", context="", cancel_event=threading.Event()) == "测试 FastAPI 接口润色成功。"
        assert len(received_bodies) == before_n + 1 and "max_tokens" not in received_bodies[-1]

        mode["kind"] = "401"
        ok, msg = prov.test_connection()
        assert ok is False and "认证失败" in msg

        mode["kind"] = "404"
        ok, msg = prov.test_connection()
        assert ok is False and "不可用" in msg

        mode["kind"] = "bad_json_shape"
        ok, msg = prov.test_connection()
        assert ok is False

        prov.close()
        prov.warmup()
        assert prov._session is None
        assert "openai" not in sys.modules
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
        caret_text="calling SileroOnnxVad inside AsyncPipeline",
    )
    terms = extract_workspace_terms(snap, max_terms=16, probe_process=True)
    assert "SileroOnnxVad" in terms and "AsyncPipeline" in terms
    assert "router_v2" in terms and "VectorEngine" in terms and "HybridIndex" in terms
    # Full Windows path prefixes in window_title must not leak parent dir/username tokens into ASR terms
    snap_path = WindowSnapshot(
        pid=0,
        app_name="code.exe",
        window_title=r"router_v2.py - C:\Users\SecretOwner\PrivateParent\VectorEngine - Visual Studio Code",
        caret_text="calling SileroOnnxVad",
    )
    path_terms = extract_workspace_terms(snap_path, max_terms=16, probe_process=False)
    assert "SecretOwner" not in path_terms and "PrivateParent" not in path_terms
    assert "VectorEngine" in path_terms and "SileroOnnxVad" in path_terms
    formatted_ctx = snap_path.format_polish_context()
    assert "窗口标题:" in formatted_ctx and "光标附近: calling SileroOnnxVad" in formatted_ctx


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
    # Rejecting promoted term must not leave orphan cross-word bigrams ('到飞') able to promote on future edits
    learner.replace_hotwords([])
    assert learner.observe_edit("c3", "发到非书群里", "发到飞书群里") == []
    assert learner.observe_edit("c4", "发到非书群里", "发到飞书群里") == []
    assert "到飞" not in store.list_hotwords() and "飞书" not in store.list_hotwords()

    assert learner.observe_edit("t1", "今天测一下微流性能", "今天测一下VoiceFlow性能") == []
    assert learner.observe_edit("t1", "今天测一下微流性能", "今天测一下VoiceFlow性能") == []  # Same take ignored
    assert "VoiceFlow" not in store.list_hotwords()

    promoted = learner.observe_edit("t2", "明天演示微流界面", "明天演示VoiceFlow界面")
    assert promoted == ["VoiceFlow"]
    assert {"text": "VoiceFlow", "auto": True} in learner.list_hotword_items()

    # Deleting via replace_hotwords marks removed terms rejected; manual re-add clears auto & rejection
    assert learner.replace_hotwords([]) == []
    assert learner.observe_edit("t3", "继续微流测试", "继续VoiceFlow测试") == []
    assert learner.observe_edit("t4", "再次微流测试", "再次VoiceFlow测试") == []
    assert "VoiceFlow" not in store.list_hotwords()

    assert learner.add_manual_hotword("VoiceFlow") == [{"text": "VoiceFlow", "auto": False}]
    assert "voiceflow" not in learner.auto_learned_keys()

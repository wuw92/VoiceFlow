# coding: utf-8
"""On-demand localhost-only Web Settings UI (unified model list, field-level patches, separate history view)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import threading
from typing import Any, Dict, Optional
from urllib.parse import urlparse
import webbrowser

from voiceflow.audio.capture import AudioCapture
from voiceflow.input.hotkey_spec import export_browser_hotkey_tables, parse_hotkey
from voiceflow.logging_setup import logger
from voiceflow.platform.win32 import set_clipboard_text
from voiceflow.polish.providers import OpenAICompatProvider

_ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

_HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<link rel="icon" type="image/png" href="/favicon.png" />
<link rel="icon" href="/favicon.ico" />
<title>VoiceFlow</title>
<style>
  :root {
    --bg: #f6f7f9; --card: #ffffff; --text: #111827; --muted: #6b7280;
    --border: #e5e7eb; --accent: #2563eb; --accent-soft: #eff6ff;
    --ok: #15803d; --ok-soft: #dcfce7; --err: #b91c1c; --err-soft: #fee2e2;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0c111d; --card: #131a29; --text: #f3f4f6; --muted: #9ca3af;
      --border: #1f2937; --accent: #3b82f6; --accent-soft: #172554;
      --ok: #4ade80; --ok-soft: rgba(34,197,94,.14); --err: #f87171; --err-soft: rgba(239,68,68,.15);
    }
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Segoe UI", "Microsoft YaHei UI", system-ui, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
  .wrap { max-width: 680px; margin: 28px auto 72px; padding: 0 20px; }
  header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 18px; }
  h1 { margin: 0; font-size: 20px; font-weight: 700; letter-spacing: -0.02em; }
  nav { display: flex; gap: 4px; background: var(--card); border: 1px solid var(--border); padding: 3px; border-radius: 10px; }
  nav button { border: none; background: transparent; color: var(--muted); padding: 5px 12px; border-radius: 7px; font-size: 13px; font-weight: 600; cursor: pointer; }
  nav button.active { background: var(--accent-soft); color: var(--accent); }
  .banner { display: none; padding: 10px 14px; border-radius: 10px; background: var(--err-soft); color: var(--err); font-size: 13px; margin-bottom: 14px; }
  .sec-title { font-size: 12px; font-weight: 700; color: var(--muted); margin: 18px 4px 8px; letter-spacing: 0.02em; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; overflow: hidden; }
  .row-item { display: flex; justify-content: space-between; align-items: center; gap: 14px; padding: 14px 18px; border-top: 1px solid var(--border); }
  .row-item:first-child { border-top: none; }
  .row-item.col { flex-direction: column; align-items: stretch; gap: 10px; }
  .title { font-size: 14px; font-weight: 600; display: flex; align-items: center; gap: 8px; }
  .desc { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .tag { font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px; background: var(--accent-soft); color: var(--accent); }
  .tag.ok { background: var(--ok-soft); color: var(--ok); }
  .tag.err { background: var(--err-soft); color: var(--err); }
  .actions { display: flex; align-items: center; gap: 8px; flex-shrink: 0; }
  button.btn { padding: 6px 12px; border-radius: 8px; border: 1px solid var(--border); background: var(--card); color: var(--text); cursor: pointer; font-weight: 600; font-size: 12px; }
  button.btn.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
  button.btn.ghost { border-color: transparent; background: transparent; color: var(--muted); }
  button.btn.ghost:hover { color: var(--text); }
  button.btn.danger { color: var(--err); }
  select, input[type=text], input[type=number], input[type=password], textarea {
    padding: 7px 10px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--bg); color: var(--text); font-size: 13px; font-family: inherit;
  }
  select { min-width: 190px; }
  .hk-box {
    min-width: 160px; padding: 7px 14px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--bg); color: var(--text); font-size: 13px; font-weight: 600;
    cursor: pointer; text-align: center; transition: .15s;
  }
  .hk-box:hover { border-color: var(--accent); }
  .hk-box.recording { border-color: var(--accent); background: var(--accent-soft); color: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft); }
  .hk-presets { display: flex; flex-wrap: wrap; gap: 6px; }
  .hk-preset {
    padding: 3px 10px; border-radius: 999px; border: 1px solid var(--border);
    background: var(--bg); color: var(--muted); font-size: 11px; font-weight: 600; cursor: pointer;
  }
  .hk-preset:hover { border-color: var(--accent); color: var(--text); }
  .hk-preset.active { border-color: var(--accent); background: var(--accent-soft); color: var(--accent); }
  .hk-warn { color: #b45309; }
  @media (prefers-color-scheme: dark) { .hk-warn { color: #fbbf24; } }
  .meter-wrap { display: flex; align-items: center; gap: 10px; width: 100%; }
  .meter { flex: 1; height: 6px; border-radius: 99px; background: var(--border); overflow: hidden; }
  .meter > i { display: block; height: 100%; width: 0%; background: var(--ok); transition: width 90ms linear; }
  .prog { width: 100px; height: 6px; border-radius: 99px; background: var(--border); overflow: hidden; }
  .prog > i { display: block; height: 100%; background: var(--accent); }
  textarea.practice { width: 100%; min-height: 58px; resize: vertical; }
  .sub-panel { padding: 14px 18px; border-top: 1px solid var(--border); background: var(--bg); }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  label.fld { display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: var(--muted); }
  .chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
  .chip { display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 999px; border: 1px solid var(--border); font-size: 12px; background: var(--card); }
  .chip button { border: none; background: none; color: var(--muted); cursor: pointer; padding: 0; font-size: 14px; line-height: 1; }
  .hist-item { padding: 12px 18px; border-top: 1px solid var(--border); }
  .hist-item:first-child { border-top: none; }
  .hist-top { display: flex; justify-content: space-between; align-items: center; font-size: 12px; color: var(--muted); }
  .hist-txt { margin-top: 5px; font-size: 14px; white-space: pre-wrap; word-break: break-word; cursor: text; user-select: text; }
  .fix-bar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-top: 10px; padding: 8px 10px; border-radius: 10px; background: var(--bg); border: 1px solid var(--accent); }
  .fix-wrong { padding: 3px 8px; border-radius: 6px; background: var(--err-soft); color: var(--err); font-size: 12px; font-weight: 600; max-width: 180px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .fix-bar input { flex: 1; min-width: 140px; padding: 5px 9px; font-size: 13px; }
  .empty { padding: 28px 18px; text-align: center; color: var(--muted); font-size: 13px; }
  .switch { position: relative; display: inline-block; width: 38px; height: 22px; flex-shrink: 0; }
  .switch input { opacity: 0; width: 0; height: 0; }
  .slider { position: absolute; inset: 0; background: var(--border); border-radius: 99px; transition: .15s; cursor: pointer; }
  .slider:before { content: ""; position: absolute; height: 16px; width: 16px; left: 3px; bottom: 3px; background: #fff; border-radius: 50%; transition: .15s; }
  .switch input:checked + .slider { background: var(--accent); }
  .switch input:checked + .slider:before { transform: translateX(16px); }
  #toast { position: fixed; bottom: 20px; right: 24px; padding: 8px 14px; border-radius: 9px; background: #111827; color: #fff; font-size: 13px; opacity: 0; transition: .2s; pointer-events: none; }
  #toast.show { opacity: 1; }
  @media (max-width: 560px) { .grid { grid-template-columns: 1fr; } .row-item { flex-direction: column; align-items: flex-start; } }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>VoiceFlow</h1>
    <nav role="tablist">
      <button id="tabSettings" class="active" onclick="showView('settings')">设置</button>
      <button id="tabHistory" onclick="showView('history')">最近听写</button>
    </nav>
  </header>

  <div class="banner" id="offlineBanner">VoiceFlow 已退出，请重新启动应用。</div>

  <!-- VIEW 1: SETTINGS -->
  <div id="viewSettings">
    <div class="sec-title">识别模型</div>
    <div class="card" id="modelList"><div class="empty">正在加载…</div></div>

    <div class="sec-title">听写</div>
    <div class="card">
      <div class="row-item col">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:12px">
          <div>
            <div class="title">快捷键</div>
            <div class="desc" id="keyHelper">按住右 Alt 说话，松开结束；也可轻按两次开始和结束。</div>
          </div>
          <button type="button" class="hk-box" id="hkRecorder" aria-label="快捷键录制" onclick="toggleHotkeyCapture()">右 Alt</button>
        </div>
        <div class="hk-presets" id="hkPresets">
          <button type="button" class="hk-preset" data-key="ctrl+win" onclick="applyHotkey('ctrl+win')">Ctrl + Win</button>
          <button type="button" class="hk-preset" data-key="right_ctrl" onclick="applyHotkey('right_ctrl')">右 Ctrl</button>
          <button type="button" class="hk-preset" data-key="f9" onclick="applyHotkey('f9')">F9</button>
          <button type="button" class="hk-preset" data-key="x2" onclick="applyHotkey('x2')">鼠标前进键</button>
          <button type="button" class="hk-preset" data-key="alt_gr" onclick="applyHotkey('alt_gr')">右 Alt</button>
        </div>
        <div class="desc hk-warn" id="keyWarn" style="display:none;margin-top:0">提示：单独使用 Alt 在管理员窗口（如网银）下无法被拦截，可能触发菜单栏导致输入法偏移；建议改用 Ctrl + Win 或 右 Ctrl。</div>
      </div>
      <div class="row-item col">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:12px">
          <div class="title">麦克风</div>
          <select id="in_device" aria-label="麦克风" onchange="patchDevice()"></select>
        </div>
        <div class="meter-wrap">
          <span class="desc" style="margin:0;white-space:nowrap">输入音量</span>
          <div class="meter" role="progressbar" aria-label="输入音量"><i id="micBar"></i></div>
          <button class="btn ghost" id="btnMicTest" onclick="toggleMicTest()">测试</button>
        </div>
      </div>
      <div class="row-item col">
        <textarea class="practice" aria-label="试听写" placeholder="点这里聚焦，按快捷键试试听写"></textarea>
      </div>
      <div class="row-item" style="cursor:pointer" onclick="toggleDrawer('vocabDrawer')">
        <div class="title">常用词</div>
        <div class="actions"><span class="desc" id="vocabCount" style="margin:0">0 个</span><span class="desc" style="margin:0">›</span></div>
      </div>
      <div class="sub-panel" id="vocabDrawer" style="display:none">
        <div style="display:flex;gap:8px">
          <input type="text" id="hwInput" placeholder="添加常用词（支持 主词 | 错词，如 VoiceFlow | voicecode）" style="flex:1" onkeydown="if(event.key==='Enter')addHotword()" />
          <button class="btn primary" onclick="addHotword()">添加</button>
        </div>
        <div class="chips" id="hwChips"></div>
      </div>
      <div class="row-item" style="cursor:pointer" onclick="toggleDrawer('polishDrawer')">
        <div>
          <div class="title">文本润色</div>
          <div class="desc" id="polishSub">关闭</div>
        </div>
        <div class="actions"><span class="desc" style="margin:0">›</span></div>
      </div>
      <div class="sub-panel" id="polishDrawer" style="display:none">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px">
          <span class="title" style="font-size:13px">启用文本润色</span>
          <label class="switch"><input type="checkbox" id="pol_enabled" onchange="patchPolishEnabled()" /><span class="slider"></span></label>
        </div>
        <div class="desc" style="margin-bottom:10px">润色时，听写文本和常用词会发送到所选服务（兼容 OpenAI 接口）。</div>
        <div class="grid">
          <label class="fld">服务地址 <input type="text" id="pol_url" placeholder="https://api.openai.com/v1" onchange="patchPolishField()" /></label>
          <label class="fld">模型名称 <input type="text" id="pol_model" placeholder="gpt-4o-mini" onchange="patchPolishField()" /></label>
          <label class="fld">密钥
            <div style="display:flex;gap:6px">
              <input type="password" id="pol_key" placeholder="可选" style="flex:1" onchange="patchPolishKey()" />
              <button class="btn" id="btnClearKey" style="display:none" onclick="clearPolishKey()">删除</button>
            </div>
          </label>
          <label class="fld">等待时间（秒） <input type="number" id="pol_timeout" step="0.5" min="1" max="15" onchange="patchPolishField()" /></label>
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;margin-top:12px;flex-wrap:wrap;gap:8px">
          <label style="display:flex;align-items:center;gap:6px;font-size:12px;color:var(--muted);cursor:pointer">
            <input type="checkbox" id="pol_ctx" onchange="patchPolishField()" /> 发送当前窗口与光标周围文本以辅助纠错
          </label>
          <div class="actions">
            <span class="desc" id="testRes" style="margin:0"></span>
            <button class="btn" onclick="testPolish()">测试连接</button>
          </div>
        </div>
      </div>
    </div>

    <div class="sec-title">通用与隐私</div>
    <div class="card">
      <div class="row-item">
        <div class="title">登录 Windows 时启动</div>
        <label class="switch"><input type="checkbox" id="ui_autostart" onchange="patchAutostart()" /><span class="slider"></span></label>
      </div>
      <div class="row-item">
        <div>
          <div class="title">保留本地录音</div>
          <div class="desc" id="evalSummary">保留最近 50 条录音</div>
        </div>
        <div class="actions">
          <button class="btn ghost danger" id="btnClearEval" onclick="clearEval()">删除所有录音</button>
          <label class="switch"><input type="checkbox" id="st_eval_enabled" onchange="patchEvalEnabled()" /><span class="slider"></span></label>
        </div>
      </div>
    </div>
  </div>

  <!-- VIEW 2: HISTORY -->
  <div id="viewHistory" style="display:none">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
      <div class="sec-title" style="margin:0">最近听写</div>
      <button class="btn ghost danger" id="btnClearHist" onclick="clearHistory()">清空</button>
    </div>
    <div class="desc" style="margin:0 4px 10px">划选或双击任意错词，可直接纠正并加入常用词库。</div>
    <div class="card" id="histList"><div class="empty">暂无听写记录</div></div>
  </div>
</div>
<div id="toast"></div>
<script>
const TOKEN = "__VF_TOKEN__";
const HK_TABLES = __VF_HK_TABLES__;
const MOD_CODE_MAP = HK_TABLES.mod_code_map;
const MOD_GROUP_ORDER = HK_TABLES.mod_group_order;
const MOD_GROUP_LABEL = HK_TABLES.mod_group_label;
const CODE_KEY_MAP = HK_TABLES.code_key_map;
let STATE = null;
let HOTWORDS = [];
let MODEL_POLL = null;
let OFFLINE = false;
let FIX_STATE = null;
let HK_CAPTURING = false;
let HK_HELD_MODS = new Map();
let HK_PEAK_MODS = new Map();

async function api(path, method="GET", body=null) {
  const opts = { method, headers: { "X-Session-Token": TOKEN } };
  if (body !== null) { opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
  const r = await fetch(path, opts);
  const data = await r.json();
  if (!r.ok || data.ok === false) throw new Error(data.error || ("HTTP " + r.status));
  return data;
}

function toast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  setTimeout(() => el.classList.remove("show"), 2000);
}

function esc(s) { return String(s||"").replace(/[&<>"]/g, m => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;"}[m])); }

function showView(v) {
  const isHist = v === "history";
  document.getElementById("viewSettings").style.display = isHist ? "none" : "";
  document.getElementById("viewHistory").style.display = isHist ? "" : "none";
  document.getElementById("tabSettings").classList.toggle("active", !isHist);
  document.getElementById("tabHistory").classList.toggle("active", isHist);
  if (isHist) refreshHistory();
}

function toggleDrawer(id) {
  const el = document.getElementById(id);
  el.style.display = el.style.display === "none" ? "" : "none";
}

function updateKeyHelper(key, label, bareAlt) {
  const shown = label || key;
  document.getElementById("keyHelper").textContent = `按住 ${shown} 说话，松开结束；也可轻按两次开始和结束。`;
  const rec = document.getElementById("hkRecorder");
  if (rec && !HK_CAPTURING) rec.textContent = shown;
  const warn = document.getElementById("keyWarn");
  if (warn) warn.style.display = bareAlt ? "" : "none";
  document.querySelectorAll("#hkPresets .hk-preset").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.key === key);
  });
}

function mapCodeToToken(code) {
  if (!code) return "";
  if (CODE_KEY_MAP[code]) return CODE_KEY_MAP[code];
  if (/^F([1-9]|1[0-9]|2[0-4])$/.test(code)) return code.toLowerCase();
  if (/^Key([A-Z])$/.test(code)) return code.slice(3).toLowerCase();
  if (/^Digit([0-9])$/.test(code)) return code.slice(5);
  return "";
}

function formatModGroups(groupsMap) {
  const ordered = Array.from(groupsMap.entries()).sort((a, b) => MOD_GROUP_ORDER[a[0]] - MOD_GROUP_ORDER[b[0]]);
  if (ordered.length === 1) return { token: ordered[0][1].token, label: ordered[0][1].label };
  return {
    token: ordered.map(x => x[0]).join("+"),
    label: ordered.map(x => MOD_GROUP_LABEL[x[0]]).join(" + "),
  };
}

function stopHotkeyCapture(restoreLabel = true) {
  if (!HK_CAPTURING) return;
  HK_CAPTURING = false;
  HK_HELD_MODS.clear();
  HK_PEAK_MODS.clear();
  window.removeEventListener("keydown", onHotkeyKeyDown, true);
  window.removeEventListener("keyup", onHotkeyKeyUp, true);
  window.removeEventListener("mousedown", onHotkeyMouseDown, true);
  window.removeEventListener("auxclick", onHotkeyAuxClick, true);
  window.removeEventListener("blur", onHotkeyBlur);
  const rec = document.getElementById("hkRecorder");
  if (rec) {
    rec.classList.remove("recording");
    if (restoreLabel && STATE) rec.textContent = STATE.hotkey_label || STATE.config.input.key;
  }
  api("/api/hotkey/capture", "POST", { active: false }).catch(() => {});
}

function toggleHotkeyCapture() {
  if (HK_CAPTURING) { stopHotkeyCapture(true); return; }
  HK_CAPTURING = true;
  HK_HELD_MODS.clear();
  HK_PEAK_MODS.clear();
  const rec = document.getElementById("hkRecorder");
  rec.classList.add("recording");
  rec.textContent = "请按下快捷键 (Esc 取消)";
  api("/api/hotkey/capture", "POST", { active: true }).catch(() => {});
  window.addEventListener("keydown", onHotkeyKeyDown, true);
  window.addEventListener("keyup", onHotkeyKeyUp, true);
  window.addEventListener("mousedown", onHotkeyMouseDown, true);
  window.addEventListener("auxclick", onHotkeyAuxClick, true);
  window.addEventListener("blur", onHotkeyBlur);
}

function onHotkeyBlur() { stopHotkeyCapture(true); }

function onHotkeyKeyDown(e) {
  if (!HK_CAPTURING) return;
  e.preventDefault();
  e.stopPropagation();
  if (e.code === "Escape") { stopHotkeyCapture(true); return; }
  const mod = MOD_CODE_MAP[e.code];
  if (mod) {
    HK_HELD_MODS.set(mod.group, mod);
    HK_PEAK_MODS.set(mod.group, mod);
    const preview = formatModGroups(HK_PEAK_MODS);
    document.getElementById("hkRecorder").textContent = preview.label + " …";
    return;
  }
  const tok = mapCodeToToken(e.code);
  if (!tok) { toast("不支持该按键"); return; }
  const ordered = Array.from(HK_HELD_MODS.keys()).sort((a, b) => MOD_GROUP_ORDER[a] - MOD_GROUP_ORDER[b]);
  const spec = ordered.length > 0 ? ordered.join("+") + "+" + tok : tok;
  stopHotkeyCapture(false);
  applyHotkey(spec);
}

function onHotkeyKeyUp(e) {
  if (!HK_CAPTURING) return;
  e.preventDefault();
  e.stopPropagation();
  const mod = MOD_CODE_MAP[e.code];
  if (!mod) return;
  HK_HELD_MODS.delete(mod.group);
  if (HK_PEAK_MODS.size >= 2) {
    const res = formatModGroups(HK_PEAK_MODS);
    stopHotkeyCapture(false);
    applyHotkey(res.token);
  } else if (HK_PEAK_MODS.size === 1 && HK_HELD_MODS.size === 0) {
    const res = formatModGroups(HK_PEAK_MODS);
    stopHotkeyCapture(false);
    applyHotkey(res.token);
  }
}

function onHotkeyMouseDown(e) {
  if (!HK_CAPTURING) return;
  if (e.button === 3 || e.button === 4) {
    e.preventDefault();
    e.stopPropagation();
    stopHotkeyCapture(false);
    applyHotkey(e.button === 3 ? "x1" : "x2");
    return;
  }
  const rec = document.getElementById("hkRecorder");
  if (e.target !== rec) stopHotkeyCapture(true);
}

function onHotkeyAuxClick(e) {
  if (HK_CAPTURING && (e.button === 3 || e.button === 4)) {
    e.preventDefault();
    e.stopPropagation();
  }
}

function renderModels(models) {
  let busy = false;
  document.getElementById("modelList").innerHTML = models.map(m => {
    let right = "";
    if (m.state === "active") {
      right = `<span class="tag ok">使用中</span>`;
    } else if (m.state === "loading") {
      busy = true;
      right = `<span class="desc" style="margin:0">正在加载…</span>`;
    } else if (m.state === "queued") {
      busy = true;
      right = `<span class="desc" style="margin:0">等待下载</span>`;
    } else if (m.state === "downloading" || m.state === "extracting") {
      busy = true;
      const lbl = m.state === "extracting" ? "正在安装…" : `${m.percent}%`;
      right = `<span class="desc" style="margin:0">${lbl}</span><div class="prog" role="progressbar" aria-valuenow="${m.percent}"><i style="width:${m.percent}%"></i></div>`;
    } else if (m.state === "installed") {
      const del = m.can_delete ? `<button class="btn ghost danger" onclick="deleteModel('${m.id}','${esc(m.title)}')">删除</button>` : "";
      right = `${del}<button class="btn" onclick="selectModel('${m.id}')">使用</button>`;
    } else if (m.state === "error" || m.state === "load_error") {
      const txt = m.state === "load_error" ? "加载失败" : "下载失败";
      right = `<span class="tag err">${txt}</span><button class="btn" onclick="selectModel('${m.id}')">重试</button>`;
    } else {
      right = `<button class="btn primary" onclick="selectModel('${m.id}')">下载并使用 · 约 ${m.download_mb} MB</button>`;
    }
    const rec = m.recommended ? `<span class="tag">推荐</span>` : "";
    return `<div class="row-item"><div><div class="title">${esc(m.title)}${rec}</div><div class="desc">${esc(m.description)}</div></div><div class="actions">${right}</div></div>`;
  }).join("");

  if (busy && !MODEL_POLL) MODEL_POLL = setInterval(pollModelsOnly, 900);
  else if (!busy && MODEL_POLL) { clearInterval(MODEL_POLL); MODEL_POLL = null; }
}

async function pollModelsOnly() {
  try {
    const d = await api("/api/models");
    renderModels(d.models);
  } catch {}
}

function renderPolishSummary(c, hasKey, degraded, errMsg) {
  const el = document.getElementById("polishSub");
  if (!c.polish.enabled) {
    el.textContent = "关闭";
    el.style.color = "";
  } else if (!c.polish.api_url) {
    el.textContent = "请填写服务地址";
    el.style.color = "var(--err)";
  } else if (degraded) {
    el.textContent = errMsg || "连接异常，已临时跳过润色";
    el.style.color = "var(--err)";
  } else {
    el.textContent = `已开启 · ${c.polish.model}`;
    el.style.color = "";
  }
  document.getElementById("btnClearKey").style.display = hasKey ? "" : "none";
  document.getElementById("pol_key").placeholder = hasKey ? "已保存" : "可选";
}

function renderHistory(items) {
  const box = document.getElementById("histList");
  document.getElementById("btnClearHist").style.display = items.length ? "" : "none";
  if (!items.length) {
    FIX_STATE = null;
    box.innerHTML = `<div class="empty">暂无听写记录</div>`;
    return;
  }
  box.innerHTML = items.map((h, i) => {
    const dt = new Date(h.timestamp * 1000).toLocaleString([], { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" });
    let statusTag = "";
    if (!h.pasted) {
      if (h.note === "uipi_elevated") statusTag = `<span class="tag" title="目标窗口以管理员权限运行，Windows 安全机制阻止自动粘贴；文本已保留在剪贴板">管理员窗口 · 已复制</span>`;
      else if (h.note === "copied") statusTag = `<span class="tag">已复制</span>`;
      else if (h.note === "incomplete") statusTag = `<span class="tag err">部分内容</span>`;
      else statusTag = `<span class="tag err">未能粘贴</span>`;
    }
    const showFix = FIX_STATE && FIX_STATE.takeId === h.take_id;
    const fixBar = showFix
      ? `<div class="fix-bar"><span class="fix-wrong" title="${esc(FIX_STATE.wrong)}">${esc(FIX_STATE.wrong)}</span><span class="desc" style="margin:0">→</span><input type="text" id="fixRightInput" placeholder="输入正确词，回车记住" onkeydown="onFixKeyDown(event)" /><button class="btn primary" onclick="saveHistFix()">记住</button><button class="btn ghost" onclick="closeHistFix()">取消</button></div>`
      : "";
    return `<div class="hist-item"><div class="hist-top"><div class="actions"><span>${dt}</span>${statusTag}</div><button class="btn ghost" onclick="copyHist(${i})">复制</button></div><div class="hist-txt" id="histTxt_${i}" onmouseup="onHistSelect(${i})" onkeyup="onHistSelect(${i})">${esc(h.final_text)}</div>${fixBar}</div>`;
  }).join("");
  if (FIX_STATE) {
    const inp = document.getElementById("fixRightInput");
    if (inp) inp.focus();
  }
}

function onHistSelect(i) {
  const el = document.getElementById(`histTxt_${i}`);
  const item = STATE?.history?.[i];
  if (!el || !item) return;
  const selObj = window.getSelection();
  if (!selObj || selObj.isCollapsed || selObj.rangeCount === 0) return;
  const range = selObj.getRangeAt(0);
  if (!el.contains(range.commonAncestorContainer)) return;
  const wrong = selObj.toString().replace(/[\r\n]+/g, " ").trim();
  if (!wrong) return;
  if (wrong.length < 2) {
    toast("请划选完整的词（至少 2 个字符）");
    return;
  }
  if (wrong.length > 40) {
    toast("请划选单个词或短语（≤40 字符）");
    return;
  }
  if (FIX_STATE && FIX_STATE.takeId === item.take_id && FIX_STATE.wrong === wrong) return;
  FIX_STATE = { idx: i, takeId: item.take_id, wrong };
  renderHistory(STATE.history || []);
}

function closeHistFix() {
  FIX_STATE = null;
  if (STATE) renderHistory(STATE.history || []);
}

function onFixKeyDown(e) {
  if (e.key === "Enter") { e.preventDefault(); saveHistFix(); }
  else if (e.key === "Escape") { e.preventDefault(); closeHistFix(); }
}

async function saveHistFix() {
  if (!FIX_STATE) return;
  const inp = document.getElementById("fixRightInput");
  const right = (inp ? inp.value : "").trim();
  if (!right) { if (inp) inp.focus(); return; }
  try {
    const res = await api("/api/history/correct", "POST", {
      take_id: FIX_STATE.takeId,
      wrong: FIX_STATE.wrong,
      right,
    });
    FIX_STATE = null;
    if (STATE) STATE.history = res.history || [];
    HOTWORDS = res.hotword_items || [];
    renderHistory(res.history || []);
    renderHotwords();
    toast(`已记住：${res.entry}`);
  } catch (e) {
    toast(e.message || "保存失败");
  }
}

function renderHotwords() {
  document.getElementById("vocabCount").textContent = `${HOTWORDS.length} 个`;
  document.getElementById("hwChips").innerHTML = HOTWORDS.map((item, i) => {
    const txt = typeof item === "string" ? item : item.text;
    return `<span class="chip">${esc(txt)}<button aria-label="删除 ${esc(txt)}" onclick="removeHotword(${i})">×</button></span>`;
  }).join("");
}

function render(d) {
  STATE = d;
  const c = d.config;
  renderModels(d.models || []);

  updateKeyHelper(c.input.key, d.hotkey_label, d.hotkey_bare_alt);

  const devSel = document.getElementById("in_device");
  const devs = d.audio_devices || [];
  const defDev = devs.find(x => x.is_default);
  const defLabel = defDev ? `系统默认（${defDev.name}）` : "系统默认麦克风";
  let opts = `<option value="">${esc(defLabel)}</option>` + devs.map(x =>
    `<option value="${esc(x.name)}">${esc(x.name)}${x.is_default ? "（默认）" : ""}</option>`
  ).join("");
  if (c.input.audio_device && !devs.some(x => x.name === c.input.audio_device)) {
    opts += `<option value="${esc(c.input.audio_device)}">${esc(c.input.audio_device)}（未连接）</option>`;
  }
  devSel.innerHTML = opts;
  devSel.value = c.input.audio_device || "";

  document.getElementById("pol_enabled").checked = c.polish.enabled;
  document.getElementById("pol_url").value = c.polish.api_url || "";
  document.getElementById("pol_model").value = c.polish.model || "gpt-4o-mini";
  document.getElementById("pol_key").value = "";
  document.getElementById("pol_timeout").value = c.polish.timeout_sec || 2.5;
  document.getElementById("pol_ctx").checked = Boolean(c.polish.context_enabled);
  renderPolishSummary(c, d.api_key_configured, d.polish_status?.degraded, d.polish_status?.error);

  document.getElementById("ui_autostart").checked = Boolean(c.ui.autostart);
  document.getElementById("st_eval_enabled").checked = Boolean(c.storage.eval_ring_enabled);
  const es = d.eval_stats;
  document.getElementById("evalSummary").textContent = `保留最近 ${es.max_items} 条录音 · 已使用 ${es.size_mb} MB（${es.count} 条）`;
  document.getElementById("btnClearEval").style.display = es.count > 0 ? "" : "none";

  HOTWORDS = d.hotword_items || [];
  renderHotwords();
  renderHistory(d.history || []);
}

async function sendPatch(patch) {
  try {
    const d = await api("/api/settings", "POST", patch);
    STATE.config = d.config;
    STATE.hotkey_label = d.hotkey_label;
    STATE.hotkey_bare_alt = d.hotkey_bare_alt;
    STATE.api_key_configured = d.api_key_configured;
    updateKeyHelper(d.config.input.key, d.hotkey_label, d.hotkey_bare_alt);
    renderPolishSummary(d.config, d.api_key_configured, d.polish_status?.degraded, d.polish_status?.error);
    return true;
  } catch (e) {
    toast(e.message || "保存失败");
    if (STATE) updateKeyHelper(STATE.config.input.key, STATE.hotkey_label, STATE.hotkey_bare_alt);
    return false;
  }
}

async function applyHotkey(key) {
  const ok = await sendPatch({ input: { key } });
  if (ok) toast("快捷键已更新");
}
function patchDevice() {
  sendPatch({ input: { audio_device: document.getElementById("in_device").value } });
}
let MIC_TESTING = false;
function updateMicTestBtn(active) {
  MIC_TESTING = Boolean(active);
  const btn = document.getElementById("btnMicTest");
  if (btn) btn.textContent = MIC_TESTING ? "停止" : "测试";
}
async function toggleMicTest() {
  try {
    const r = await api("/api/audio/test", "POST", { active: !MIC_TESTING });
    updateMicTestBtn(r.active);
    if (!r.active) document.getElementById("micBar").style.width = "0%";
  } catch (e) {
    toast(e.message || "无法打开麦克风");
  }
}
function patchAutostart() {
  sendPatch({ ui: { autostart: document.getElementById("ui_autostart").checked } });
}
function patchEvalEnabled() {
  sendPatch({ storage: { eval_ring_enabled: document.getElementById("st_eval_enabled").checked } });
}
function patchPolishEnabled() {
  document.getElementById("testRes").textContent = "";
  sendPatch({ polish: { enabled: document.getElementById("pol_enabled").checked } });
}
function patchPolishField() {
  document.getElementById("testRes").textContent = "";
  sendPatch({
    polish: {
      api_url: document.getElementById("pol_url").value.trim(),
      model: document.getElementById("pol_model").value.trim() || "gpt-4o-mini",
      timeout_sec: Number(document.getElementById("pol_timeout").value || 2.5),
      context_enabled: document.getElementById("pol_ctx").checked,
    },
  });
}
function patchPolishKey() {
  const k = document.getElementById("pol_key").value.trim();
  if (!k) return;
  document.getElementById("pol_key").value = "";
  sendPatch({ polish: { api_key: k } });
}
function clearPolishKey() {
  sendPatch({ polish: { api_key: "" } });
}

async function selectModel(id) {
  try {
    const r = await api("/api/models/select", "POST", { id });
    renderModels(r.models);
  } catch (e) {
    toast("切换模型失败");
  }
}
async function deleteModel(id, title) {
  if (!confirm(`确定删除已下载的 ${title} 模型文件吗？`)) return;
  try {
    const r = await api("/api/models/delete", "POST", { id });
    renderModels(r.models);
  } catch (e) {
    toast("无法删除当前使用中的模型");
  }
}
async function testPolish() {
  const el = document.getElementById("testRes");
  el.style.color = "var(--muted)";
  el.textContent = "正在测试…";
  try {
    const r = await api("/api/polish/test", "POST", {
      api_url: document.getElementById("pol_url").value.trim(),
      model: document.getElementById("pol_model").value.trim(),
      api_key: document.getElementById("pol_key").value.trim(),
      timeout_sec: Number(document.getElementById("pol_timeout").value || 2.5),
    });
    el.style.color = r.connected ? "var(--ok)" : "var(--err)";
    el.textContent = r.message;
  } catch {
    el.style.color = "var(--err)";
    el.textContent = "连接失败";
  }
}
async function addHotword() {
  const inp = document.getElementById("hwInput");
  const v = inp.value.trim(); if (!v) return;
  inp.value = "";
  const res = await api("/api/hotwords/add", "POST", { term: v });
  HOTWORDS = res.hotword_items || [];
  renderHotwords();
}
async function removeHotword(idx) {
  HOTWORDS.splice(idx, 1);
  const lines = HOTWORDS.map(item => typeof item === "string" ? item : item.text);
  const res = await api("/api/hotwords", "POST", { hotwords: lines });
  HOTWORDS = res.hotword_items || [];
  renderHotwords();
}
async function refreshHistory() {
  try {
    const d = await api("/api/history");
    const items = d.history || [];
    if (STATE) STATE.history = items;
    renderHistory(items);
  } catch {}
}
async function copyHist(i) {
  const txt = STATE?.history?.[i]?.final_text || "";
  if (!txt) return;
  await api("/api/copy", "POST", { text: txt });
  toast("已复制");
}
async function clearHistory() {
  if (!confirm("确定清空所有最近听写记录吗？")) return;
  await api("/api/history/clear", "POST", {});
  STATE.history = [];
  renderHistory([]);
  toast("已清空");
}
async function clearEval() {
  if (!confirm("确定删除所有本地保存的录音文件吗？")) return;
  const r = await api("/api/eval/clear", "POST", {});
  const es = r.eval_stats;
  document.getElementById("evalSummary").textContent = `保留最近 ${es.max_items} 条录音 · 已使用 ${es.size_mb} MB（${es.count} 条）`;
  document.getElementById("btnClearEval").style.display = es.count > 0 ? "" : "none";
  toast("已删除");
}

let LAST_HIST_VER = -1;
setInterval(async () => {
  if (document.hidden || OFFLINE) return;
  try {
    const r = await api("/api/audio/level");
    document.getElementById("micBar").style.width = Math.min(100, Math.round((r.level || 0) * 100)) + "%";
    if (typeof r.mic_active === "boolean") updateMicTestBtn(r.mic_active);
    if (typeof r.history_ver === "number" && LAST_HIST_VER !== -1 && r.history_ver !== LAST_HIST_VER && !FIX_STATE) {
      refreshHistory();
    }
    if (typeof r.history_ver === "number") LAST_HIST_VER = r.history_ver;
  } catch {
    OFFLINE = true;
    document.getElementById("offlineBanner").style.display = "block";
  }
}, 220);

if (location.hash === "#history") showView("history");
api("/api/state").then(render).catch(() => {
  OFFLINE = true;
  document.getElementById("offlineBanner").style.display = "block";
});
</script>
</body>
</html>
"""


class SettingsWebServer:
    """On-demand localhost-only HTTP server with CSRF token guard and masked API keys."""

    def __init__(self, controller):
        self._ctl = controller
        self.token = secrets.token_urlsafe(24)
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def _masked_config_dict(self) -> tuple[Dict[str, Any], bool]:
        cfg = self._ctl.config
        cfg_dict = cfg.to_dict()
        has_key = bool((cfg.polish.api_key or "").strip())
        cfg_dict["polish"]["api_key"] = ""
        return cfg_dict, has_key

    def _polish_status(self) -> Dict[str, Any]:
        prov = self._ctl.active_provider
        return prov.status() if prov is not None else {"degraded": False, "error": ""}

    def _hotkey_meta(self, raw_key: str) -> Dict[str, Any]:
        try:
            spec = parse_hotkey(raw_key)
            return {"hotkey_label": spec.label, "hotkey_bare_alt": spec.is_bare_alt}
        except ValueError:
            return {"hotkey_label": str(raw_key or ""), "hotkey_bare_alt": False}

    def _hotword_items(self) -> list[Dict[str, Any]]:
        return [{"text": w} for w in self._ctl.lexicon.list_hotwords()]

    def _build_state(self) -> Dict[str, Any]:
        cfg_dict, has_key = self._masked_config_dict()
        return {
            "ok": True,
            "config": cfg_dict,
            **self._hotkey_meta(cfg_dict["input"]["key"]),
            "api_key_configured": has_key,
            "polish_status": self._polish_status(),
            "audio_devices": AudioCapture.list_input_devices(),
            "models": self._ctl.list_model_rows(),
            "history": self._ctl.history.list_items(),
            "hotword_items": self._hotword_items(),
            "eval_stats": self._ctl.eval_ring.stats(),
        }

    def start(self) -> str:
        with self._lock:
            if self._server is not None:
                port = self._server.server_address[1]
                return f"http://127.0.0.1:{port}/"

            parent = self

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, fmt, *args):
                    logger.debug(f"[SettingsWeb] {fmt % args}")

                def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
                    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

                def _auth_ok(self) -> bool:
                    return self.headers.get("X-Session-Token") == parent.token

                def _read_json(self) -> Dict[str, Any]:
                    ln = int(self.headers.get("Content-Length") or 0)
                    raw = self.rfile.read(ln) if ln > 0 else b"{}"
                    return json.loads(raw.decode("utf-8"))

                def do_GET(self):
                    route = urlparse(self.path).path
                    if route == "/":
                        hk_json = json.dumps(export_browser_hotkey_tables(), ensure_ascii=False)
                        html = (
                            _HTML_PAGE
                            .replace("__VF_TOKEN__", parent.token)
                            .replace("__VF_HK_TABLES__", hk_json)
                            .encode("utf-8")
                        )
                        self.send_response(200)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Content-Length", str(len(html)))
                        self.end_headers()
                        self.wfile.write(html)
                        return
                    if route in ("/favicon.png", "/favicon.ico"):
                        fname = "voiceflow.png" if route.endswith(".png") else "voiceflow.ico"
                        ctype = "image/png" if route.endswith(".png") else "image/x-icon"
                        asset = _ASSETS_DIR / fname
                        if not asset.is_file():
                            self.send_error(404)
                            return
                        data = asset.read_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Cache-Control", "public, max-age=86400")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return
                    if not self._auth_ok():
                        self._send_json(403, {"ok": False, "error": "Invalid session token"})
                        return
                    if route == "/api/state":
                        self._send_json(200, parent._build_state())
                        return
                    if route == "/api/models":
                        self._send_json(200, {"ok": True, "models": parent._ctl.list_model_rows()})
                        return
                    if route == "/api/history":
                        self._send_json(200, {"ok": True, "history": parent._ctl.history.list_items()})
                        return
                    if route == "/api/audio/level":
                        self._send_json(200, {
                            "ok": True,
                            "level": round(parent._ctl.get_audio_level(), 3),
                            "mic_active": bool(parent._ctl.is_mic_active()),
                            "history_ver": parent._ctl.history.version,
                        })
                        return
                    self.send_error(404)

                def do_POST(self):
                    if not self._auth_ok():
                        self._send_json(403, {"ok": False, "error": "Invalid session token"})
                        return
                    route = urlparse(self.path).path
                    try:
                        body = self._read_json()
                        if not isinstance(body, dict):
                            self._send_json(400, {"ok": False, "error": "Expected JSON object"})
                            return
                        if route == "/api/settings":
                            asr_patch = body.get("asr")
                            if isinstance(asr_patch, dict) and "engine" in asr_patch:
                                req_eng = str(asr_patch["engine"]).lower()
                                if req_eng != parent._ctl.config.asr.engine and not parent._ctl.model_manager.asr_assets_ready(req_eng):
                                    self._send_json(400, {"ok": False, "error": f"Model not installed: {req_eng}"})
                                    return
                            inp = body.get("input")
                            if isinstance(inp, dict) and "key" in inp:
                                spec = parse_hotkey(str(inp["key"]))
                                body = {**body, "input": {**inp, "key": spec.canonical}}
                            parent._ctl.patch_config(body)
                            cfg_dict, has_key = parent._masked_config_dict()
                            self._send_json(200, {
                                "ok": True,
                                "config": cfg_dict,
                                **parent._hotkey_meta(cfg_dict["input"]["key"]),
                                "api_key_configured": has_key,
                                "polish_status": parent._polish_status(),
                            })
                        elif route == "/api/hotkey/capture":
                            parent._ctl.set_hotkey_capture_mode(bool(body.get("active", False)))
                            self._send_json(200, {"ok": True})
                        elif route == "/api/audio/test":
                            want = bool(body.get("active", True))
                            active = parent._ctl.set_mic_test(want)
                            self._send_json(200, {"ok": True, "active": active})
                        elif route == "/api/models/select":
                            mid = str(body.get("id", ""))
                            res = parent._ctl.select_or_install_model(mid)
                            self._send_json(200, {"ok": True, **res, "models": parent._ctl.list_model_rows()})
                        elif route == "/api/models/delete":
                            mid = str(body.get("id", ""))
                            ok = parent._ctl.delete_inactive_model(mid)
                            self._send_json(200 if ok else 400, {"ok": ok, "models": parent._ctl.list_model_rows()})
                        elif route == "/api/polish/test":
                            saved_url = parent._ctl.config.polish.api_url
                            req_url = str(body.get("api_url", "")).strip()
                            url = req_url or saved_url
                            model = str(body.get("model", "")).strip() or parent._ctl.config.polish.model
                            req_key = str(body.get("api_key", "")).strip()
                            # Never leak saved API key to a different host when testing an unsaved endpoint
                            same_host = (not req_url) or (
                                (urlparse(req_url).hostname or "").lower() == (urlparse(saved_url).hostname or "").lower()
                            )
                            key = req_key or (parent._ctl.config.polish.api_key if same_host else "")
                            timeout = float(body.get("timeout_sec", parent._ctl.config.polish.timeout_sec) or 2.5)
                            prov = OpenAICompatProvider(model=model, api_url=url, api_key=key, timeout_sec=timeout)
                            try:
                                ok, msg = prov.test_connection()
                            finally:
                                prov.close()
                            self._send_json(200, {"ok": True, "connected": ok, "message": msg})
                        elif route == "/api/hotwords/add":
                            parent._ctl.lexicon.add_hotword(str(body.get("term", "")))
                            self._send_json(200, {"ok": True, "hotword_items": parent._hotword_items()})
                        elif route == "/api/hotwords":
                            parent._ctl.lexicon.save_hotwords(list(body.get("hotwords") or []))
                            self._send_json(200, {"ok": True, "hotword_items": parent._hotword_items()})
                        elif route == "/api/history/correct":
                            res = parent._ctl.correct_history_term(
                                str(body.get("take_id", "")),
                                str(body.get("wrong", "")),
                                str(body.get("right", "")),
                            )
                            self._send_json(200, {"ok": True, **res})
                        elif route == "/api/history/clear":
                            parent._ctl.history.clear()
                            self._send_json(200, {"ok": True})
                        elif route == "/api/eval/clear":
                            parent._ctl.eval_ring.clear()
                            self._send_json(200, {"ok": True, "eval_stats": parent._ctl.eval_ring.stats()})
                        elif route == "/api/copy":
                            ok = set_clipboard_text(str(body.get("text", "")))
                            self._send_json(200, {"ok": ok})
                        else:
                            self.send_error(404)
                    except Exception as e:
                        self._send_json(400, {"ok": False, "error": str(e)})

            self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True, name="vf-settings-web")
            self._thread.start()
            port = self._server.server_address[1]
            url = f"http://127.0.0.1:{port}/"
            logger.info(f"[SettingsWeb] Started on {url}")
            return url

    def open_in_browser(self, anchor: str = "") -> str:
        url = self.start() + anchor
        webbrowser.open(url)
        return url

    def stop(self) -> None:
        with self._lock:
            if self._server is not None:
                try:
                    self._server.shutdown()
                    self._server.server_close()
                except Exception:
                    pass
                self._server = None

# coding: utf-8
"""Ephemeral per-dictation workspace & window context term extractor (use-once, never pollutes hotwords.txt)."""

from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path
import re
import threading
import time
from typing import Iterable, List, Optional, Tuple

import psutil

from voiceflow.logging_setup import logger
from voiceflow.platform.win32 import WindowSnapshot

_WORKSPACE_APPS = {
    "code.exe", "code - insiders.exe", "cursor.exe", "windsurf.exe", "devenv.exe",
    "pycharm64.exe", "idea64.exe", "rider64.exe", "goland64.exe", "clion64.exe", "webstorm64.exe",
    "zed.exe", "sublime_text.exe", "notepad++.exe",
    "windowsterminal.exe", "wt.exe", "pwsh.exe", "powershell.exe", "cmd.exe",
    "wezterm-gui.exe", "alacritty.exe", "tabby.exe", "mintty.exe",
}
_SHELL_NAMES = {"pwsh.exe", "powershell.exe", "cmd.exe", "bash.exe", "zsh.exe", "wsl.exe"}

_WIN_PATH_RE = re.compile(r"([A-Za-z]:\\[^\r\n\"'<>|*?|]+?)(?=\s+[-—|]\s+|\s*$)")
_IDENT_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_.\-]{1,31}\b")
_CAMEL_OR_TECH_RE = re.compile(r"(?:[a-z][A-Z]|[A-Z]{2,}|[_\-.]|\d)")

_GENERIC_WORDS = {
    # English function / OS / app words
    "the", "and", "for", "with", "that", "this", "from", "have", "not", "are", "was", "were",
    "your", "you", "can", "will", "all", "new", "open", "edit", "view", "file", "help", "tab",
    "com", "org", "net", "exe", "dll", "txt", "json", "yaml", "yml", "toml", "ini", "log",
    "http", "https", "www", "html", "css", "xml", "pdf", "png", "jpg", "svg", "zip",
    "windows", "microsoft", "google", "chrome", "edge", "firefox", "mozilla", "visual", "studio",
    "code", "cursor", "terminal", "powershell", "administrator", "untitled", "settings", "home",
    "github", "pull", "request", "issues", "issue", "commit", "commits", "branch", "page",
    # Generic repo directories / filenames / git branches
    "src", "lib", "libs", "bin", "obj", "out", "pkg", "cmd", "app", "apps", "core", "common",
    "util", "utils", "helper", "helpers", "config", "configs", "data", "docs", "doc", "test",
    "tests", "spec", "specs", "scripts", "script", "tools", "tool", "assets", "static", "public",
    "build", "dist", "target", "vendor", "third_party", "node_modules", "venv", "pycache",
    "readme", "license", "changelog", "contributing", "makefile", "dockerfile", "gitignore",
    "pyproject", "package", "setup", "index", "main", "master", "develop", "dev", "release",
    "feat", "feature", "fix", "hotfix", "chore", "refactor", "heads", "refs", "origin", "head",
    "users", "user", "desktop", "documents", "downloads", "appdata", "local", "roaming", "temp",
}

_SKIP_ROOT_PARTS = {
    "windows", "system32", "syswow64", "program files", "program files (x86)", "programdata",
}

_CACHE_LOCK = threading.Lock()
_CACHE_TTL_SEC = 30.0
_CACHE_MAX = 16
_CACHE: "OrderedDict[Tuple[int, str, str], Tuple[float, Tuple[str, ...]]]" = OrderedDict()


def _is_high_signal_term(tok: str, *, allow_lowercase: bool = False) -> bool:
    t = tok.strip(".-_/")
    if len(t) < 2 or len(t) > 32:
        return False
    low = t.lower()
    if low in _GENERIC_WORDS:
        return False
    if t.isdigit():
        return False
    # 2-char terms only if all-caps acronym (e.g. UI, PR, AI, IO, DB, OS, KV)
    if len(t) == 2:
        return t.isupper() and t.isalpha()
    # 3+ chars: accept technical/capitalized/snake/hyphenated tokens; lowercase only from repo/branch names
    if _CAMEL_OR_TECH_RE.search(t) or t[0].isupper():
        return True
    return allow_lowercase and len(t) >= 4


def _extract_tokens_from_text(
    text: str,
    out: List[str],
    seen: set[str],
    limit: int,
    *,
    allow_lowercase: bool = False,
) -> None:
    if not text or len(out) >= limit:
        return
    for m in _IDENT_RE.finditer(text):
        raw = m.group(0).strip(".-_")
        if not raw:
            continue
        # Strip common file extensions like .py / .rs / .ts so "settings_web.py" yields "settings_web"
        if "." in raw:
            stem, ext = raw.rsplit(".", 1)
            if ext.lower() in {"py", "pyw", "ts", "tsx", "js", "jsx", "rs", "go", "cpp", "hpp", "cc", "h", "c", "cs", "java", "md", "json", "toml", "yaml", "yml", "sh", "ps1", "bat", "sql"} and len(stem) >= 2:
                raw = stem
        low = raw.lower()
        if low in seen or not _is_high_signal_term(raw, allow_lowercase=allow_lowercase):
            continue
        seen.add(low)
        out.append(raw)
        if len(out) >= limit:
            return


def _is_safe_workspace_dir(path: Path) -> bool:
    try:
        resolved = path.resolve()
        if not resolved.is_dir():
            return False
        # Skip drive roots (C:\) and user home root itself
        if resolved.parent == resolved:
            return False
        home = Path.home().resolve()
        if resolved == home:
            return False
        parts_low = {p.lower() for p in resolved.parts}
        if parts_low & _SKIP_ROOT_PARTS:
            return False
        return True
    except Exception:
        return False


def _resolve_workspace_dir(pid: int, app_name: str, window_title: str) -> Optional[Path]:
    # 1) Explicit Windows path in window title (e.g. "PowerShell - C:\src\VoiceFlow")
    for m in _WIN_PATH_RE.finditer(window_title or ""):
        cand = Path(m.group(1).strip().rstrip("\\"))
        if _is_safe_workspace_dir(cand):
            return cand
        if cand.is_file() and _is_safe_workspace_dir(cand.parent):
            return cand.parent

    # 2) Process CWD (for terminals like WindowsTerminal, inspect child shell process)
    if pid <= 0:
        return None
    try:
        proc = psutil.Process(pid)
        candidates: List[psutil.Process] = []
        if app_name in ("windowsterminal.exe", "wt.exe", "conhost.exe"):
            for child in proc.children(recursive=True)[:12]:
                try:
                    if (child.name() or "").lower() in _SHELL_NAMES:
                        candidates.append(child)
                except Exception:
                    continue
        candidates.append(proc)
        for p in candidates:
            try:
                cwd = Path(p.cwd())
                if _is_safe_workspace_dir(cwd):
                    return cwd
            except Exception:
                continue
    except Exception:
        pass
    return None


def extract_terms_from_directory(root: Path, max_terms: int = 12) -> List[str]:
    """
    Fast (<2ms) non-recursive scan of a workspace root:
    - Repository/folder name
    - Current git branch name tokens (single 128-byte .git/HEAD read)
    - Top-level non-hidden file & subfolder stems (capped at 48 entries)
    """
    if not _is_safe_workspace_dir(root):
        return []
    out: List[str] = []
    seen: set[str] = set()

    _extract_tokens_from_text(root.name, out, seen, max_terms, allow_lowercase=True)

    # Read .git/HEAD (handles both standard .git dir and git worktree pointer file)
    git_entry = root / ".git"
    try:
        head_file: Optional[Path] = None
        if git_entry.is_dir():
            head_file = git_entry / "HEAD"
        elif git_entry.is_file():
            ptr = git_entry.read_text(encoding="utf-8", errors="ignore").strip()
            if ptr.lower().startswith("gitdir:"):
                gdir = Path(ptr.split(":", 1)[1].strip())
                if not gdir.is_absolute():
                    gdir = (root / gdir).resolve()
                head_file = gdir / "HEAD"
        if head_file is not None and head_file.is_file():
            head_txt = head_file.read_text(encoding="utf-8", errors="ignore")[:160].strip()
            if head_txt.startswith("ref:"):
                branch = head_txt.split("refs/heads/", 1)[-1]
                for seg in re.split(r"[/\-_]+", branch):
                    _extract_tokens_from_text(seg, out, seen, max_terms, allow_lowercase=True)
    except Exception:
        pass

    # Single non-recursive os.scandir capped at 48 entries
    try:
        with os.scandir(root) as it:
            for idx, entry in enumerate(it):
                if idx >= 48 or len(out) >= max_terms:
                    break
                name = entry.name
                if not name or name.startswith("."):
                    continue
                _extract_tokens_from_text(name, out, seen, max_terms, allow_lowercase=True)
    except Exception as e:
        logger.debug(f"[WorkspaceContext] scandir failed for {root}: {e}")

    return out[:max_terms]


def extract_workspace_terms(
    snapshot: WindowSnapshot,
    *,
    max_terms: int = 16,
    probe_process: bool = True,
) -> List[str]:
    """
    Extract ephemeral per-dictation domain/technical terms from foreground window + caret + workspace.
    Cached per (pid, window_title, caret_prefix) for 30s so repeated dictations cost ~0ms.
    """
    caret_key = (snapshot.cursor_context or "")[:80]
    cache_key = (snapshot.pid, snapshot.window_title or "", caret_key)
    now = time.monotonic()
    if probe_process:
        with _CACHE_LOCK:
            hit = _CACHE.get(cache_key)
            if hit is not None and (now - hit[0]) < _CACHE_TTL_SEC:
                _CACHE.move_to_end(cache_key)
                return list(hit[1][:max_terms])

    out: List[str] = []
    seen: set[str] = set()

    # Priority 1: caret-adjacent identifiers (highest local relevance)
    _extract_tokens_from_text(snapshot.cursor_context, out, seen, max_terms)

    # Priority 2: foreground window title (strip full Windows path prefix so usernames/Temp dirs don't crowd out repo terms)
    title_clean = _WIN_PATH_RE.sub(lambda m: Path(m.group(1).strip().rstrip("\\")).name, snapshot.window_title or "")
    _extract_tokens_from_text(title_clean, out, seen, max_terms)

    # Priority 3: IDE / terminal workspace directory + branch (async background probe)
    app_low = (snapshot.app_name or "").lower()
    if probe_process and len(out) < max_terms and (app_low in _WORKSPACE_APPS or _WIN_PATH_RE.search(snapshot.window_title or "")):
        ws_dir = _resolve_workspace_dir(snapshot.pid, app_low, snapshot.window_title)
        if ws_dir is not None:
            for term in extract_terms_from_directory(ws_dir, max_terms=max_terms - len(out)):
                low = term.lower()
                if low not in seen:
                    seen.add(low)
                    out.append(term)

    result = out[:max_terms]
    if probe_process:
        with _CACHE_LOCK:
            _CACHE[cache_key] = (now, tuple(result))
            _CACHE.move_to_end(cache_key)
            while len(_CACHE) > _CACHE_MAX:
                _CACHE.popitem(last=False)
    return result


def format_asr_context(terms: Iterable[str], max_terms: int = 16) -> str:
    cleaned = [t.strip() for t in terms if (t or "").strip()]
    return " ".join(cleaned[:max_terms])

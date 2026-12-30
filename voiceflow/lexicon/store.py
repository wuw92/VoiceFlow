# coding: utf-8
"""Thread-safe hotwords & replacement rules store with atomic persistence and watchdog hot-reload."""

from __future__ import annotations

import re
from pathlib import Path
import threading
import time
from typing import Callable, List, Optional, Tuple

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from voiceflow import DATA_DIR
from voiceflow.lexicon.hot_phoneme import PhonemeCorrector
from voiceflow.lexicon.hot_rule import RuleCorrector
from voiceflow.logging_setup import logger

DEFAULT_HOTWORDS_PATH = DATA_DIR / "hotwords.txt"
DEFAULT_RULES_PATH = DATA_DIR / "rules.txt"
_NUM_SEQ_RE = re.compile(r"\d+(?:\.\d+)*")


def parse_hotword_primary(line: str) -> str:
    """Extract primary canonical word before '|' alias or '~~~' blacklist marker."""
    s = line.strip()
    if not s or s.startswith("#"):
        return ""
    for sep in ("|", "~~~"):
        if sep in s:
            s = s.split(sep, 1)[0].strip()
    return s


def _sanitize_hotword_token(raw: str) -> str:
    s = (raw or "").replace("\r", " ").replace("\n", " ").replace("|", " ").replace("~~~", " ")
    return " ".join(s.split()).strip()


def upsert_hotword_safely(path: Path, primary: str, alias: str = "", *, max_aliases: int = 5) -> Tuple[bool, str]:
    """
    Atomically add `primary` (with optional `| alias`) or merge `alias` into an existing `primary` line,
    preserving existing aliases and `~~~` blacklist suffixes.
    Returns (changed, resulting_entry_line).
    """
    clean_primary = _sanitize_hotword_token(primary)
    clean_alias = _sanitize_hotword_token(alias)
    if not clean_primary:
        return False, ""
    if clean_alias.lower() == clean_primary.lower():
        clean_alias = ""

    path.parent.mkdir(parents=True, exist_ok=True)
    raw = path.read_text(encoding="utf-8", errors="ignore") if path.is_file() else ""
    lines = raw.splitlines()
    target_key = clean_primary.lower()

    for idx, line in enumerate(lines):
        if parse_hotword_primary(line).lower() != target_key:
            continue
        stripped = line.strip()
        if "~~~" in stripped:
            hw_part, bl_part = stripped.split("~~~", 1)
            bl_suffix = " ~~~ " + bl_part.strip()
        else:
            hw_part, bl_suffix = stripped, ""
        parts = [p.strip() for p in hw_part.split("|") if p.strip()]
        if not parts:
            parts = [clean_primary]
        existing_lower = {p.lower() for p in parts}
        if not clean_alias or clean_alias.lower() in existing_lower or len(parts) - 1 >= max_aliases:
            return False, stripped
        parts.append(clean_alias)
        new_line = " | ".join(parts) + bl_suffix
        lines[idx] = new_line
        updated = "\n".join(lines) + "\n"
        tmp = path.with_suffix(".txt.tmp")
        tmp.write_text(updated, encoding="utf-8")
        tmp.replace(path)
        return True, new_line

    entry = f"{clean_primary} | {clean_alias}" if clean_alias else clean_primary
    suffix = "" if (not raw or raw.endswith("\n")) else "\n"
    updated = f"{raw}{suffix}{entry}\n"
    tmp = path.with_suffix(".txt.tmp")
    tmp.write_text(updated, encoding="utf-8")
    tmp.replace(path)
    return True, entry


def append_hotword_safely(path: Path, term: str) -> bool:
    """
    Atomically append a hotword (or merge '|' aliases onto an existing primary) without clobbering
    existing '|' aliases or '~~~' blacklists. Returns True if hotwords.txt changed.
    """
    clean = (term or "").strip()
    if not clean or clean.startswith("#"):
        return False
    primary = parse_hotword_primary(clean)
    if not primary:
        return False
    if "~~~" not in clean and "|" in clean:
        parts = [_sanitize_hotword_token(p) for p in clean.split("|") if _sanitize_hotword_token(p)]
        if not parts:
            return False
        changed_any = False
        first_primary = parts[0]
        if len(parts) == 1:
            changed, _ = upsert_hotword_safely(path, first_primary)
            return changed
        for alias in parts[1:]:
            changed, _ = upsert_hotword_safely(path, first_primary, alias)
            changed_any = changed_any or changed
        return changed_any
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = path.read_text(encoding="utf-8", errors="ignore") if path.is_file() else ""
    existing_primaries = {
        parse_hotword_primary(line).lower()
        for line in raw.splitlines()
        if parse_hotword_primary(line)
    }
    if primary.lower() in existing_primaries:
        return False

    suffix = "" if (not raw or raw.endswith("\n")) else "\n"
    updated = f"{raw}{suffix}{clean}\n"
    tmp = path.with_suffix(".txt.tmp")
    tmp.write_text(updated, encoding="utf-8")
    tmp.replace(path)
    return True


class _LexiconWatchHandler(FileSystemEventHandler):
    def __init__(self, store: "LexiconStore"):
        self._store = store
        self._last_reload = 0.0

    def _trigger(self, path_str: str) -> None:
        name = Path(path_str).name.lower()
        if name not in (self._store.hotwords_path.name.lower(), self._store.rules_path.name.lower()):
            return
        now = time.monotonic()
        if now - self._last_reload < 0.25:
            return
        self._last_reload = now
        self._store.reload()

    def on_modified(self, event):
        if not event.is_directory:
            self._trigger(event.src_path)

    def on_created(self, event):
        if not event.is_directory:
            self._trigger(event.src_path)

    def on_moved(self, event):
        if not event.is_directory:
            self._trigger(getattr(event, "dest_path", event.src_path))


class LexiconStore:
    """Manages hotwords.txt and rules.txt with phoneme + rule correction and hot reload."""

    def __init__(
        self,
        hotwords_path: Path = DEFAULT_HOTWORDS_PATH,
        rules_path: Path = DEFAULT_RULES_PATH,
        on_hotwords_changed: Optional[Callable[[List[str]], None]] = None,
    ):
        self.hotwords_path = hotwords_path
        self.rules_path = rules_path
        self._on_hotwords_changed = on_hotwords_changed
        self._lock = threading.RLock()
        self._phoneme = PhonemeCorrector(threshold=0.72, similar_threshold=0.55)
        self._rules = RuleCorrector()
        self._raw_lines: List[str] = []
        self._observer: Optional[Observer] = None

        self.hotwords_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.hotwords_path.is_file():
            self.hotwords_path.write_text("# VoiceFlow 常用词库（每行一词，支持 主词 | 别名）\n", encoding="utf-8")
        if not self.rules_path.is_file():
            self.rules_path.write_text("# VoiceFlow 精确替换规则（每行：原词 = 替换词）\n", encoding="utf-8")
        self.reload()

    def reload(self) -> List[str]:
        with self._lock:
            hw_text = self.hotwords_path.read_text(encoding="utf-8", errors="ignore") if self.hotwords_path.is_file() else ""
            rule_text = self.rules_path.read_text(encoding="utf-8", errors="ignore") if self.rules_path.is_file() else ""
            self._phoneme.update_hotwords(hw_text)
            self._rules.update_rules(rule_text)
            self._raw_lines = [
                line.strip() for line in hw_text.splitlines()
                if line.strip() and not line.strip().startswith("#")
            ]
            words = list(self._raw_lines)

        logger.debug(f"[LexiconStore] Reloaded {len(words)} hotwords")
        if self._on_hotwords_changed:
            try:
                self._on_hotwords_changed(words)
            except Exception as e:
                logger.warning(f"[LexiconStore] on_hotwords_changed error: {e}")
        return words

    def list_hotwords(self) -> List[str]:
        with self._lock:
            return list(self._raw_lines)

    def list_primary_hotwords(self, limit: int = 150) -> List[str]:
        """Return deduplicated canonical primary hotwords for offline ASR CTC/prompt boosting."""
        with self._lock:
            lines = list(self._raw_lines)
        out: List[str] = []
        seen: set[str] = set()
        for line in lines:
            if "~~~" in line:
                continue
            primary = parse_hotword_primary(line)
            if primary and primary.lower() not in seen:
                seen.add(primary.lower())
                out.append(primary)
                if len(out) >= limit:
                    break
        return out

    def list_polish_hotwords(self, limit: int = 150) -> List[str]:
        """Return deduplicated hotwords with optional '|' misrecognition aliases for LLM System Prompt."""
        with self._lock:
            lines = list(self._raw_lines)
        out: List[str] = []
        seen: set[str] = set()
        for line in lines:
            body = line.split("~~~", 1)[0].strip()
            if not body:
                continue
            parts = [p.strip() for p in body.split("|") if p.strip()]
            if not parts:
                continue
            primary = parts[0]
            key = primary.lower()
            if key in seen:
                continue
            seen.add(key)
            aliases = [a for a in parts[1:4] if a.lower() != key]
            out.append(f"{primary}(误听: {'/'.join(aliases)})" if aliases else primary)
            if len(out) >= limit:
                break
        return out

    def save_hotwords(self, lines: List[str]) -> List[str]:
        """Atomically overwrite hotwords.txt while deduplicating by primary term and preserving aliases."""
        seen: set[str] = set()
        cleaned: List[str] = []
        for raw in lines:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            primary = parse_hotword_primary(s).lower()
            if not primary or primary in seen:
                continue
            seen.add(primary)
            cleaned.append(s)

        content = "# VoiceFlow 常用词库（每行一词，支持 主词 | 别名）\n" + "\n".join(cleaned) + ("\n" if cleaned else "")
        with self._lock:
            tmp = self.hotwords_path.with_suffix(".txt.tmp")
            tmp.write_text(content, encoding="utf-8")
            tmp.replace(self.hotwords_path)
        return self.reload()

    def add_hotword(self, term: str) -> bool:
        with self._lock:
            added = append_hotword_safely(self.hotwords_path, term)
        if added:
            self.reload()
        return added

    def upsert_hotword(self, primary: str, alias: str = "") -> Tuple[bool, str]:
        with self._lock:
            changed, entry = upsert_hotword_safely(self.hotwords_path, primary, alias)
        if changed:
            self.reload()
        return changed, entry

    def apply(self, text: str) -> Tuple[str, List[str]]:
        """
        Run phoneme hotword correction (blocking fuzzy edits that mutate numbers/versions)
        + exact rule substitution.
        Returns (corrected_text, candidate_hotwords_for_llm).
        """
        if not text:
            return "", []
        with self._lock:
            res = self._phoneme.correct(text, k=10)
            phoneme_text = res.text
            # Reject fuzzy phoneme replacement if it alters any numeric/version sequence
            if _NUM_SEQ_RE.findall(phoneme_text) != _NUM_SEQ_RE.findall(text):
                phoneme_text = text
            corrected = self._rules.substitute(phoneme_text)
            candidates = [hw for _, hw, _ in (res.matches + res.similars)]
        seen: set[str] = set()
        unique_cands: List[str] = []
        for w in candidates:
            if w and w not in seen:
                seen.add(w)
                unique_cands.append(w)
        return corrected, unique_cands[:10]

    def start_watching(self) -> None:
        if self._observer is not None:
            return
        try:
            obs = Observer()
            obs.schedule(_LexiconWatchHandler(self), str(self.hotwords_path.parent), recursive=False)
            obs.daemon = True
            obs.start()
            self._observer = obs
        except Exception as e:
            logger.warning(f"[LexiconStore] watchdog start failed: {e}")

    def stop_watching(self) -> None:
        if self._observer is not None:
            try:
                self._observer.stop()
                self._observer.join(timeout=2.0)
            except Exception:
                pass
            self._observer = None

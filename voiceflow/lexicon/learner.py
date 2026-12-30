# coding: utf-8
"""Passive correction learner: silently observes user edits after paste and promotes recurring terms."""

from __future__ import annotations

from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from pypinyin import Style, pinyin

from voiceflow import DATA_DIR
from voiceflow.lexicon.store import LexiconStore, parse_hotword_primary
from voiceflow.logging_setup import logger
from voiceflow.platform.win32 import (
    WindowSnapshot,
    get_foreground_window_info,
    read_caret_window_text,
)

DEFAULT_LEARNED_STATE_PATH = DATA_DIR / "learned_state.json"

_ASCII_WORD_CHAR_RE = re.compile(r"[A-Za-z0-9_.\-+/#]")
_ASCII_TERM_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.\-+/#]{1,31}$")
_ASCII_MULTI_RE = re.compile(r"^[A-Z][A-Za-z0-9]{1,20}(?: [A-Z][A-Za-z0-9]{1,20}){1,2}$")
_CJK_ONLY_RE = re.compile(r"^[\u4e00-\u9fff]{2,6}$")
_TECH_SIGNAL_RE = re.compile(r"(?:[a-z][A-Z]|[A-Z]{2,}|[_\-.+#/]|\d)")
_TRIM_PUNCT = " \t\r\n,.;:!?()[]{}\"'`~，。！？；：、（）【】《》“”‘’"
_CJK_PARTICLE_CHARS = frozenset("的了在到是把被给和与开从向往为将去来个这那很也都就才还再不没")

_EN_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "not", "are", "was", "were",
    "will", "would", "could", "should", "can", "may", "might", "must", "shall", "into", "onto",
    "about", "above", "after", "again", "against", "because", "before", "below", "between",
    "both", "but", "check", "change", "changes", "code", "come", "create", "data", "delete",
    "does", "doing", "done", "down", "during", "each", "edit", "else", "even", "file", "files",
    "find", "first", "fix", "from", "good", "great", "help", "here", "high", "home", "info",
    "just", "keep", "know", "last", "like", "line", "list", "load", "local", "long", "look",
    "make", "many", "more", "most", "move", "much", "name", "need", "next", "nice", "none",
    "note", "only", "open", "other", "over", "page", "part", "pass", "path", "plan", "please",
    "point", "post", "read", "real", "right", "same", "save", "send", "show", "side", "size",
    "some", "soon", "start", "state", "step", "still", "stop", "sure", "take", "test", "text",
    "than", "thank", "thanks", "them", "then", "there", "these", "they", "thing", "think",
    "those", "time", "today", "true", "false", "turn", "type", "under", "until", "update",
    "used", "user", "using", "value", "very", "view", "wait", "want", "well", "what", "when",
    "where", "which", "while", "with", "work", "write", "year", "your",
}

_CJK_STOPWORDS = {
    "这个", "那个", "这些", "那些", "什么", "怎么", "为什么", "因为", "所以", "但是", "可是",
    "不过", "然后", "而且", "或者", "还是", "如果", "虽然", "已经", "正在", "应该", "可以",
    "不能", "没有", "不是", "就是", "只是", "也是", "都是", "一个", "一些", "一下", "一点",
    "我们", "你们", "他们", "她们", "自己", "大家", "现在", "今天", "明天", "昨天", "时候",
    "觉得", "感觉", "认为", "希望", "需要", "想要", "知道", "明白", "看看", "试试", "确定",
    "可能", "应该", "一定", "必须", "其实", "大概", "基本", "非常", "特别", "比较", "直接",
    "问题", "方法", "东西", "地方", "事情", "情况", "结果", "原因", "效果", "功能", "设置",
    "打开", "关闭", "开始", "结束", "删除", "添加", "修改", "更新", "保存", "取消", "确认",
}


def _strip_punct(s: str) -> str:
    return (s or "").strip(_TRIM_PUNCT)


def _cjk_pinyin_similarity(a: str, b: str) -> float:
    """Measure tone-less syllable similarity between two short CJK spans."""
    try:
        pa = [item[0] for item in pinyin(a, style=Style.NORMAL, errors="ignore") if item]
        pb = [item[0] for item in pinyin(b, style=Style.NORMAL, errors="ignore") if item]
        if not pa or not pb:
            return 0.0
        return SequenceMatcher(None, "".join(pa), "".join(pb)).ratio()
    except Exception:
        return 0.0


def _locate_edited_slice(delivered: str, window_text: str) -> Optional[str]:
    """
    Locate the substring of window_text corresponding to delivered_text.
    Returns None if the user deleted/replaced the sentence with unrelated text.
    """
    if not delivered or not window_text:
        return None
    if delivered in window_text:
        return delivered

    sm = SequenceMatcher(None, delivered, window_text, autojunk=False)
    blocks = [b for b in sm.get_matching_blocks() if b.size >= 2]
    if not blocks:
        # Short single-phrase take (<= 14 chars) where only a 1-char anchor survived
        blocks = [b for b in sm.get_matching_blocks() if b.size >= 1]
    if not blocks:
        return None

    # Find best contiguous cluster of matching blocks belonging to this take
    best_slice: Optional[str] = None
    best_score = 0.0
    n_del = len(delivered)
    max_span = int(n_del * 1.9) + 20

    for i in range(len(blocks)):
        first = blocks[i]
        for j in range(len(blocks) - 1, i - 1, -1):
            last = blocks[j]
            span_b = (last.b + last.size) - first.b
            if span_b <= 0 or span_b > max_span:
                continue
            lead = first.a
            tail = n_del - (first.a + (last.a + last.size - first.a))
            start_b = max(0, first.b - lead - 8)
            end_b = min(len(window_text), last.b + last.size + max(0, tail) + 8)
            # Snap start/end inward if we have exact left/right boundary matches
            if first.a == 0:
                start_b = first.b
            if last.a + last.size == n_del:
                end_b = last.b + last.size
            cand = window_text[start_b:end_b]
            m_chars = sum(b.size for b in SequenceMatcher(None, delivered, cand, autojunk=False).get_matching_blocks())
            # Measure how much of delivered_text survived intact (tolerant of 2-char CJK -> 10-char English term)
            survival = m_chars / max(1, n_del)
            if survival > best_score and len(cand) <= int(n_del * 2.2) + 24:
                best_score = survival
                best_slice = cand
            break

    if best_slice is None or best_score < 0.60:
        return None
    return best_slice


def _expand_ascii_word(text: str, start: int, end: int) -> Tuple[int, int]:
    while start > 0 and _ASCII_WORD_CHAR_RE.match(text[start - 1]):
        start -= 1
    while end < len(text) and _ASCII_WORD_CHAR_RE.match(text[end]):
        end += 1
    return start, end


def _is_valid_learned_term(wrong: str, right: str) -> bool:
    """Strict precision gate: accept proper nouns/tech terms/homophones; reject prose & stopwords."""
    if not right or not wrong:
        return False
    if right == wrong:
        return False
    if len(right) < 2 or len(right) > 32:
        return False
    # Never learn pure numbers or version numbers
    if re.fullmatch(r"[\d.\-+:]+", right):
        return False

    # Case 1: Single technical/English token (e.g. FastAPI, PyTorch, llama.cpp, gRPC, VoiceFlow)
    if _ASCII_TERM_RE.match(right):
        low = right.lower()
        if low in _EN_STOPWORDS:
            return False
        if len(right) == 2 and not (right.isupper() and right.isalpha()):
            return False
        # Require either technical casing/punctuation, OR capitalization, OR replacing a short CJK/misspelled token
        if _TECH_SIGNAL_RE.search(right) or right[0].isupper():
            return len(wrong) <= 18
        # All-lowercase word (e.g. "pynput", "silero"): require high-confidence short replacement
        return len(right) >= 4 and len(wrong) <= 14 and (
            any("\u4e00" <= ch <= "\u9fff" for ch in wrong)
            or SequenceMatcher(None, wrong.lower(), low).ratio() >= 0.45
        )

    # Case 2: Multi-word capitalized proper noun (e.g. "Visual Studio", "Spring Boot")
    if _ASCII_MULTI_RE.match(right):
        words = right.split()
        if all(w.lower() in _EN_STOPWORDS for w in words):
            return False
        return len(wrong) <= 24

    # Case 3: Short CJK homophone substitution (2-6 Han chars, e.g. "非书" -> "飞书")
    if _CJK_ONLY_RE.match(right):
        if right in _CJK_STOPWORDS:
            return False
        if not (2 <= len(wrong) <= 7 and abs(len(wrong) - len(right)) <= 1):
            return False
        # Must sound similar to the ASR mistake (blocks semantic rewrites like "打开"->"关闭" or "因为"->"所以")
        return _cjk_pinyin_similarity(wrong, right) >= 0.50

    return False


def extract_correction_candidates(delivered_text: str, after_window_text: str) -> List[Tuple[str, str]]:
    """
    Pure diff extractor: compares pasted dictation against caret-window text a few seconds later.
    Returns deduplicated [(wrong_span, right_term), ...] passing strict quality & homophone gates.
    """
    delivered = (delivered_text or "").strip()
    after = (after_window_text or "").strip()
    if len(delivered) < 4 or not after or delivered == after:
        return []

    edited = _locate_edited_slice(delivered, after)
    if not edited or edited == delivered:
        return []

    sm = SequenceMatcher(None, delivered, edited, autojunk=False)
    opcodes = sm.get_opcodes()
    candidates: List[Tuple[str, str]] = []
    seen_right: Set[str] = set()

    for idx, (tag, i1, i2, j1, j2) in enumerate(opcodes):
        if tag == "equal":
            continue
        # Require at least one surrounding equal anchor (unless very short single-term dictation)
        has_left = idx > 0 and opcodes[idx - 1][0] == "equal" and (opcodes[idx - 1][2] - opcodes[idx - 1][1]) >= 1
        has_right = idx + 1 < len(opcodes) and opcodes[idx + 1][0] == "equal" and (opcodes[idx + 1][2] - opcodes[idx + 1][1]) >= 1
        if not (has_left or has_right) and len(delivered) > 10:
            continue

        # Expand partial edits inside an ASCII identifier (e.g. "FastAP" + insert "I" -> "FastAPI")
        ei1, ei2 = i1, i2
        ej1, ej2 = j1, j2
        if tag in ("insert", "delete") and (
            (ej1 > 0 and _ASCII_WORD_CHAR_RE.match(edited[ej1 - 1]))
            or (ej2 < len(edited) and _ASCII_WORD_CHAR_RE.match(edited[ej2]))
        ):
            ei1, ei2 = _expand_ascii_word(delivered, ei1, ei2)
            ej1, ej2 = _expand_ascii_word(edited, ej1, ej2)
        elif tag == "replace":
            # Also snap replace boundaries to whole ASCII identifiers if partial
            if (ej1 > 0 and _ASCII_WORD_CHAR_RE.match(edited[ej1 - 1])) or (ej2 < len(edited) and _ASCII_WORD_CHAR_RE.match(edited[ej2])):
                ei1, ei2 = _expand_ascii_word(delivered, ei1, ei2)
                ej1, ej2 = _expand_ascii_word(edited, ej1, ej2)
        else:
            continue

        wrong = _strip_punct(delivered[ei1:ei2])
        right = _strip_punct(edited[ej1:ej2])

        # Single-char CJK homophone fix (e.g. "非书"->"飞书" diffs as "非"->"飞"):
        # Emit adjacent 2-char CJK bigrams so cross-sentence intersection promotes only the real word!
        if (
            tag == "replace"
            and len(wrong) == 1
            and len(right) == 1
            and "\u4e00" <= wrong <= "\u9fff"
            and "\u4e00" <= right <= "\u9fff"
            and _cjk_pinyin_similarity(wrong, right) >= 0.75
        ):
            sub_pairs: List[Tuple[str, str]] = []
            if ei1 > 0 and ej1 > 0 and "\u4e00" <= delivered[ei1 - 1] <= "\u9fff" and delivered[ei1 - 1] == edited[ej1 - 1]:
                sub_pairs.append((delivered[ei1 - 1 : ei2], edited[ej1 - 1 : ej2]))
            if ei2 < len(delivered) and ej2 < len(edited) and "\u4e00" <= delivered[ei2] <= "\u9fff" and delivered[ei2] == edited[ej2]:
                sub_pairs.append((delivered[ei1 : ei2 + 1], edited[ej1 : ej2 + 1]))
            for sw, sr in sub_pairs:
                # Skip cross-word fragments starting/ending with common function particles (e.g. '到飞' from '发到飞书')
                if sr and (sr[0] in _CJK_PARTICLE_CHARS or sr[-1] in _CJK_PARTICLE_CHARS):
                    continue
                if _is_valid_learned_term(sw, sr):
                    k = sr.lower()
                    if k not in seen_right:
                        seen_right.add(k)
                        candidates.append((sw, sr))
            continue

        if not _is_valid_learned_term(wrong, right):
            continue
        key = right.lower()
        if key not in seen_right:
            seen_right.add(key)
            candidates.append((wrong, right))

    return candidates


class PassiveCorrectionLearner:
    """
    Tracks recurring user corrections across distinct dictations and auto-promotes
    them into LexiconStore once count >= min_occurrences.
    Maintains provenance (`auto_learned`) and permanent opt-out (`rejected_terms`)
    when the user deletes a learned word in Settings.
    """

    def __init__(
        self,
        lexicon: LexiconStore,
        *,
        state_path: Path = DEFAULT_LEARNED_STATE_PATH,
        min_occurrences: int = 2,
        max_pending: int = 200,
        pending_ttl_days: int = 30,
    ):
        self._lexicon = lexicon
        self._state_path = state_path
        self._min_occurrences = max(1, int(min_occurrences))
        self._max_pending = max(20, int(max_pending))
        self._pending_ttl_sec = float(pending_ttl_days) * 86400.0
        self._lock = threading.Lock()
        self._pending: Dict[str, Dict] = {}
        self._auto_learned: Dict[str, str] = {}     # lower -> canonical term
        self._rejected: Set[str] = set()            # lower terms deleted by user
        self._load()

    def _load(self) -> None:
        if not self._state_path.is_file():
            return
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if isinstance(raw.get("pending"), dict):
                    self._pending = dict(raw["pending"])
                if isinstance(raw.get("auto_learned"), dict):
                    self._auto_learned = {str(k).lower(): str(v) for k, v in raw["auto_learned"].items()}
                if isinstance(raw.get("rejected"), list):
                    self._rejected = {str(x).lower() for x in raw["rejected"] if str(x).strip()}
        except Exception as e:
            logger.debug(f"[Learner] Failed to load {self._state_path}: {e}")

    def _save_locked(self) -> None:
        now = time.time()
        # Prune stale pending items
        cutoff = now - self._pending_ttl_sec
        self._pending = {
            k: v for k, v in self._pending.items()
            if float(v.get("last_seen", now)) >= cutoff
        }
        if len(self._pending) > self._max_pending:
            ordered = sorted(self._pending.items(), key=lambda kv: float(kv[1].get("last_seen", 0.0)), reverse=True)
            self._pending = dict(ordered[: self._max_pending])

        payload = {
            "pending": self._pending,
            "auto_learned": self._auto_learned,
            "rejected": sorted(self._rejected),
        }
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._state_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(self._state_path)
        except Exception as e:
            logger.debug(f"[Learner] Failed to persist state: {e}")

    def auto_learned_keys(self) -> Set[str]:
        with self._lock:
            return set(self._auto_learned.keys())

    def list_hotword_items(self) -> List[Dict[str, Any]]:
        """Return hotword entries annotated with whether each term was auto-learned from edits."""
        auto_keys = self.auto_learned_keys()
        out: List[Dict[str, Any]] = []
        for line in self._lexicon.list_hotwords():
            primary = parse_hotword_primary(line).lower()
            out.append({"text": line, "auto": bool(primary and primary in auto_keys)})
        return out

    def add_manual_hotword(self, term: str) -> List[Dict[str, Any]]:
        self.mark_manual(term)
        self._lexicon.add_hotword(term)
        return self.list_hotword_items()

    def replace_hotwords(self, lines: List[str]) -> List[Dict[str, Any]]:
        before = {
            parse_hotword_primary(w).lower()
            for w in self._lexicon.list_hotwords()
            if parse_hotword_primary(w)
        }
        saved = self._lexicon.save_hotwords(lines)
        after = {parse_hotword_primary(w).lower() for w in saved if parse_hotword_primary(w)}
        removed = before - after
        if removed:
            self.mark_rejected(removed)
        return self.list_hotword_items()

    def mark_manual(self, term: str) -> None:
        """User explicitly added a term: clear any rejection and mark as user-owned (not auto)."""
        key = parse_hotword_primary(term).lower()
        if not key:
            return
        with self._lock:
            changed = False
            if key in self._rejected:
                self._rejected.discard(key)
                changed = True
            if key in self._auto_learned:
                self._auto_learned.pop(key, None)
                changed = True
            if key in self._pending:
                self._pending.pop(key, None)
                changed = True
            if changed:
                self._save_locked()

    def _prune_sibling_pending_locked(self, resolved_take_ids: Set[str]) -> None:
        """Drop orphan co-occurring single-char bigram candidates whose only provenance was a resolved take."""
        if not resolved_take_ids:
            return
        stale_keys = []
        for k, rec in self._pending.items():
            tids = set(rec.get("take_ids") or ())
            if tids and tids.issubset(resolved_take_ids):
                stale_keys.append(k)
        for k in stale_keys:
            self._pending.pop(k, None)

    def mark_rejected(self, terms: Iterable[str]) -> None:
        """User deleted term(s) from hotwords: remove auto tag and never auto-add them again."""
        keys = {parse_hotword_primary(t).lower() for t in terms if parse_hotword_primary(t)}
        if not keys:
            return
        with self._lock:
            resolved_tids: Set[str] = set()
            for k in keys:
                self._rejected.add(k)
                self._auto_learned.pop(k, None)
                rec = self._pending.pop(k, None)
                if rec:
                    resolved_tids.update(rec.get("take_ids") or ())
            self._prune_sibling_pending_locked(resolved_tids)
            self._save_locked()

    def observe_edit(self, take_id: str, delivered_text: str, after_window_text: str) -> List[str]:
        """
        Analyze post-paste caret text. Returns list of newly promoted hotwords (empty if none).
        """
        pairs = extract_correction_candidates(delivered_text, after_window_text)
        if not pairs:
            return []

        existing_primaries = {
            parse_hotword_primary(w).lower()
            for w in self._lexicon.list_hotwords()
            if parse_hotword_primary(w)
        }
        to_promote: List[str] = []
        promoted_tids: Set[str] = set()
        now = time.time()

        with self._lock:
            dirty = False
            for wrong, right in pairs:
                key = right.lower()
                if key in self._rejected or key in existing_primaries:
                    continue
                rec = self._pending.get(key)
                if rec is None:
                    rec = {
                        "term": right,
                        "count": 1,
                        "last_take_id": take_id,
                        "take_ids": [take_id],
                        "last_seen": now,
                        "examples": [wrong],
                    }
                    self._pending[key] = rec
                    dirty = True
                else:
                    if rec.get("last_take_id") == take_id:
                        continue
                    rec["term"] = right  # Prefer latest user casing
                    rec["count"] = int(rec.get("count", 0)) + 1
                    rec["last_take_id"] = take_id
                    tids = list(rec.get("take_ids") or [])
                    if take_id not in tids:
                        tids.append(take_id)
                        rec["take_ids"] = tids[-5:]
                    rec["last_seen"] = now
                    exs = list(rec.get("examples") or [])
                    if wrong not in exs:
                        exs.append(wrong)
                        rec["examples"] = exs[-5:]
                    dirty = True

                if int(rec["count"]) >= self._min_occurrences:
                    to_promote.append(rec["term"])
                    promoted_tids.update(rec.get("take_ids") or [take_id])
                    self._pending.pop(key, None)
                    self._auto_learned[key] = rec["term"]

            if promoted_tids:
                self._prune_sibling_pending_locked(promoted_tids)
            if dirty:
                self._save_locked()

        promoted: List[str] = []
        for term in to_promote:
            if self._lexicon.add_hotword(term):
                promoted.append(term)
                logger.info(f"[Learner] Auto-learned hotword after {self._min_occurrences} corrections: {term!r}")
        return promoted


class PostPasteObserver:
    """
    Passive settled-edit observer (zero keylogging):
    - Samples caret text at 5s and 12s after paste.
    - When an edit is detected, waits 2s for text stability (two identical consecutive reads)
      so half-typed words are never captured.
    - Performs a final non-blocking check if the next dictation starts in the same window within 60s.
    """

    def __init__(
        self,
        learner: PassiveCorrectionLearner,
        *,
        is_busy: Callable[[], bool] = lambda: False,
        get_foreground: Callable[[], Tuple[int, int, str, str]] = get_foreground_window_info,
        read_caret: Callable[..., str] = read_caret_window_text,
        first_delay_sec: float = 5.0,
        second_delay_sec: float = 7.0,
        settle_delay_sec: float = 2.0,
        flush_window_sec: float = 60.0,
    ):
        self._learner = learner
        self._is_busy = is_busy
        self._get_foreground = get_foreground
        self._read_caret = read_caret
        self._first_delay = float(first_delay_sec)
        self._second_delay = float(second_delay_sec)
        self._settle_delay = float(settle_delay_sec)
        self._flush_window = float(flush_window_sec)
        self._lock = threading.Lock()
        self._timer: Optional[threading.Timer] = None
        self._pending: Optional[Dict[str, Any]] = None
        self._stopped = threading.Event()

    def _arm_locked(self, state: Dict[str, Any], delay_sec: float) -> None:
        if self._timer is not None:
            self._timer.cancel()
        t = threading.Timer(delay_sec, self._probe, args=(state,))
        t.daemon = True
        self._timer = t
        t.start()

    def schedule(self, take_id: str, target: WindowSnapshot, delivered_text: str) -> None:
        if self._stopped.is_set() or target.is_elevated or not target.hwnd or not target.pid:
            return
        clean = (delivered_text or "").strip()
        if not (4 <= len(clean) <= 220):
            return

        state: Dict[str, Any] = {
            "take_id": take_id,
            "target": target,
            "delivered": clean,
            "created_at": time.monotonic(),
            "phase": "first",  # "first" (5s) -> "second" (12s) -> "settle" (2s debounce)
            "prev_text": "",
            "settle_tries": 0,
        }
        with self._lock:
            self._pending = state
            self._arm_locked(state, self._first_delay)

    def cancel(self, *, flush_for_target: Optional[WindowSnapshot] = None) -> None:
        """
        Cancel any pending timer. If flush_for_target matches the same window within flush_window_sec,
        run one final non-blocking observation before starting the next dictation.
        """
        to_flush: Optional[Dict[str, Any]] = None
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            pending = self._pending
            self._pending = None
            if (
                flush_for_target is not None
                and pending is not None
                and not self._stopped.is_set()
                and (time.monotonic() - float(pending["created_at"])) <= self._flush_window
                and flush_for_target.hwnd == pending["target"].hwnd
                and flush_for_target.pid == pending["target"].pid
            ):
                to_flush = pending

        if to_flush is not None:
            def _flush_once(p: Dict[str, Any] = to_flush) -> None:
                try:
                    t: WindowSnapshot = p["target"]
                    after_text = self._read_caret(t.hwnd, t.pid, timeout=0.14)
                    if after_text:
                        self._learner.observe_edit(p["take_id"], p["delivered"], after_text)
                except Exception as e:
                    logger.debug(f"[Learner] Pre-next-take flush skipped: {e}")

            threading.Thread(target=_flush_once, daemon=True, name="vf-learn-flush").start()

    def stop(self) -> None:
        self._stopped.set()
        self.cancel()

    def _probe(self, st: Dict[str, Any]) -> None:
        if self._stopped.is_set() or self._is_busy():
            return
        with self._lock:
            if self._pending is not st:
                return
        try:
            tgt: WindowSnapshot = st["target"]
            cur_hwnd, cur_pid, _, _ = self._get_foreground()
            if cur_hwnd != tgt.hwnd or cur_pid != tgt.pid:
                with self._lock:
                    if self._pending is st:
                        self._pending = None
                return

            after_text = self._read_caret(tgt.hwnd, tgt.pid, timeout=0.14)
            if not after_text:
                with self._lock:
                    if self._pending is st:
                        self._pending = None
                return

            if st["delivered"] in after_text:
                with self._lock:
                    if self._pending is st:
                        if st["phase"] == "first":
                            st["phase"] = "second"
                            self._arm_locked(st, self._second_delay)
                        else:
                            self._pending = None
                return

            if st["phase"] == "settle" and after_text == st["prev_text"]:
                with self._lock:
                    if self._pending is st:
                        self._pending = None
                self._learner.observe_edit(st["take_id"], st["delivered"], after_text)
                return

            with self._lock:
                if self._pending is st:
                    if int(st["settle_tries"]) < 3:
                        st["phase"] = "settle"
                        st["prev_text"] = after_text
                        st["settle_tries"] = int(st["settle_tries"]) + 1
                        self._arm_locked(st, self._settle_delay)
                    else:
                        self._pending = None
        except Exception as e:
            logger.debug(f"[Learner] Post-paste probe skipped: {e}")

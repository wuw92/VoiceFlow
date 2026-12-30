# coding: utf-8
"""ASR token sanitization, zero-harm disfluency cleanup, Tier-0 bypass routing, and safety guardrails."""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from typing import List, Tuple

# Strip control tokens like /sil, <|zh|>, <|EMO_UNKNOWN|>, [noise]
_CTRL_TOKEN_RE = re.compile(r"(?:<\|[^|>]{1,32}\|>|/sil\b|\[(?:sil|noise|blank|unk)\])", re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")

# Leading spoken fillers only when followed by pause punctuation (safe, zero false positives)
_LEAD_FILLER_RE = re.compile(r"^(?:嗯+|呃+|额+|啊+|哎+|唉+|诶+|欸+|那个|就是说?)[，,、。\s]+")
# Mid-sentence isolated filler sandwiched by pauses (requires content after it so trailing fillers go to _TRAIL_FILLER_RE)
_MID_FILLER_RE = re.compile(r"([，,。！？；：])(?:嗯+|呃+|额+|啊+|哎+|唉+|诶+|欸+)[，,、。]+(?=\S)")
# Trailing pause-isolated filler fragment (captures trailing punctuation to preserve ？/！)
_TRAIL_FILLER_RE = re.compile(r"([，,。！？；：\s]+)(?:嗯+|呃+|额+|哎+|唉+|诶+|欸+)([。！？!?]*)\s*$")
# Repeated identical filler words ("就是就是", "然后然后")
_DUP_CONNECTOR_RE = re.compile(r"(就是|然后|那个|其实)\1+")

# Dangling clause openers / discourse connectors that should not terminate a sentence at a VAD pause seam
_DANGLING_OPENERS = frozenset({
    "其实", "但是", "不过", "而且", "并且", "然后", "所以", "因为", "如果", "虽然",
    "另外", "还有", "就是", "比如", "比如说", "也就是说", "换句话说", "首先", "其次",
    "最后", "同时", "或者", "还是", "甚至", "尤其", "尤其是", "关于", "对于", "针对",
    "通过", "根据", "按照", "我觉得", "我认为", "我感觉", "我想", "我希望", "我建议",
    "这个", "那个",
})
_DANGLING_TAIL_SUFFIXES = (
    "导致", "通过", "根据", "按照", "关于", "对于", "针对", "属于", "包括", "涉及",
    "以及", "或者", "还是", "并且", "而且", "因为", "所以", "如果", "但是",
    "从", "很", "在", "的", "把", "被", "给", "让", "对", "向", "为", "于", "将", "以", "跟", "和", "与",
)
_STRONG_CONTINUATION_STARTERS = ("去", "来", "并", "把", "被", "以及", "的", "导致")
_CONTINUATION_STARTERS = (
    "都", "也", "就", "才", "还", "再", "并", "却",
    "的", "地", "得", "把", "被", "给", "让", "来", "去", "以及",
)
_CLAUSE_SPLIT_RE = re.compile(r"[，,。！？!?；：\r\n]")

# Signs that an utterance genuinely benefits from LLM polishing (strict on-demand routing)
_LLM_TRIGGER_FILLERS_RE = re.compile(r"(?:^|[，,。！？\s])(?:呃+|嗯+|额+|哎+呦?|那个|就是说|怎么说呢|然后的话)(?:$|[，,。！？\s])")
_SELF_CORRECTION_RE = re.compile(r"(?:不对|不是不是|(?<![是而并可要])不是(?![吗呢吧么的])|我是说|重说|改成|应该是|算了)")
_STUTTER_RE = re.compile(r"([\u4e00-\u9fff]{2,4})[，,\s]*\1")
_SINGLE_CHAR_STUTTER_RE = re.compile(r"(?:^|[，,。！？\s])([可这那我你他在是很就要能会])(?:\1)(?=[\u4e00-\u9fff])")
_ASCII_TOKEN_RE = re.compile(r"[A-Za-z]{2,}")
_MULTI_LOWER_ASCII_RE = re.compile(r"(?<![A-Za-z])[a-z]{2,}(?:\s+[a-z]{2,})+(?![A-Za-z])")
_INTERNAL_PUNCT_RE = re.compile(r"[，,。！？!?；;：:]")
_FILLER_ONLY_RE = re.compile(r"^(?:嗯+|呃+|额+|啊+|哎+|唉+|诶+|欸+|哦+|嗯哼|那个|就是|うん)+$")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_CJK_TO_ASCII_RE = re.compile(r"([\u4e00-\u9fff])([A-Za-z])")
_ASCII_TO_CJK_RE = re.compile(r"([A-Za-z][+#]{0,2})([\u4e00-\u9fff])")
_SPACE_BEFORE_ASCII_PUNCT_RE = re.compile(r"([A-Za-z0-9])\s+([.,!?;:])")

# Safety guardrail patterns
_EXPLICIT_RETRACT_RE = re.compile(r"(?:不对|不是不是|我是说|重说|改成|算了)")
_CHAT_PREFIX_RE = re.compile(
    r"^(?:好的|当然|没问题|以下是|这是润色|润色后|修改后|整理后|为您|Sure|Here is|Polished|Revised)[：:，,\s]",
    re.IGNORECASE,
)
# Exclude Chinese A-not-A question patterns (能不能/要不要/可不可以/是不是) while catching real negations (没有/不是/不要/不能)
_NEGATION_RE = re.compile(
    r"(?:(?<!要)不要|(?<!能)不能|(?<!可)不可|(?<!得)不得|(?<![是有能而])不是(?![吗呢吧么的])|没有|千万别|绝对不|切勿|不要去|不许|禁止|严禁|别删|别改|别动|别关|别停|勿|\bdo\s+not\b|\bdon't\b|\bnever\b|\bno\b|\bnot\b)",
    re.IGNORECASE,
)
_ALL_DIGIT_RE = re.compile(r"\d+(?:\.\d+)*")


def sanitize_asr_text(text: str) -> str:
    if not text:
        return ""
    s = _CTRL_TOKEN_RE.sub("", text)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    if re.fullmatch(r"(?:sil|noise|blank|unk)[.。!！]?", s, re.IGNORECASE):
        return ""
    return s


def clean_disfluencies(text: str) -> str:
    """Deterministic <1ms cleanup that strictly preserves valid Chinese reduplications (看看/慢慢/谢谢) and negations."""
    if not text:
        return ""
    s = sanitize_asr_text(text)
    if not s:
        return ""
    # Strip chained leading pause-isolated fillers while never wiping an utterance to empty
    while True:
        nxt = _LEAD_FILLER_RE.sub("", s, count=1)
        if nxt == s or not nxt.strip():
            break
        s = nxt
    while True:
        nxt = _MID_FILLER_RE.sub(r"\1", s)
        if nxt == s:
            break
        s = nxt
    # Strip trailing pause-isolated filler fragment while preserving sentence-ending punctuation
    m = _TRAIL_FILLER_RE.search(s)
    if m and m.start() > 0:
        lead_punct = m.group(1).strip()
        trail_punct = m.group(2).strip()
        if lead_punct and lead_punct[0] in "。！？!?":
            keep_punct = lead_punct[0]
        elif trail_punct and trail_punct[0] in "！？!?":
            keep_punct = trail_punct[0]
        else:
            keep_punct = ""
        s = s[: m.start()] + keep_punct
    s = _DUP_CONNECTOR_RE.sub(r"\1", s)
    s = re.sub(r"([，,。！？]){2,}", r"\1", s)
    s = re.sub(r"^[，,、；：]+", "", s)
    # Deterministic CJK-English spacing (handles C++/C# and strips stray space before ASCII punct like 'Yes .')
    s = _SPACE_BEFORE_ASCII_PUNCT_RE.sub(r"\1\2", s)
    s = _CJK_TO_ASCII_RE.sub(r"\1 \2", s)
    s = _ASCII_TO_CJK_RE.sub(r"\1 \2", s)
    return s.strip()


def smooth_seam_period(prev_text: str, seg: str) -> str:
    """Replace a spurious mid-sentence '。' at a VAD pause seam with '，' while keeping real sentence boundaries."""
    if not prev_text.endswith("。") or prev_text.endswith("。。") or not seg:
        return prev_text
    if seg[0] in "，,。！？!?；：、":
        return prev_text
    body = prev_text[:-1]
    parts = _CLAUSE_SPLIT_RE.split(body)
    last_clause = (parts[-1] if parts else body).strip()
    if not last_clause:
        return prev_text
    if last_clause in _DANGLING_OPENERS:
        return body + "，"
    if last_clause.endswith(_DANGLING_TAIL_SUFFIXES):
        return body + "，"
    if len(last_clause) <= 24 and seg.startswith(_STRONG_CONTINUATION_STARTERS):
        return body + "，"
    if len(last_clause) <= 8 and seg.startswith(_CONTINUATION_STARTERS):
        return body + "，"
    return prev_text


_INTERNAL_SENTENCE_END_RE = re.compile(r"[。！？!?]|\r?\n")


def _is_ascii_alnum(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def join_text_fragments(prev_text: str, seg: str) -> str:
    """Concatenate two text fragments, inserting a space only between adjacent ASCII alphanumeric tokens."""
    if not prev_text:
        return seg
    if not seg:
        return prev_text
    if _is_ascii_alnum(prev_text[-1]) and _is_ascii_alnum(seg[0]):
        return f"{prev_text} {seg}"
    return f"{prev_text}{seg}"


def strip_context_echo(prev_text: str, seg: str) -> Tuple[str, str]:
    """
    Strip rare exact prefix echo caused by cross-segment context hinting.
    Returns (adjusted_prev_text, deduplicated_seg).
    - Respects ASCII word boundaries so English plurals/inflections are never split mid-word.
    - Across strong sentence-enders (。！？!?), only strips long >=7-char clause echoes so
      new-sentence subjects are preserved, and cleans up orphaned/duplicate '。'.
    """
    ended_sentence = bool(prev_text) and prev_text[-1] in "。！？!?"
    prev_core = prev_text.rstrip("，,。！？!?；： ")
    min_k = 7 if ended_sentence else 4
    if len(prev_core) < min_k or len(seg) < min_k:
        return prev_text, seg
    max_k = min(len(prev_core), len(seg), 20)
    for k in range(max_k, min_k - 1, -1):
        if not prev_core.endswith(seg[:k]):
            continue
        if _is_ascii_alnum(seg[k - 1]) and k < len(seg) and _is_ascii_alnum(seg[k]):
            continue
        if _is_ascii_alnum(seg[0]) and len(prev_core) > k and _is_ascii_alnum(prev_core[-k - 1]):
            continue
        rest = seg[k:].lstrip("，,、 ")
        if not rest or all(ch in "，,。！？!?；：、" for ch in rest):
            return prev_text, ""
        if ended_sentence and prev_text.endswith("。") and not prev_text.endswith("。。"):
            return prev_text[:-1], rest
        return prev_text, rest
    return prev_text, seg


def trim_trailing_period(text: str, *, single_sentence_only: bool = True) -> str:
    """Strip a single trailing '。' (never '。。'); by default preserves it on multi-sentence/multi-line paragraphs."""
    if not text:
        return ""
    s = text.rstrip()
    if not s.endswith("。") or s.endswith("。。"):
        return s
    body = s[:-1]
    if single_sentence_only and _INTERNAL_SENTENCE_END_RE.search(body):
        return s
    return body


def is_filler_only(text: str) -> bool:
    """Return True if text contains only isolated spoken filler(s) and punctuation (e.g. '嗯。', 'うん。')."""
    s = sanitize_asr_text(text)
    if not s:
        return True
    core = re.sub(r"[\s，,。！？!?；：、.~…]+", "", s)
    return not core or bool(_FILLER_ONLY_RE.fullmatch(core))


def needs_llm_polish(text: str, *, max_clean_chars: int = 80) -> Tuple[bool, str]:
    """
    Strict on-demand Tier-0 router:
    Returns (needs_llm, reason). Clean, well-punctuated utterances up to max_clean_chars
    bypass cloud HTTP polish in <1ms; LLM runs only for fillers, self-corrections, stutters,
    suspected split lowercase English terms, unpunctuated long run-ons, or long paragraphs.
    """
    s = sanitize_asr_text(text)
    if not s:
        return False, "empty"
    if max_clean_chars <= 0:
        return True, "tier0_disabled"
    if _LLM_TRIGGER_FILLERS_RE.search(s):
        return True, "filler_detected"
    if _SELF_CORRECTION_RE.search(s):
        return True, "self_correction"
    if _STUTTER_RE.search(s) or _SINGLE_CHAR_STUTTER_RE.search(s):
        return True, "phrase_stutter"
    if _CJK_CHAR_RE.search(s) and _MULTI_LOWER_ASCII_RE.search(s):
        return True, "english_tech_term"
    if len(s) > 28 and not _INTERNAL_PUNCT_RE.search(s[:-1]):
        return True, "missing_punctuation"
    if len(s) > max_clean_chars:
        return True, "length_exceeds_tier0"
    return False, "clean_tier0_bypass"


_EN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.\-+]*")
_EN_FILLER_WORDS = frozenset({"ok", "okay", "um", "uh", "er", "ah", "oh", "hmm", "yeah", "yes", "no"})
_SHORT_TECH_ACRONYMS = frozenset({
    "ui", "ux", "pr", "ci", "cd", "os", "go", "js", "ts", "py", "db", "kv", "io",
    "id", "ip", "ai", "ml", "qa", "gc", "vm", "pq", "c#",
})


def _extract_meaningful_en_tokens(text: str) -> List[Tuple[str, int, int]]:
    """Return [(lower_token, start, end)] for real English words/acronyms (excluding spoken fillers)."""
    out: List[Tuple[str, int, int]] = []
    for m in _EN_WORD_RE.finditer(text):
        raw = m.group(0)
        low = raw.lower()
        if low in _EN_FILLER_WORDS:
            continue
        if len(raw) >= 3 or (len(raw) == 2 and ((raw.isupper() and raw.isalpha()) or low in _SHORT_TECH_ACRONYMS)):
            out.append((low, m.start(), m.end()))
    return out


def _english_token_translated(raw: str, out: str) -> bool:
    """Detect when LLM translated real English term(s) into Chinese instead of preserving English."""
    raw_en = _extract_meaningful_en_tokens(raw)
    if not raw_en:
        return False
    out_en_items = _extract_meaningful_en_tokens(out)
    out_en = [t for t, _, _ in out_en_items]

    def _matches_any(tok: str, pool: List[str]) -> bool:
        for cand in pool:
            if tok == cand:
                return True
            if len(tok) >= 3 and (tok in cand or cand in tok):
                return True
            if len(tok) >= 3 and SequenceMatcher(None, tok, cand).ratio() >= 0.45:
                return True
        return False

    uncovered = 0
    for idx, (tok, start, end) in enumerate(raw_en):
        if _matches_any(tok, out_en):
            continue
        # Allow adjacent split English tokens merged into one term (e.g. 'power sharp' -> 'PowerShell')
        merged_ok = False
        if idx > 0 and re.fullmatch(r"\s*", raw[raw_en[idx - 1][2] : start]):
            merged = raw_en[idx - 1][0] + tok
            if any(SequenceMatcher(None, merged, o).ratio() >= 0.50 for o in out_en):
                merged_ok = True
        if not merged_ok and idx + 1 < len(raw_en) and re.fullmatch(r"\s*", raw[end : raw_en[idx + 1][1]]):
            merged = tok + raw_en[idx + 1][0]
            if any(SequenceMatcher(None, merged, o).ratio() >= 0.50 for o in out_en):
                merged_ok = True
        if not merged_ok:
            uncovered += 1

    if uncovered == 0:
        return False
    if len(out_en) < len(raw_en):
        raw_pool = [t for t, _, _ in raw_en]
        unmatched_new_en = sum(1 for o in out_en if not _matches_any(o, raw_pool))
        return uncovered > unmatched_new_en
    # Even when out has >= as many English words (e.g. added a new term while translating 'floating' -> '浮动'),
    # flag if a >=4-letter distinct word disappeared while Chinese character count grew (translation signal).
    cjk_raw = len(_CJK_CHAR_RE.findall(raw))
    cjk_out = len(_CJK_CHAR_RE.findall(out))
    return cjk_out > cjk_raw


def _is_ordered_subsequence(sub: List[str], full: List[str]) -> bool:
    it = iter(full)
    return all(any(x == y for y in it) for x in sub)


def _char_bigrams(s: str) -> set[str]:
    norm = re.sub(r"[\s，,。！？、；：\"'‘’“”（）()\[\]\-—…·]", "", s.lower())
    if len(norm) < 2:
        return {norm} if norm else set()
    return {norm[i : i + 2] for i in range(len(norm) - 1)}


def validate_polished_output(raw_text: str, polished_text: str) -> Tuple[bool, str, str]:
    """
    Anti-hallucination safety circuit breaker.
    Returns (accepted, final_text, reason). On rejection, falls back safely to clean_disfluencies(raw_text).
    """
    raw = sanitize_asr_text(raw_text)
    fallback = clean_disfluencies(raw) or raw
    out = sanitize_asr_text(polished_text)

    if not out:
        return False, fallback, "empty_output"
    # Only reject assistant chat prefixes that the LLM invented (never reject when user actually said '好的，...')
    if _CHAT_PREFIX_RE.search(out) and not _CHAT_PREFIX_RE.search(raw):
        return False, fallback, "chat_prefix"

    raw_len = max(1, len(raw))
    ratio = len(out) / raw_len
    is_self_corr = bool(_EXPLICIT_RETRACT_RE.search(raw))
    norm_raw = re.sub(r"[\s，,。！？!?、；：]", "", raw)
    norm_out = re.sub(r"[\s，,。！？!?、；：]", "", out)
    is_short_dedup = (raw_len <= 14 and bool(norm_out) and set(norm_out).issubset(set(norm_raw)))

    if raw_len >= 8 and ratio < 0.45 and not is_short_dedup and not is_self_corr:
        return False, fallback, f"too_short:{ratio:.2f}"
    # Enforce strict length bounds even on short inputs ("stop" -> full unrelated sentence)
    if (raw_len < 6 and len(out) > raw_len * 2 + 4) or (raw_len >= 6 and ratio > 1.75 and (len(out) - raw_len) > 15):
        return False, fallback, f"too_long:{ratio:.2f}"

    # Per-clause negation preservation (never bypassed by ordinary '不是')
    raw_negs = _NEGATION_RE.findall(raw)
    if raw_negs and len(_NEGATION_RE.findall(out)) < len(raw_negs):
        return False, fallback, "negation_dropped"

    # Ordered numeric preservation (self-corrections may drop the retracted number, keeping an ordered subset)
    raw_nums = _ALL_DIGIT_RE.findall(raw)
    out_nums = _ALL_DIGIT_RE.findall(out)
    if raw_nums and out_nums != raw_nums:
        if not (is_self_corr and out_nums and _is_ordered_subsequence(out_nums, raw_nums)):
            return False, fallback, "digits_mutated"

    # Never allow polisher to translate embedded English technical words into Chinese (e.g. 'floating' -> '浮动')
    if _english_token_translated(raw, out):
        return False, fallback, "english_translated"

    # Bigram/token retention check prevents topic drift on both short and long text
    b_raw = _char_bigrams(raw)
    b_out = _char_bigrams(out)
    if b_raw and not is_short_dedup:
        overlap = len(b_raw & b_out) / len(b_raw)
        min_ov = 0.25 if raw_len >= 10 else 0.35
        if overlap < min_ov:
            return False, fallback, f"low_overlap:{overlap:.2f}"

    return True, out, "ok"

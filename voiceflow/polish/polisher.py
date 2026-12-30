# coding: utf-8
"""Session-isolated SpeculativePolisher: pause speculation + semantic blocks + Tier-0 bypass + safety guardrail."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import re
import threading
import time
from typing import Callable, List, Optional, Protocol, Tuple

from voiceflow.config import PolishConfig
from voiceflow.logging_setup import logger
from voiceflow.polish.sanitizer import (
    clean_disfluencies,
    is_filler_only,
    join_text_fragments,
    needs_llm_polish,
    smooth_seam_period,
    validate_polished_output,
)


class TextPolisher(Protocol):
    def polish(
        self,
        text: str,
        *,
        context: str,
        cancel_event: threading.Event,
        prev_tail: str = "",
        dynamic_candidates: Optional[List[str]] = None,
    ) -> str: ...

# Matches a stray broken 1-char CJK fragment at the start of a trailing block ("中，我不希望...")
_BROKEN_HEAD_RE = re.compile(r"^(?:[，,、；：]|[\u4e00-\u9fff][，,。！？])")


def stitch_polished_blocks(parts: List[str]) -> str:
    """
    Seamlessly join polished semantic blocks:
    - Removes accidental 2-6 char overlap echoes if LLM repeated the provided prev_tail.
    - Heals stray mid-word sentence periods when next block opens with a 1-char CJK tail + punctuation.
    """
    out = ""
    for raw_part in parts:
        p = (raw_part or "").strip()
        if not p:
            continue
        if not out:
            out = p
            continue
        if is_filler_only(p):
            continue

        max_ov = min(6, len(out), len(p))
        for k in range(max_ov, 1, -1):
            if out[-k:] == p[:k]:
                p = p[k:].lstrip()
                break
        if not p:
            continue

        if out[-1] in ("。", ".", "，", ",") and _BROKEN_HEAD_RE.match(p):
            if out[-1] in ("。", ".") and re.match(r"^[\u4e00-\u9fff][，,]", p):
                out = out[:-1]
            elif p[0] in ("，", ",", "、", "；", "："):
                out = out[:-1]
        out = smooth_seam_period(out, p)
        out = join_text_fragments(out, p)
    return out


@dataclass(frozen=True)
class PolishOutcome:
    final_text: str
    hit_speculative: bool
    wait_ms: float
    aborted: bool
    guardrail_reason: str = "ok"


class SessionPolisher:
    """
    Per-DictationSession isolated polisher (only constructed when a polish provider is active):
    - Buffers VAD segments into semantic blocks and speculatively polishes during pauses.
    - Streams completed blocks back to HUD via on_polished_update.
    """

    def __init__(
        self,
        provider: TextPolisher,
        cfg: PolishConfig,
        *,
        executor: ThreadPoolExecutor,
        context_getter: Callable[[], str],
        cancel_event: threading.Event,
        on_polished_update: Optional[Callable[[str], None]] = None,
        extra_candidates_getter: Optional[Callable[[], List[str]]] = None,
    ):
        self._provider = provider
        self._cfg = cfg
        self._exec = executor
        self._context_getter = context_getter if cfg.context_enabled else (lambda: "")
        self._extra_candidates_getter = extra_candidates_getter if cfg.context_enabled else (lambda: [])
        self._cancel = cancel_event
        self._on_polished_update = on_polished_update

        self._lock = threading.Lock()
        self._pending_parts: List[str] = []
        self._pending_candidates: List[str] = []
        self._block_futures: List[Tuple[str, Future[Tuple[str, str]]]] = []
        self._completed_blocks: dict[int, str] = {}
        self._last_raw_tail: str = ""
        self._version = 0
        self._spec_timer: Optional[threading.Timer] = None
        self._spec_version = -1
        self._spec_future: Optional[Future[Tuple[str, str]]] = None
        self._spec_cancel: Optional[threading.Event] = None
        self._spec_source_text: str = ""
        self._closed = False

    def submit_segment(self, text: str, candidates: Optional[List[str]] = None) -> None:
        seg = (text or "").strip()
        if not seg or self._closed or self._cancel.is_set():
            return
        with self._lock:
            self._cancel_spec_locked()
            self._pending_parts.append(seg)
            if candidates:
                for w in candidates:
                    if w not in self._pending_candidates:
                        self._pending_candidates.append(w)
            self._version += 1
            pending_text = stitch_polished_blocks(self._pending_parts)

            if len(pending_text) >= self._cfg.block_min_chars:
                self._flush_pending_as_block_locked()
            elif len(pending_text) >= 12 and self._should_bypass_inline(
                pending_text, has_prior_block=bool(self._block_futures)
            ) is None:
                my_ver = self._version
                self._spec_timer = threading.Timer(
                    self._cfg.speculative_pause_sec,
                    self._trigger_speculative,
                    args=(my_ver,),
                )
                self._spec_timer.daemon = True
                self._spec_timer.start()

    def _cancel_spec_locked(self) -> None:
        if self._spec_timer is not None:
            self._spec_timer.cancel()
            self._spec_timer = None
        if self._spec_cancel is not None:
            self._spec_cancel.set()
            self._spec_cancel = None
        self._spec_future = None
        self._spec_version = -1
        self._spec_source_text = ""

    def _should_bypass_inline(self, raw_block: str, *, has_prior_block: bool = False) -> Optional[Tuple[str, str]]:
        if self._cancel.is_set():
            return clean_disfluencies(raw_block), "aborted"
        if has_prior_block and _BROKEN_HEAD_RE.match(raw_block.strip()):
            return None
        if self._cfg.tier0_bypass:
            need_llm, reason = needs_llm_polish(raw_block, max_clean_chars=self._cfg.tier0_max_chars)
            if not need_llm:
                return clean_disfluencies(raw_block), reason
        return None

    def _run_polish_block(
        self,
        raw_block: str,
        candidates: List[str],
        prev_tail: str,
        has_prior_block: bool,
        local_cancel: Optional[threading.Event] = None,
        emit_live_hud: bool = False,
        block_idx: Optional[int] = None,
    ) -> Tuple[str, str]:
        inline = self._should_bypass_inline(raw_block, has_prior_block=has_prior_block)
        if inline is not None:
            return inline

        class _CombinedCancel:
            def is_set(inner_self) -> bool:
                return self._cancel.is_set() or (local_cancel is not None and local_cancel.is_set())

        comb = _CombinedCancel()
        if comb.is_set():
            return clean_disfluencies(raw_block), "aborted"

        merged_cands: List[str] = []
        seen_c: set[str] = set()
        for w in list(candidates) + list(self._extra_candidates_getter() or []):
            s = (w or "").strip()
            if s and s.lower() not in seen_c:
                seen_c.add(s.lower())
                merged_cands.append(s)
                if len(merged_cands) >= 8:
                    break

        polished = self._provider.polish(
            raw_block,
            context=self._context_getter(),
            cancel_event=comb,  # type: ignore[arg-type]
            prev_tail=prev_tail,
            dynamic_candidates=merged_cands if merged_cands else None,
        )
        if comb.is_set():
            return clean_disfluencies(raw_block), "aborted"
        ok, final_txt, reason = validate_polished_output(raw_block, polished)
        if not ok:
            logger.warning(f"[Polisher] Safety guardrail fallback ({reason})")
        if emit_live_hud and self._on_polished_update and final_txt and not self._cancel.is_set():
            with self._lock:
                idx = block_idx if block_idx is not None else len(self._completed_blocks)
                self._completed_blocks[idx] = final_txt
                ordered = [self._completed_blocks[k] for k in sorted(self._completed_blocks)]
                live_preview = stitch_polished_blocks(ordered)
            try:
                self._on_polished_update(live_preview)
            except Exception:
                pass
        return final_txt, reason

    def _flush_pending_as_block_locked(self) -> None:
        raw_block = stitch_polished_blocks(self._pending_parts)
        cands = list(self._pending_candidates)
        prev_tail = self._last_raw_tail
        block_idx = len(self._block_futures)
        has_prior = block_idx > 0
        self._last_raw_tail = raw_block[-32:]
        self._pending_parts.clear()
        self._pending_candidates.clear()
        self._cancel_spec_locked()
        inline = self._should_bypass_inline(raw_block, has_prior_block=has_prior)
        if inline is not None:
            if inline[0]:
                self._completed_blocks[block_idx] = inline[0]
            f: Future[Tuple[str, str]] = Future()
            f.set_result(inline)
            self._block_futures.append((raw_block, f))
            return
        try:
            fut = self._exec.submit(
                self._run_polish_block, raw_block, cands, prev_tail, has_prior, None, True, block_idx
            )
            self._block_futures.append((raw_block, fut))
        except RuntimeError:
            cleaned = clean_disfluencies(raw_block)
            if cleaned:
                self._completed_blocks[block_idx] = cleaned
            f = Future()
            f.set_result((cleaned, "bypass"))
            self._block_futures.append((raw_block, f))

    def _trigger_speculative(self, expected_ver: int) -> None:
        with self._lock:
            if self._closed or self._cancel.is_set() or expected_ver != self._version or not self._pending_parts:
                return
            raw_block = stitch_polished_blocks(self._pending_parts)
            has_prior = len(self._block_futures) > 0
            if self._should_bypass_inline(raw_block, has_prior_block=has_prior) is not None:
                return
            cands = list(self._pending_candidates)
            prev_tail = self._last_raw_tail
            spec_cancel = threading.Event()
            self._spec_version = expected_ver
            self._spec_source_text = raw_block
            self._spec_cancel = spec_cancel
            try:
                self._spec_future = self._exec.submit(
                    self._run_polish_block, raw_block, cands, prev_tail, has_prior, spec_cancel, False
                )
            except RuntimeError:
                self._spec_future = None
                self._spec_cancel = None

    def _wait_future_cancellable(self, fut: Future[Tuple[str, str]], raw_block: str, deadline: float) -> Tuple[str, str]:
        if not fut.done():
            done_ev = threading.Event()
            fut.add_done_callback(lambda _f: done_ev.set())
            while not done_ev.is_set():
                if self._cancel.is_set():
                    return clean_disfluencies(raw_block), "aborted"
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return clean_disfluencies(raw_block), "timeout"
                done_ev.wait(timeout=min(0.05, rem))
        if self._cancel.is_set():
            return clean_disfluencies(raw_block), "aborted"
        try:
            return fut.result()
        except Exception as e:
            logger.warning(f"[Polisher] Block future failed, falling back to cleaned raw: {e}")
            return clean_disfluencies(raw_block), "error"

    def finalize(self, tail_segment: str = "", tail_candidates: Optional[List[str]] = None) -> PolishOutcome:
        """Merge all parallel blocks and tail segment under configurable timeout budget."""
        t0 = time.perf_counter()
        deadline = t0 + max(1.2, self._cfg.timeout_sec + 0.35)
        tail = (tail_segment or "").strip()

        with self._lock:
            self._closed = True
            if self._spec_timer is not None:
                self._spec_timer.cancel()
                self._spec_timer = None
            # Drop isolated filler-only trailing fragment ('嗯。'/'うん。') when earlier speech exists
            # instead of paying an HTTP round-trip only to trigger an empty_output guardrail fallback.
            if tail and is_filler_only(tail) and (self._block_futures or self._pending_parts):
                tail = ""
            if tail:
                self._pending_parts.append(tail)
                if tail_candidates:
                    for w in tail_candidates:
                        if w not in self._pending_candidates:
                            self._pending_candidates.append(w)
                self._version += 1

            hit_spec = False
            extra_futures: List[Tuple[str, Future[Tuple[str, str]]]] = []
            has_prior = len(self._block_futures) > 0
            prev_tail = self._last_raw_tail

            if self._pending_parts:
                pending_text = stitch_polished_blocks(self._pending_parts)
                if (
                    self._spec_future is not None
                    and self._spec_version == self._version
                    and pending_text == self._spec_source_text
                ):
                    hit_spec = True
                    extra_futures.append((pending_text, self._spec_future))
                elif (
                    tail
                    and self._spec_future is not None
                    and self._spec_version == self._version - 1
                    and self._spec_source_text
                    and len(self._spec_source_text) >= 16
                    and (self._spec_future.done() or len(self._spec_source_text) >= 24)
                    and not _BROKEN_HEAD_RE.match(tail)
                ):
                    # Preserve already-finished/substantial speculative block instead of cancelling & re-polishing it;
                    # only polish (or Tier-0 bypass) the small trailing segment.
                    hit_spec = True
                    extra_futures.append((self._spec_source_text, self._spec_future))
                    tail_prev = self._spec_source_text[-32:]
                    inline_tail = self._should_bypass_inline(tail, has_prior_block=True)
                    if inline_tail is not None:
                        f: Future[Tuple[str, str]] = Future()
                        f.set_result(inline_tail)
                        extra_futures.append((tail, f))
                    else:
                        t_cands = list(tail_candidates or [])
                        try:
                            extra_futures.append((
                                tail,
                                self._exec.submit(
                                    self._run_polish_block, tail, t_cands, tail_prev, True, None, False
                                ),
                            ))
                        except RuntimeError:
                            f = Future()
                            f.set_result((clean_disfluencies(tail), "bypass"))
                            extra_futures.append((tail, f))
                else:
                    if self._spec_cancel is not None:
                        self._spec_cancel.set()
                        self._spec_cancel = None
                    inline = self._should_bypass_inline(pending_text, has_prior_block=has_prior)
                    if inline is not None:
                        f = Future()
                        f.set_result(inline)
                        extra_futures.append((pending_text, f))
                    else:
                        cands = list(self._pending_candidates)
                        try:
                            extra_futures.append((
                                pending_text,
                                self._exec.submit(
                                    self._run_polish_block, pending_text, cands, prev_tail, has_prior, None, False
                                ),
                            ))
                        except RuntimeError:
                            f = Future()
                            f.set_result((clean_disfluencies(pending_text), "bypass"))
                            extra_futures.append((pending_text, f))
            else:
                if self._spec_cancel is not None:
                    self._spec_cancel.set()
                    self._spec_cancel = None

            all_futures = list(self._block_futures) + extra_futures

        parts_out: List[str] = []
        guardrail_reason = "ok"
        aborted = False

        for raw_block, fut in all_futures:
            txt, reason = self._wait_future_cancellable(fut, raw_block, deadline)
            parts_out.append(txt)
            if reason not in ("ok", "bypass", "clean_tier0_bypass"):
                guardrail_reason = reason
            if reason == "aborted":
                aborted = True

        final_text = stitch_polished_blocks([p for p in parts_out if p])
        wait_ms = (time.perf_counter() - t0) * 1000.0
        return PolishOutcome(
            final_text=final_text,
            hit_speculative=hit_spec,
            wait_ms=round(wait_ms, 1),
            aborted=aborted,
            guardrail_reason=guardrail_reason,
        )

    def abort(self) -> None:
        self._cancel.set()
        with self._lock:
            self._closed = True
            self._cancel_spec_locked()

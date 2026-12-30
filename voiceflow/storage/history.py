# coding: utf-8
"""Thread-safe recent dictation history with atomic JSON persistence across restarts."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional

from voiceflow import DATA_DIR
from voiceflow.logging_setup import logger

DEFAULT_HISTORY_PATH = DATA_DIR / "history.json"


@dataclass(frozen=True)
class HistoryItem:
    take_id: str
    timestamp: float
    raw_text: str
    final_text: str
    app_name: str
    duration_sec: float
    total_ms: float
    pasted: bool
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> Optional["HistoryItem"]:
        try:
            final_text = str(d.get("final_text", "")).strip()
            if not final_text:
                return None
            return cls(
                take_id=str(d.get("take_id", "")),
                timestamp=float(d.get("timestamp", 0.0)),
                raw_text=str(d.get("raw_text", d.get("asr_raw", ""))),
                final_text=final_text,
                app_name=str(d.get("app_name", "")),
                duration_sec=float(d.get("duration_sec", 0.0)),
                total_ms=float(d.get("total_ms", 0.0)),
                pasted=bool(d.get("pasted", True)),
                note=str(d.get("note", "")),
            )
        except Exception:
            return None


class RecentHistory:
    def __init__(self, max_items: int = 20, path: Optional[Path] = None):
        self._lock = threading.Lock()
        self._path = path if path is not None else DEFAULT_HISTORY_PATH
        self._items: deque[HistoryItem] = deque(maxlen=max(5, int(max_items)))
        self._version = 0
        self._load_initial()

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def _load_initial(self) -> None:
        loaded: List[HistoryItem] = []
        if self._path and self._path.is_file():
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    for row in raw:
                        item = HistoryItem.from_dict(row)
                        if item is not None:
                            loaded.append(item)
            except Exception as e:
                logger.debug(f"[RecentHistory] Failed to load {self._path}: {e}")
        elif self._path:
            # First-time seed from local eval_ring manifest if present so existing history isn't lost
            manifest = self._path.parent / "eval_ring" / "manifest.jsonl"
            if manifest.is_file():
                try:
                    lines = manifest.read_text(encoding="utf-8", errors="ignore").splitlines()
                    for line in reversed(lines):
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        item = HistoryItem.from_dict(row)
                        if item is not None:
                            loaded.append(item)
                        if len(loaded) >= (self._items.maxlen or 20):
                            break
                except Exception:
                    pass
        for item in loaded[: self._items.maxlen]:
            self._items.append(item)

    def _persist_locked(self) -> None:
        if not self._path:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps([i.to_dict() for i in self._items], ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            tmp.replace(self._path)
        except Exception as e:
            logger.debug(f"[RecentHistory] Persist failed: {e}")

    def resize(self, max_items: int) -> None:
        with self._lock:
            cur = list(self._items)[: max(5, int(max_items))]
            self._items = deque(cur, maxlen=max(5, int(max_items)))
            self._persist_locked()

    def add(self, item: HistoryItem) -> None:
        with self._lock:
            self._items.appendleft(item)
            self._version += 1
            self._persist_locked()

    def replace_text(self, take_id: str, wrong: str, right: str) -> Optional[HistoryItem]:
        """Replace occurrences of `wrong` with `right` in the matching history item's final_text."""
        tid = (take_id or "").strip()
        if not tid or not wrong or not right:
            return None
        with self._lock:
            items = list(self._items)
            for idx, item in enumerate(items):
                if item.take_id != tid:
                    continue
                new_text = item.final_text.replace(wrong, right) if wrong in item.final_text else item.final_text
                if new_text == item.final_text:
                    return item
                updated = HistoryItem(
                    take_id=item.take_id,
                    timestamp=item.timestamp,
                    raw_text=item.raw_text,
                    final_text=new_text,
                    app_name=item.app_name,
                    duration_sec=item.duration_sec,
                    total_ms=item.total_ms,
                    pasted=item.pasted,
                    note=item.note,
                )
                items[idx] = updated
                self._items = deque(items, maxlen=self._items.maxlen)
                self._version += 1
                self._persist_locked()
                return updated
        return None

    def list_items(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [i.to_dict() for i in self._items]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._version += 1
            self._persist_locked()

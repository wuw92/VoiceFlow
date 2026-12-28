# coding: utf-8
"""Unified hotkey specification parser, validator, and display formatter.

Supports four hotkey shapes:
- Mouse side buttons: "x1", "x2"
- Single keyboard key: standalone modifiers ("right_ctrl", "alt_gr", ...) or
  function/special keys ("f1".."f24", "caps_lock", "pause", "insert", ...)
- Modifier-only chord (2+ distinct modifier groups): e.g. "ctrl+win", "ctrl+alt"
- Modifier + primary key combo: e.g. "alt+space", "ctrl+shift+space", "ctrl+alt+v"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Tuple

_MOUSE_KEYS: Dict[str, str] = {
    "x1": "鼠标后退键",
    "x2": "鼠标前进键",
}

# Modifier groups: (canonical_token, vk_tuple, group_name, display_label)
_MODIFIER_DEFS: Dict[str, Tuple[Tuple[int, ...], str, str]] = {
    "ctrl": ((0xA2, 0xA3), "ctrl", "Ctrl"),
    "left_ctrl": ((0xA2,), "ctrl", "左 Ctrl"),
    "right_ctrl": ((0xA3,), "ctrl", "右 Ctrl"),
    "alt": ((0xA4, 0xA5), "alt", "Alt"),
    "alt_l": ((0xA4,), "alt", "左 Alt"),
    "alt_gr": ((0xA5,), "alt", "右 Alt"),
    "shift": ((0xA0, 0xA1), "shift", "Shift"),
    "left_shift": ((0xA0,), "shift", "左 Shift"),
    "right_shift": ((0xA1,), "shift", "右 Shift"),
    "win": ((0x5B, 0x5C), "win", "Win"),
    "left_win": ((0x5B,), "win", "左 Win"),
    "right_win": ((0x5C,), "win", "右 Win"),
}

_MOD_GROUP_ORDER = {"ctrl": 0, "alt": 1, "shift": 2, "win": 3}

# Standalone non-modifier keys allowed without a modifier
_STANDALONE_SPECIAL_KEYS: Dict[str, Tuple[int, str]] = {
    "caps_lock": (0x14, "Caps Lock"),
    "scroll_lock": (0x91, "Scroll Lock"),
    "pause": (0x13, "Pause"),
    "insert": (0x2D, "Insert"),
    "delete": (0x2E, "Delete"),
    "home": (0x24, "Home"),
    "end": (0x23, "End"),
    "page_up": (0x21, "Page Up"),
    "page_down": (0x22, "Page Down"),
    "num_lock": (0x90, "Num Lock"),
    "print_screen": (0x2C, "Print Screen"),
    **{f"f{i}": (0x6F + i, f"F{i}") for i in range(1, 25)},
}

# Additional keys allowed ONLY as the primary key in a modifier+key combo
_COMBO_ONLY_KEYS: Dict[str, Tuple[int, str]] = {
    "space": (0x20, "Space"),
    "tab": (0x09, "Tab"),
    "enter": (0x0D, "Enter"),
    "backspace": (0x08, "Backspace"),
    "up": (0x26, "↑"),
    "down": (0x28, "↓"),
    "left": (0x25, "←"),
    "right": (0x27, "→"),
    "backquote": (0xC0, "`"),
    "minus": (0xBD, "-"),
    "equal": (0xBB, "="),
    "bracket_left": (0xDB, "["),
    "bracket_right": (0xDD, "]"),
    "backslash": (0xDC, "\\"),
    "semicolon": (0xBA, ";"),
    "quote": (0xDE, "'"),
    "comma": (0xBC, ","),
    "period": (0xBE, "."),
    "slash": (0xBF, "/"),
    **{chr(c): (c - 32, chr(c).upper()) for c in range(ord("a"), ord("z") + 1)},
    **{str(d): (0x30 + d, str(d)) for d in range(10)},
}

_PRIMARY_KEYS: Dict[str, Tuple[int, str]] = {
    **_STANDALONE_SPECIAL_KEYS,
    **_COMBO_ONLY_KEYS,
}

_TOKEN_ALIASES: Dict[str, str] = {
    "right_alt": "alt_gr",
    "alt_r": "alt_gr",
    "ralt": "alt_gr",
    "left_alt": "alt_l",
    "lalt": "alt_l",
    "ctrl_r": "right_ctrl",
    "rctrl": "right_ctrl",
    "ctrl_l": "left_ctrl",
    "lctrl": "left_ctrl",
    "control": "ctrl",
    "shift_r": "right_shift",
    "rshift": "right_shift",
    "shift_l": "left_shift",
    "lshift": "left_shift",
    "meta": "win",
    "super": "win",
    "cmd": "win",
    "win_l": "left_win",
    "lwin": "left_win",
    "win_r": "right_win",
    "rwin": "right_win",
    "capslock": "caps_lock",
    "scrolllock": "scroll_lock",
    "numlock": "num_lock",
    "printscreen": "print_screen",
    "pgup": "page_up",
    "pgdn": "page_down",
    "ins": "insert",
    "del": "delete",
    "return": "enter",
    "`": "backquote",
    "~": "backquote",
    "-": "minus",
    "=": "equal",
    "[": "bracket_left",
    "]": "bracket_right",
    "\\": "backslash",
    ";": "semicolon",
    "'": "quote",
    ",": "comma",
    ".": "period",
    "/": "slash",
    "esc": "escape",
}

ALL_MODIFIER_VKS: FrozenSet[int] = frozenset(
    vk for vks, _, _ in _MODIFIER_DEFS.values() for vk in vks
)


@dataclass(frozen=True)
class HotkeySpec:
    canonical: str
    kind: str  # "mouse" | "single" | "chord" | "combo"
    label: str
    # For kind == "single": primary_vks holds the target VKs.
    # For kind == "chord": modifier_groups holds 2+ tuples of acceptable VKs per group.
    # For kind == "combo": modifier_groups holds 1+ tuples, primary_vks holds the single primary VK.
    modifier_groups: Tuple[Tuple[int, ...], ...] = ()
    primary_vks: Tuple[int, ...] = ()
    is_bare_alt: bool = False

    @property
    def input_type(self) -> str:
        return "mouse" if self.kind == "mouse" else "keyboard"


def _canon_token(raw_tok: str) -> str:
    t = raw_tok.strip().lower().replace(" ", "_")
    return _TOKEN_ALIASES.get(t, t)


def parse_hotkey(raw: str) -> HotkeySpec:
    """Parse and validate a hotkey string, raising ValueError if invalid or unsafe."""
    text = (raw or "").strip()
    if not text:
        raise ValueError("快捷键不能为空")

    parts = [_canon_token(p) for p in text.split("+") if p.strip()]
    if not parts:
        raise ValueError("快捷键不能为空")

    if len(parts) == 1:
        tok = parts[0]
        if tok in _MOUSE_KEYS:
            return HotkeySpec(canonical=tok, kind="mouse", label=_MOUSE_KEYS[tok])
        if tok == "escape":
            raise ValueError("Esc 保留用于取消听写，不能设为快捷键")
        if tok in _MODIFIER_DEFS:
            # Generic bare "ctrl"/"alt"/"shift"/"win" is ambiguous; require side-specific single modifiers
            if tok in ("ctrl", "alt", "shift", "win"):
                raise ValueError(f"单键修饰键请区分左右（如右 Ctrl、右 Alt），或搭配其他按键组成组合键")
            vks, _, lbl = _MODIFIER_DEFS[tok]
            return HotkeySpec(
                canonical=tok,
                kind="single",
                label=lbl,
                primary_vks=vks,
                is_bare_alt=(tok in ("alt_gr", "alt_l")),
            )
        if tok in _STANDALONE_SPECIAL_KEYS:
            vk, lbl = _STANDALONE_SPECIAL_KEYS[tok]
            return HotkeySpec(canonical=tok, kind="single", label=lbl, primary_vks=(vk,))
        if tok in _COMBO_ONLY_KEYS:
            _, lbl = _COMBO_ONLY_KEYS[tok]
            raise ValueError(f"按键 {lbl} 不能单独作为快捷键，请搭配 Ctrl/Alt/Shift/Win 使用")
        raise ValueError(f"不支持的快捷键: {raw}")

    # Multi-part: chord (2+ modifiers) or combo (1+ modifiers + 1 primary key)
    mods_by_group: Dict[str, Tuple[str, Tuple[int, ...], str]] = {}
    primaries: List[Tuple[str, int, str]] = []
    for tok in parts:
        if tok in _MOUSE_KEYS:
            raise ValueError("鼠标侧键不支持与其他按键组合")
        if tok == "escape":
            raise ValueError("Esc 保留用于取消听写，不能用于快捷键组合")
        if tok in _MODIFIER_DEFS:
            vks, grp, lbl = _MODIFIER_DEFS[tok]
            if grp in mods_by_group:
                raise ValueError(f"快捷键中重复包含了 {grp.upper()} 修饰键")
            mods_by_group[grp] = (tok, vks, lbl)
        elif tok in _PRIMARY_KEYS:
            vk, lbl = _PRIMARY_KEYS[tok]
            primaries.append((tok, vk, lbl))
        else:
            raise ValueError(f"不支持的按键: {tok}")

    if len(primaries) > 1:
        raise ValueError("组合键最多只能包含一个普通按键")

    ordered_groups = sorted(mods_by_group.items(), key=lambda item: _MOD_GROUP_ORDER[item[0]])
    mod_tokens = [tok for _, (tok, _, _) in ordered_groups]
    mod_vks = tuple(vks for _, (_, vks, _) in ordered_groups)
    mod_labels = [lbl for _, (_, _, lbl) in ordered_groups]

    if not primaries:
        if len(ordered_groups) < 2:
            raise ValueError("修饰键组合至少需要两个不同的修饰键（例如 Ctrl + Win）")
        return HotkeySpec(
            canonical="+".join(mod_tokens),
            kind="chord",
            label=" + ".join(mod_labels),
            modifier_groups=mod_vks,
            is_bare_alt=False,
        )

    if not ordered_groups:
        raise ValueError("组合键至少需要包含一个修饰键（Ctrl/Alt/Shift/Win）")

    p_tok, p_vk, p_lbl = primaries[0]
    return HotkeySpec(
        canonical="+".join(mod_tokens + [p_tok]),
        kind="combo",
        label=" + ".join(mod_labels + [p_lbl]),
        modifier_groups=mod_vks,
        primary_vks=(p_vk,),
        is_bare_alt=False,
    )


_DOM_MOD_CODES: Tuple[Tuple[str, str], ...] = (
    ("ControlLeft", "left_ctrl"),
    ("ControlRight", "right_ctrl"),
    ("AltLeft", "alt_l"),
    ("AltRight", "alt_gr"),
    ("ShiftLeft", "left_shift"),
    ("ShiftRight", "right_shift"),
    ("MetaLeft", "left_win"),
    ("MetaRight", "right_win"),
)

_DOM_KEY_CODES: Dict[str, str] = {
    "CapsLock": "caps_lock", "ScrollLock": "scroll_lock", "Pause": "pause",
    "Insert": "insert", "Delete": "delete", "Home": "home", "End": "end",
    "PageUp": "page_up", "PageDown": "page_down", "NumLock": "num_lock", "PrintScreen": "print_screen",
    "Space": "space", "Tab": "tab", "Enter": "enter", "Backspace": "backspace",
    "ArrowUp": "up", "ArrowDown": "down", "ArrowLeft": "left", "ArrowRight": "right",
    "Backquote": "backquote", "Minus": "minus", "Equal": "equal",
    "BracketLeft": "bracket_left", "BracketRight": "bracket_right", "Backslash": "backslash",
    "Semicolon": "semicolon", "Quote": "quote", "Comma": "comma", "Period": "period", "Slash": "slash",
}


def export_browser_hotkey_tables() -> Dict[str, Any]:
    """Single source of truth for browser Settings UI KeyboardEvent.code mapping tables."""
    mod_code_map = {
        dom_code: {
            "token": tok,
            "group": _MODIFIER_DEFS[tok][1],
            "label": _MODIFIER_DEFS[tok][2],
        }
        for dom_code, tok in _DOM_MOD_CODES
    }
    mod_group_label = {
        grp: _MODIFIER_DEFS[grp][2]
        for grp in _MOD_GROUP_ORDER
    }
    code_key_map = {
        dom_code: tok
        for dom_code, tok in _DOM_KEY_CODES.items()
        if tok in _PRIMARY_KEYS
    }
    return {
        "mod_code_map": mod_code_map,
        "mod_group_order": dict(_MOD_GROUP_ORDER),
        "mod_group_label": mod_group_label,
        "code_key_map": code_key_map,
    }


def normalize_hotkey(raw: str, *, fallback: str = "alt_gr") -> str:
    """Return canonical hotkey string, or fallback if invalid."""
    try:
        return parse_hotkey(raw).canonical
    except ValueError:
        return fallback

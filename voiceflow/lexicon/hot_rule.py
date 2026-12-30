# coding: utf-8
"""
规则纠错器 (Rule Corrector)

基于正则表达式的精确规则替换。
适用于固定格式的替换（单位、符号、格式等）。

使用方法示例：
```python
corrector = RuleCorrector()
corrector.update_rules('''
    毫安时  =  mAh
    伏特   =   V
    赫兹   =   Hz
    (艾特)\\s*(\\w+)\\s*(点)\\s*(\\w+)    =    @$2.$4
''')

corrector.correct('这款手机有5000毫安时的大电池')  # 输出：这款手机有5000mAh的大电池
corrector.correct('国内交流电一般是50赫兹')       # 输出：国内交流电一般是50Hz
```
"""

import re
from threading import Lock
from typing import Dict


class RuleCorrector:
    """规则纠错器 - 基于规则表达式的精确替换"""

    def __init__(self):
        self.patterns: Dict[str, str] = {}
        self._lock = Lock()

    def update_rules(self, rule_text: str) -> int:
        """
        更新规则词典（线程安全）

        Args:
            rule_text: 规则文本，每行一条，格式为 "正则模式 = 替换文本"

        Returns:
            加载的规则数量
        """
        new_patterns = {}

        for raw_line in rule_text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue

            src, dst = line.split('=', 1)
            src = src.strip()
            replacement = dst.strip().replace(r'\s', ' ')
            if not src:
                continue
            if src.lower().startswith('re:'):
                pattern = src[3:].strip()
            else:
                # Default to safe literal matching (handles C++, foo.bar, etc.) with ASCII word boundaries
                escaped = re.escape(src)
                prefix = r'(?<![A-Za-z0-9_])' if src[0].isascii() and src[0].isalnum() else ''
                suffix = r'(?![A-Za-z0-9_])' if src[-1].isascii() and src[-1].isalnum() else ''
                pattern = f'{prefix}{escaped}{suffix}'
            if pattern:
                new_patterns[pattern] = replacement

        with self._lock:
            self.patterns = new_patterns

        return len(new_patterns)

    def substitute(self, text: str) -> str:
        """
        执行规则替换

        Args:
            text: 原始文本

        Returns:
            替换后的文本
        """
        if not text or not self.patterns:
            return text

        result = text

        with self._lock:
            patterns = self.patterns.copy()

        for pattern, replacement in patterns.items():
            try:
                # Use callable replacement for literal safety unless explicit regex backrefs exist
                if re.search(r'\\[1-9g<]', replacement):
                    result = re.sub(pattern, replacement, result)
                else:
                    result = re.sub(pattern, lambda _m, r=replacement: r, result)
            except Exception:
                # 忽略无效的正则表达式
                pass

        return result

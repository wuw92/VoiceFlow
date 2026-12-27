# coding: utf-8
"""Read-only vendored ASR inference runtimes (Fun-ASR-Nano & SenseVoice-Small)."""

from voiceflow.logging_setup import logger


class _NullConsole:
    def print(self, *args, **kwargs):
        pass


console = _NullConsole()

__all__ = ["logger", "console"]

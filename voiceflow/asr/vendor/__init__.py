# coding: utf-8
"""Vendored zero-PyTorch ASR inference runtimes (Fun-ASR-Nano, Qwen3-ASR & SenseVoice-Small)."""

from voiceflow.logging_setup import logger


class _NullConsole:
    def print(self, *args, **kwargs):
        pass


console = _NullConsole()

__all__ = ["logger", "console"]

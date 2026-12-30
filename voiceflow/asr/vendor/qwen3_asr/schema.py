# coding=utf-8
from dataclasses import dataclass, field
from typing import List


@dataclass
class DecodeResult:
    """LLM 解码内核输出标准化"""
    text: str = ""
    new_text: str = ""
    stable_tokens: List[int] = field(default_factory=list)
    t_prefill: float = 0.0
    t_generate: float = 0.0
    n_prefill: int = 0
    n_generate: int = 0
    is_aborted: bool = False


@dataclass
class ASREngineConfig:
    """ASR 识别引擎配置"""
    model_dir: str
    encoder_frontend_fn: str = "qwen3_asr_encoder_frontend.int4.onnx"
    encoder_backend_fn: str = "qwen3_asr_encoder_backend.int4.onnx"
    llm_fn: str = "qwen3_asr_llm.q4_k.gguf"

    onnx_provider: str = "CPU"
    llm_use_gpu: bool = True
    dml_pad_to: int = 40
    n_ctx: int = 2048
    n_threads: int = 0
    n_threads_batch: int = 0
    chunk_size: float = 40.0
    verbose: bool = True

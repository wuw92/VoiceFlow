"""FunASR-GGUF 数据类型定义。"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ASREngineConfig:
    encoder_onnx_path: str
    ctc_onnx_path: str
    decoder_gguf_path: str
    tokens_path: str
    enable_ctc: bool = True
    n_predict: int = 512
    n_threads: Optional[int] = None
    n_threads_batch: Optional[int] = None
    n_ubatch: int = 512
    similar_threshold: float = 0.6
    max_hotwords: int = 10
    sample_rate: int = 16000
    onnx_provider: str = "CPU"
    ctc_topk: int = 20
    dml_pad_to: int = 30
    llm_use_gpu: bool = True
    vulkan_force_fp32: bool = False
    hotwords: List[str] = field(default_factory=list)
    verbose: bool = True


@dataclass
class CTCResult:
    text: str
    timestamp: float
    score: float = 1.0


@dataclass
class LLMDecodeResult:
    text: str = ""
    n_gen: int = 0
    t_inject: float = 0.0
    t_gen: float = 0.0
    is_aborted: bool = False


__all__ = [
    "ASREngineConfig",
    "CTCResult",
    "LLMDecodeResult",
]

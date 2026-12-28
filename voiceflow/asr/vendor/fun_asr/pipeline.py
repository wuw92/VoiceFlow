import numpy as np
from typing import Optional

from . import logger
from .models import Models
from .llm_decoder import LLMDecoder


class InferencePipeline:
    """ASR 核心指挥者：负责调度音频编码、CTC 热词召回、Prompt 构建及 LLM 推理。"""

    def __init__(self, models: Models):
        self.models = models
        self.llm_decoder = LLMDecoder(models)

    def transcribe(
        self,
        audio_data: np.ndarray,
        *,
        language: Optional[str] = None,
        context: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 50,
    ) -> str:
        if audio_data is None or len(audio_data) < 1600:
            return ""

        samples = audio_data.astype(np.float32, copy=False)
        audio_embd, enc_output = self.models.encoder.encode(samples)
        _ctc_results, hotwords, _ctc_times = self.models.ctc_decoder.decode(
            enc_output,
            self.models.config.enable_ctc,
            self.models.config.max_hotwords,
            top_k=self.models.config.ctc_topk,
        )
        p_embd, s_embd, _n_p, _n_s, _p_text = self.models.prompt_builder.build_prompt(
            hotwords, language, context
        )
        full_embd = np.concatenate([p_embd, audio_embd.astype(np.float32), s_embd], axis=0)
        n_input_tokens = full_embd.shape[0]

        llm_res = None
        current_temp = temperature
        for retry_idx in range(7):
            if retry_idx > 0:
                logger.warning(f"[FunASR] 解码熔断重试 ({retry_idx}/6, temp={current_temp:.1f})")
            llm_res = self.llm_decoder.decode(
                full_embd,
                n_input_tokens,
                self.models.config.n_predict,
                temperature=current_temp,
                top_p=top_p,
                top_k=top_k,
            )
            if not llm_res.is_aborted:
                break
            current_temp += 0.3
        if llm_res.is_aborted:
            raise RuntimeError("Fun-ASR decoder repetition-loop abort")
        return llm_res.text.strip()



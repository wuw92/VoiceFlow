import numpy as np
from typing import Optional

from . import logger
from .utils import timer
from .schema import DecodeResult, Timings, RecognitionStream
from .models import Models
from .llm_decoder import LLMDecoder


class InferencePipeline:
    """ASR 核心指挥者 (Conductor)：负责调度音频编码、CTC 解码、Prompt 构建及 LLM 推理等细粒度组件"""
    def __init__(self, models: Models):
        self.models = models
        self.llm_decoder = LLMDecoder(models)

    def create_stream(self) -> RecognitionStream:
        """创建识别流"""
        return RecognitionStream(sample_rate=self.models.config.sample_rate)

    def decode_stream(
        self,
        stream: RecognitionStream,
        language: Optional[str] = None,
        context: Optional[str] = None,
        temperature: float = 0.3,
        top_p: float = 1.0,
        top_k: int = 50,
    ) -> DecodeResult:
        timings = Timings()

        if len(stream.audio_data) < 1600:
            return DecodeResult(text="", timings=timings)

        # 1. Encode
        (audio_embd, enc_output), timings.encode = timer(self.models.encoder.encode, stream.audio_data)

        # 2. CTC Decoding
        (ctc_results, hotwords, _ctc_times), timings.ctc = timer(
            self.models.ctc_decoder.decode,
            enc_output,
            self.models.config.enable_ctc,
            self.models.config.max_hotwords,
            top_k=self.models.config.ctc_topk,
        )

        # 3. Prompt Builder
        (p_embd, s_embd, n_p, n_s, _p_text), timings.prepare = timer(
            self.models.prompt_builder.build_prompt, hotwords, language, context
        )

        # 4. LLM Decoding Loop: 若熔断则加温重试（总共最多解码7次，最后的温度是2.1）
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
        text = llm_res.text.strip()
        timings.inject = llm_res.t_inject
        timings.llm_generate = llm_res.t_gen

        stream.set_result(text=text)

        return DecodeResult(
            text=text,
            ctc_results=ctc_results,
            audio_embd=audio_embd,
            n_prefix=n_p,
            n_suffix=n_s,
            n_gen=llm_res.n_gen,
            timings=timings,
            hotwords=hotwords,
            is_aborted=llm_res.is_aborted,
        )



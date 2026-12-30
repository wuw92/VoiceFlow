# coding=utf-8
import os
import time
import codecs
import numpy as np
from collections import deque
from typing import Optional

from .schema import DecodeResult, ASREngineConfig
from .encoder import QwenAudioEncoder
from . import llama, logger


class QwenASREngine:
    """Qwen3-ASR 推理引擎 (GGUF 后端)"""
    def __init__(self, config: ASREngineConfig):
        self.config = config
        self.verbose = config.verbose
        if self.verbose: print(f"--- [QwenASR] 初始化引擎 (Provider: {config.onnx_provider}) ---")
        
        # 路径解析
        llm_gguf = os.path.join(config.model_dir, config.llm_fn)
        frontend_path = os.path.join(config.model_dir, config.encoder_frontend_fn)
        backend_path = os.path.join(config.model_dir, config.encoder_backend_fn)

        # 1. 初始化 Encoder
        self.encoder = QwenAudioEncoder(
            frontend_path=frontend_path,
            backend_path=backend_path,
            onnx_provider=config.onnx_provider,
            dml_pad_to=config.dml_pad_to,
            verbose=self.verbose
        )
        
        # 2. 加载识别 LLM
        self.model = llama.LlamaModel(llm_gguf, use_gpu=config.llm_use_gpu)
        self.embedding_table = llama.get_token_embeddings_gguf(llm_gguf)
        self.ctx = llama.LlamaContext(
            self.model,
            n_ctx=config.n_ctx,
            n_batch=4096,
            embeddings=False,
            n_threads=config.n_threads or None,
            n_threads_batch=config.n_threads_batch or None,
        )

        # 缓存 Token ID
        self.ID_IM_START = self.model.token_to_id("<|im_start|>")
        self.ID_IM_END = self.model.token_to_id("<|im_end|>")
        self.ID_AUDIO_START = self.model.token_to_id("<|audio_start|>")
        self.ID_AUDIO_END = self.model.token_to_id("<|audio_end|>")
        self.ID_ASR_TEXT = self.model.token_to_id("<asr_text>")

    def shutdown(self):
        import gc
        self.ctx = None
        self.model = None
        self.encoder = None
        if self.embedding_table is not None:
            if hasattr(self.embedding_table, "close"):
                self.embedding_table.close()
            self.embedding_table = None
        gc.collect()
        if self.verbose: print("--- [QwenASR] 引擎已关闭 ---")

    def _build_prompt_embd(self, audio_embd: np.ndarray, prefix_text: str, context: Optional[str], language: Optional[str]):
        """构造用于 LLM 输入的 Embedding 序列 (区块化打包模式)"""
        def tk(t): return self.model.tokenize(t)

        # 1. 区块 A: 音频之前的所有内容 (System + User Header)
        prefix_str = f"system\n{context or 'You are a helpful assistant.'}"
        prefix_tokens = [self.ID_IM_START] + tk(prefix_str) + [self.ID_IM_END] + \
                        [self.ID_IM_START] + tk("user\n") + [self.ID_AUDIO_START]
        
        # 2. 区块 B: 音频之后的所有内容 (Instruction + Assistant Header + History)
        suffix_head = f"assistant\n"
        if language: suffix_head += f"language {language}"
        
        suffix_tokens = [self.ID_AUDIO_END] + [self.ID_IM_END] + \
                        [self.ID_IM_START] + tk(suffix_head) + [self.ID_ASR_TEXT] + tk(prefix_text)

        # 3. 统计并拼接
        n_pre, n_aud, n_suf = len(prefix_tokens), audio_embd.shape[0], len(suffix_tokens)
        total_embd = np.zeros((n_pre + n_aud + n_suf, self.model.n_embd), dtype=np.float32)
        
        total_embd[:n_pre] = self.embedding_table[prefix_tokens]
        total_embd[n_pre : n_pre + n_aud] = audio_embd
        total_embd[n_pre + n_aud:] = self.embedding_table[suffix_tokens]
        
        return total_embd

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        context: Optional[str] = None,
        language: Optional[str] = None,
        temperature: float = 0.0,
    ) -> str:
        """Transcribe a single 16kHz float32 audio segment into text."""
        if audio is None or len(audio) < 1600:
            return ""
        samples = audio.astype(np.float32, copy=False)
        max_samples = int(self.config.chunk_size * 16000)
        if len(samples) > max_samples:
            samples = samples[:max_samples]
        audio_embd, _ = self.encoder.encode(samples)
        full_embd = self._build_prompt_embd(
            audio_embd=audio_embd,
            prefix_text="",
            context=context,
            language=language,
        )
        res = self._safe_decode(
            full_embd,
            prefix_text="",
            rollback_num=5,
            is_last_chunk=True,
            temperature=temperature,
        )
        return (res.text or "").strip()

    def _decode(
        self, 
        full_embd: np.ndarray,
        prefix_text: str, 
        rollback_num: int,
        is_last_chunk: bool = False, 
        temperature: float = 0.4, 
    ) -> DecodeResult:
        """底层方法：执行单次 LLM 生成循环（物理推理）"""
        result = DecodeResult()
        
        total_len = full_embd.shape[0]
        pos_base = np.arange(0, total_len, dtype=np.int32)
        pos_arr = np.concatenate([pos_base, pos_base, pos_base, np.zeros(total_len, dtype=np.int32)])
        batch = llama.LlamaBatch(max(total_len * 4, 8192), self.model.n_embd, 1)
        batch.set_embd(full_embd, pos=pos_arr)
        
        # 1. Prefill
        self.ctx.clear_kv_cache()
        t_pre_start = time.time()
        self.ctx.decode(batch)
        prefill_time = time.time() - t_pre_start
        
        # 2. Generation Loop（使用新采样器和随机种子）
        t_gen_start = time.time()
        n_gen_tokens = 0
        display_queue = deque()
        stable_tokens = []
        stable_text_acc = ""
        text_decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        
        # 每次解码使用新的随机种子
        seed = int(np.random.randint(0, 2**31 - 1))
        with llama.LlamaSampler(temperature=temperature, seed=seed) as sampler:
            last_sampled_token = sampler.sample(self.ctx.ptr)
            for _ in range(512): # Max new tokens per chunk
                if last_sampled_token in [self.model.eos_token, self.ID_IM_END]:
                    break
                
                if self.ctx.decode_token(last_sampled_token) != 0:
                    break
                
                display_queue.append(last_sampled_token)
                if len(display_queue) > rollback_num:
                    ready_token = display_queue.popleft()
                    stable_tokens.append(ready_token)
                    piece = text_decoder.decode(self.model.token_to_bytes(ready_token))
                    if piece:
                        stable_text_acc += piece
                
                # 熔断检查：检测重复循环
                if len(stable_tokens) > 15:
                    if len(set(stable_tokens[-15:])) <= 3:
                        result.is_aborted = True
                        break
                
                last_sampled_token = sampler.sample(self.ctx.ptr)
                n_gen_tokens += 1
            
        gen_time = time.time() - t_gen_start
        del batch
            
        if is_last_chunk and not result.is_aborted:
            while display_queue:
                t = display_queue.popleft()
                stable_tokens.append(t)
                piece = text_decoder.decode(self.model.token_to_bytes(t))
                if piece:
                    stable_text_acc += piece
            final_p = text_decoder.decode(b"", final=True)
            if final_p: 
                stable_text_acc += final_p
        
        # 填充结果（内核输出标准化）
        result.text = stable_text_acc
        result.stable_tokens = stable_tokens
        result.t_prefill = prefill_time
        result.t_generate = gen_time
        result.n_prefill = total_len
        result.n_generate = n_gen_tokens
        return result

    def _safe_decode(
        self, 
        full_embd: np.ndarray, 
        prefix_text: str, 
        rollback_num: int, 
        is_last_chunk: bool, 
        temperature: float, 
    ) -> DecodeResult:
        """带熔断加温重试的高层推理封装"""
        res = DecodeResult()
        for i in range(4):
            res = self._decode(full_embd, prefix_text, rollback_num, is_last_chunk, temperature)
            if not res.is_aborted:
                break
            temperature += 0.3
            logger.warning(f"[QwenASR] 解码熔断重试 ({i + 1}/4, temp={temperature:.1f})")
        if res.is_aborted:
            raise RuntimeError("Qwen3-ASR decoder repetition-loop abort")
        return res

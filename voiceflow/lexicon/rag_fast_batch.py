# coding: utf-8
"""RapidFuzz 批量音素粗筛检索器（纯 Python 整数编码 + C++ 滑动匹配与掩码剥离）。"""
from typing import List, Dict, Tuple
import time

from voiceflow.logging_setup import logger
from .algo_phoneme import Phoneme
import rapidfuzz.fuzz as _fuzz
import rapidfuzz.distance.OSA as _OSA
import rapidfuzz.process as _process


class PhonemeEncoder:
    """轻量纯 Python 音素整数编码器。"""

    def __init__(self):
        self._str_to_int: Dict[str, int] = {}
        self._next_id: int = 1

    def encode(self, phoneme_str: str) -> int:
        code = self._str_to_int.get(phoneme_str)
        if code is None:
            code = self._next_id
            self._str_to_int[phoneme_str] = code
            self._next_id += 1
        return code

    def encode_sequence(self, phonemes: List[str]) -> List[int]:
        return [self.encode(p) for p in phonemes]


class FastRAG:
    """
    RapidFuzz 全局批量加速版 RAG 检索器
    """

    def __init__(self, threshold: float = 0.6):
        self.threshold = threshold
        self.encoder = PhonemeEncoder()
        # {(hw, tuple_codes): codes}
        self.hotwords: Dict[Tuple[str, Tuple[int, ...]], List[int]] = {}
        self.hotword_count = 0

    def add_hotwords(self, hotwords: Dict[str, List[List[Phoneme]]]):
        """批量添加热词"""
        for hw, phoneme_lists in hotwords.items():
            for phonemes in phoneme_lists:
                if phonemes:
                    phoneme_strs = [p.value for p in phonemes]
                    codes = self.encoder.encode_sequence(phoneme_strs)
                    self.hotwords[(hw, tuple(codes))] = codes
                    self.hotword_count += 1

    def search(self, input_phonemes: List[Phoneme], top_k: int = 0) -> List[Tuple[str, float, int]]:
        """检索相关热词（top_k <= 0 时不限制，返回全部）"""
        if not input_phonemes or not self.hotwords:
            return []

        t_start = time.perf_counter()
        phoneme_strs = [p.value for p in input_phonemes]
        input_list = self.encoder.encode_sequence(phoneme_strs)
        pr_cutoff = self.threshold * 100

        t_step1_start = time.perf_counter()
        # 一次性调用 C++ 批量匹配，过滤 99.9% 绝不可能匹配的候选词
        matches = _process.extract(
            input_list,
            self.hotwords,
            scorer=_fuzz.partial_ratio,
            score_cutoff=pr_cutoff,
            limit=None
        )
        t_step1_end = time.perf_counter()
        step1_ms = (t_step1_end - t_step1_start) * 1000

        t_step2_start = time.perf_counter()
        results = []
        for match_val, score, key in matches:
            hw, hw_tuple = key
            hw_list = list(hw_tuple)
            hw_len = len(hw_list)
            osa_cutoff = int(hw_len * (1 - self.threshold))

            # 拷贝一份输入用于剥离匹配区间，支持多处匹配
            remaining_input = list(input_list)
            
            while True:
                # 寻找全局上的精确对齐
                alignment = _fuzz.partial_ratio_alignment(
                    remaining_input, hw_list, score_cutoff=pr_cutoff
                )
                if alignment is None:
                    break

                # 避免重复提取：若当前最佳对齐范围与已掩码的部分重合，则停止
                if any(remaining_input[idx] == -1 for idx in range(alignment.src_start, alignment.src_end)):
                    break

                aligned = input_list[alignment.src_start:alignment.src_end]
                dist = _OSA.distance(
                    aligned, hw_list, score_cutoff=osa_cutoff
                )
                
                if dist <= osa_cutoff:
                    score = 1.0 - (dist / hw_len)
                    end_pos = alignment.src_start + hw_len
                    results.append((hw, round(score, 3), end_pos))

                # 掩码匹配过的区间（置为 -1，不影响后续索引计算）
                for idx in range(alignment.src_start, alignment.src_end):
                    remaining_input[idx] = -1

        # 对 (hw, end_pos) 去重，保留最高分
        final = {}
        for hw, score, end_pos in results:
            key = (hw, end_pos)
            if key not in final or score > final[key][0]:
                final[key] = (score, end_pos)

        results = [(hw, score, end_pos) for (hw, _), (score, end_pos) in final.items()]
        results.sort(key=lambda x: x[1], reverse=True)
        t_step2_end = time.perf_counter()
        step2_ms = (t_step2_end - t_step2_start) * 1000
        
        # 输出每次检索各阶段的时间细节，便于协调分析
        logger.debug(
            f"FastRAG_batch.search - "
            f"第一步(extract 粗筛) 耗时: {step1_ms:.2f}ms, 候选数: {len(matches)} | "
            f"第二步(对齐+掩码) 耗时: {step2_ms:.2f}ms, 最终匹配数: {len(results)}"
        )

        return results if top_k <= 0 else results[:top_k]

# Third-Party Notices & Attributions

VoiceFlow incorporates adapted open-source components and downloads third-party prebuilt runtimes/models on demand. All trademarks and copyrights belong to their respective owners.

## Redistributed / Adapted Source Components

1. **CapsWriter-Offline** (`https://github.com/HaujetZhao/CapsWriter-Offline`)
   - **License:** MIT License (Copyright (c) HaujetZhao)
   - **Included / Adapted Paths:**
     - `voiceflow/asr/vendor/fun_asr/` (Fun-ASR-Nano inference runtime)
     - `voiceflow/asr/vendor/qwen3_asr/` (Qwen3-ASR inference runtime)
     - `voiceflow/asr/vendor/sensevoice/` (SenseVoice-Small inference runtime)
     - `voiceflow/asr/llama_runtime.py` (llama.cpp ctypes binding, unified & modified for thread-safe lazy initialization)
     - `voiceflow/lexicon/{algo_calc,algo_phoneme,hot_phoneme,hot_rule,rag_fast_batch}.py` (phoneme & rule hotword correction)

## Separately Downloaded Runtimes & Models (Not Redistributed in Git)

Downloaded on demand by `voiceflow/models_manager.py` directly from upstream releases:

1. **llama.cpp** (`https://github.com/ggml-org/llama.cpp`) — MIT License
2. **Silero VAD** (`https://github.com/snakers4/silero-vad`) — MIT License
3. **Fun-ASR-Nano-2512** (`https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512`) — Apache-2.0 License
4. **Qwen3-ASR-1.7B** (`https://huggingface.co/Qwen/Qwen3-ASR-1.7B`) — Apache-2.0 License
5. **SenseVoiceSmall** (`https://huggingface.co/FunAudioLLM/SenseVoiceSmall`) — FunASR Model License v1.1

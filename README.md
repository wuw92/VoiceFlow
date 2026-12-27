# VoiceFlow

本地优先、开箱即用的 Windows 单进程语音输入应用。

## 核心特点

- **默认完全本地运行**：语音识别与 Silero VAD 均在本机执行；所有个人配置、常用词、历史记录、日志与录音存放在 `%LOCALAPPDATA%\VoiceFlow\`，与源码仓库彻底隔离。
- **硬件自适应与游戏友好**：
  - 带独立显卡（NVIDIA / AMD / Intel Arc）的电脑自动推荐 `Vulkan` GPU 运行时 + `Qwen3-ASR`，默认开启 **闲置 10 分钟自动释放显存**（不抢游戏 VRAM，按热键异步预唤醒）；
  - 无独显电脑默认使用 `CPU` 运行时 + `Fun-ASR-Nano`（亦可选轻量省内存的 `SenseVoice`）。
- **低延迟且不常驻占麦**：启动时预热一次音频设备随即释放；平时完全关闭麦克风（不锁蓝牙耳机 HFP 通话模式、不干扰 Teams/会议软件、不常亮红麦图标）；听写后保持 30 秒热态供连续说话（保留 300ms 预录），闲置超时自动释放，再次按需开麦仅约 20ms。
- **零维护上下文与词库进化**：
  - **工作区临时热词**：本地离线 ASR 自动提取前台窗口标题、光标邻近词与编辑器/终端目录及 Git 分支名作为当次临时热词，用完即弃，不污染全局常用词；
  - **改字静默学习**：粘贴后静默观察你对专有名词或同音错字的稳定修改（零键盘记录、2 次确认晋升），自动收录并在设置页标注 `自动` 标签，手动删除后永久屏蔽不再添加。
- **可选标准 OpenAI 兼容润色**：默认关闭，按需填写任意标准 `/v1/chat/completions` 接口（支持 OpenAI、Ollama、LM Studio 或本地兼容代理），带可配置超时熔断与防胡改保护；发送窗口上下文需显式勾选授权。

## 快速开始（Windows 10 / 11）

```powershell
git clone https://github.com/wuw92/VoiceFlow.git
cd VoiceFlow
.\setup.bat
```

双击桌面 **VoiceFlow** 图标启动：首次运行在设置页「识别模型」中点击 **下载并使用** 即可自动拉取适配本机硬件的模型与运行时。

## 离线评测回放

默认在 `%LOCALAPPDATA%\VoiceFlow\eval_ring\` 后台异步保留最近 50 条 16kHz `.wav` 录音与元数据（纯本地不上传，超限自动覆盖，可在设置页随时关闭或清空）。运行回放脚本即可基于真实语音横向对比模型：

```powershell
.\.venv\Scripts\python.exe scripts\eval_replay.py --engine fun_asr_nano
.\.venv\Scripts\python.exe scripts\eval_replay.py --engine qwen3_asr --gpu
```

## 开源协议与致谢

本项目基于 [MIT License](LICENSE) 开源；底层复用或适配的上游引擎与模型版权说明详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

# VoiceFlow

本地优先、开箱即用的 Windows 语音输入工具——按住说话，松开直接上屏。

## 安装与使用

1. 从 [Releases](https://github.com/wuw92/VoiceFlow/releases/latest) 下载 `VoiceFlow-win-x64.zip`（Windows 10 / 11 x64，无需安装 Python 或 Git）。
2. 解压后双击 `install.bat`，程序将安装到 `%LOCALAPPDATA%\Programs\VoiceFlow\`，自动按本机硬件下载推荐模型（独显默认 Vulkan + `Qwen3-ASR`，无独显默认 CPU + `Fun-ASR-Nano`），并创建桌面与开始菜单快捷方式。
3. 再次双击快捷方式或点击系统托盘图标可打开设置页（切换模型、修改快捷键、管理常用词与历史记录）。升级时重新解压并运行 `install.bat` 即可。

```powershell
.\install.bat -Autostart            # 登录 Windows 时自动启动
.\install.bat -SkipModels -NoLaunch # 暂不下载模型与启动
.\install.bat -Model sensevoice     # 指定模型：fun_asr_nano / qwen3_asr / sensevoice
.\uninstall.bat                     # 卸载程序（默认保留个人数据与模型）
.\uninstall.bat -RemoveData         # 卸载并删除默认数据目录（也可用 -All）
```

## 核心体验

- **默认完全本地离线**：语音识别与断句均在本机执行，隐私数据不离开电脑。
- **不常驻占麦、不抢显存**：平时关闭麦克风（不锁蓝牙耳机通话模式、不干扰会议软件）；独显机器闲置时自动释放显存。
- **上下文感知与静默学习**：自动提取当前窗口与编辑器工作区术语辅助当次识别（不污染全局词库）；静默学习你反复修正的专有名词，设置页可随时删除屏蔽。
- **可选文本润色**：默认关闭，按需填写任意 OpenAI 兼容 `/v1/chat/completions` 接口（OpenAI、Ollama、LM Studio 等）；发送窗口上下文需显式开启。

## 数据目录与环境变量

个人配置、常用词、历史、日志与本地录音默认保存在 `%LOCALAPPDATA%\VoiceFlow\`，模型与运行时位于其 `models\` 与 `runtime\` 子目录。支持通过环境变量覆盖：

- `VOICEFLOW_DATA_DIR` / `VOICEFLOW_MODELS_DIR` / `VOICEFLOW_RUNTIME_DIR`：自定义数据、模型或运行时目录
- `VOICEFLOW_GITHUB_MIRROR`：自定义 GitHub Release 下载镜像前缀

## 开发者从源码运行

需要 Python 3.11+ 与 [uv](https://docs.astral.sh/uv/)：

```powershell
uv run python -m voiceflow                  # 启动应用
uv run --extra dev pytest -v                # 运行测试
uv run python scripts\build_portable.py     # 构建便携发布包到 dist\
uv run python scripts\eval_replay.py --help # 使用本地录音离线评测回放
```

## 协议与致谢

基于 [MIT License](LICENSE) 开源；复用与按需下载的第三方引擎及模型说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

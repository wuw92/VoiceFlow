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

## 普通使用 / 双机部署（推荐）

在每台 Windows 10 / 11 x64 电脑上，从 [Releases](https://github.com/wuw92/VoiceFlow/releases/latest) 下载 `VoiceFlow-win-x64.zip`，解压后双击 `install.bat`。无需安装 Git 或 Python。程序安装到 `%LOCALAPPDATA%\Programs\VoiceFlow\`，桌面和开始菜单快捷方式通过 Python 软件基金会官方签名的 `pythonw.exe -m voiceflow` 启动。再次双击可打开设置。

安装时按本机硬件下载推荐模型和运行时；网络异常不影响安装，可在设置页继续下载。升级时解压新版并再次运行 `install.bat`，安装完成后可删除解压目录。

```powershell
.\install.bat -Autostart           # 登录 Windows 时自动启动
.\install.bat -SkipModels -NoLaunch # 跳过下载，安装后暂不启动
.\install.bat -Model sensevoice    # 指定预下载模型：fun_asr_nano / qwen3_asr / sensevoice
.\uninstall.bat                    # 在解压目录或安装目录运行，默认保留用户数据
.\uninstall.bat -RemoveData        # 同时删除默认数据目录（也可用 -All）
```

配置、词库、历史、日志及录音默认保存在 `%LOCALAPPDATA%\VoiceFlow\`（`VOICEFLOW_DATA_DIR`）。模型和运行时默认在其中的 `models\` 和 `runtime\`，可分别用 `VOICEFLOW_MODELS_DIR`、`VOICEFLOW_RUNTIME_DIR` 指定其他位置。旧仓库中的文件不会自动迁移；卸载时不会清理外部自定义目录。

## 开发者从源码运行

```powershell
git clone https://github.com/wuw92/VoiceFlow.git
cd VoiceFlow
.\setup.bat
```

`setup.bat` 优先用 `uv` 和 `uv.lock` 创建 `.venv`，无 `uv` 时使用 Python 3.11+ 和 `pip`。支持上述安装参数。源码版和发布版默认共享本机数据及快捷方式。可用 `VOICEFLOW_GITHUB_MIRROR` 自定义 GitHub Release 下载镜像。

```powershell
uv run python scripts\build_portable.py  # 在 dist\ 生成发布包与 SHA-256 校验文件
.\uninstall.bat                         # 移除源码版快捷方式、自启项和 .venv
```

## 离线评测回放

默认在 `%LOCALAPPDATA%\VoiceFlow\eval_ring\` 后台异步保留最近 50 条 16kHz `.wav` 录音与元数据（纯本地不上传，超限自动覆盖，可在设置页随时关闭或清空）。运行回放脚本即可基于真实语音横向对比模型：

```powershell
.\.venv\Scripts\python.exe scripts\eval_replay.py --engine fun_asr_nano
.\.venv\Scripts\python.exe scripts\eval_replay.py --engine qwen3_asr --gpu
```

## 开源协议与致谢

本项目基于 [MIT License](LICENSE) 开源；底层复用或适配的上游引擎与模型版权说明详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

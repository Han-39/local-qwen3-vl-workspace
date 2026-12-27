# 千问 0.5B 本地聊天窗口

在自己的 Windows 电脑上完全本地运行 **Qwen2.5-0.5B-Instruct**，通过浏览器里的中文聊天界面进行多轮对话。模型加载、推理和界面都由本机完成，不需要登录、API Key 或联网；网页服务只监听 `127.0.0.1`，不会开放到局域网或公网。

## 快速开始

首次在新位置部署时，先双击 [`setup.bat`](setup.bat) 安装环境与模型；完成安装后，日常只需要：

1. 双击 [`start.bat`](start.bat)。
2. 等待终端出现“正在从本地加载模型…”并自动打开浏览器；也可以手动访问终端打印的地址（默认 <http://127.0.0.1:7860>）。
3. 在输入框输入消息，按 **Enter** 发送，**Shift + Enter** 换行。
4. 停止服务：在启动窗口按 **Ctrl + C**，或直接关闭那个终端窗口。

如果在新位置重新部署或环境被删掉，双击 [`setup.bat`](setup.bat) 完成一次安装；脚本可以重复运行。

## 界面与功能

- 中文浅色单页聊天窗口，使用本机系统字体和内嵌样式，不加载外部图片、字体或 CDN。
- 助手回复流式显示，支持复制；回答过程中可点击“停止”。
- 支持多轮上下文；点击清空会结束正在进行的生成并开始新对话。
- “生成设置”折叠区可调：
  - **温度**：默认 `0.7`，范围 `0–1.5`；`0` 会关闭随机采样，使用贪心解码。
  - **Top-p**：默认 `0.9`，范围 `0.1–1.0`。
  - **最大回复长度**：默认 `512` tokens，范围 `32–2048`。
- 对话历史只存在浏览器会话和当前服务进程的内存中，清空或退出即消失，不写入磁盘。
- 页面显示当前运行设备（CUDA 型号或 CPU 回退）。

## 文件说明

| 路径 | 用途 |
| --- | --- |
| [`start.bat`](start.bat) | 日常启动入口；检查环境与模型后启动聊天窗口 |
| [`setup.bat`](setup.bat) | 一次性（可重复）安装：创建 `.venv`、安装 CUDA 版 PyTorch 与锁定依赖、下载模型 |
| [`app.py`](app.py) | 模型加载、对话推理、流式输出和 Gradio 界面 |
| [`chat_logic.py`](chat_logic.py) | 不依赖模型的纯逻辑：消息整理、上下文裁剪、生成参数校验、端口选择 |
| [`download_model.py`](download_model.py) | 下载并校验模型；优先 ModelScope，失败时回退到 Hugging Face 镜像，支持断点续传 |
| [`tests/test_core.py`](tests/test_core.py) | 不加载模型的快速单元测试 |
| [`tests/smoke_test.py`](tests/smoke_test.py) | 离线加载本地模型并生成一条中文回复的冒烟测试 |
| [`requirements.txt`](requirements.txt) | 实测通过的依赖版本锁定 |
| `.venv/` | 独立 Python 虚拟环境，不修改全局 Python |
| `models/Qwen2.5-0.5B-Instruct/` | 本地模型文件（约 1 GB） |
| `.cache/` | 可丢弃的缓存：pip、ModelScope/Hugging Face、Gradio 临时文件、测试临时目录 |

## 本地数据与离线说明

- PyTorch、Transformers、Gradio 等的安装包、模型权重和所有缓存都放在本目录内（`.venv`、`models`、`.cache`）。
- [`start.bat`](start.bat) 和 [`app.py`](app.py) 设置了 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`，加载时使用 `local_files_only=True`；启动与聊天不需要网络。
- Gradio 统计上报已关闭；界面不引用外部资源；服务绑定 `127.0.0.1` 且 `share=False`。只有本机浏览器可以访问该端口。
- 本程序不提供对外 HTTP API、多用户登录或局域网共享；请勿将端口转发到公网。
- 初次运行 `setup.bat` 需要联网下载依赖和模型，之后可完全离线使用。

## 本次验证环境

- Windows，Python `3.13.2`（仅用于创建独立 `.venv`；准备好系统中的 Python 3.13，或在 `QWEN_SETUP_PYTHON` 中指定解释器路径）
- NVIDIA GeForce RTX 4060 Laptop GPU（8 GB 显存）
- PyTorch `2.9.1+cu128`、Transformers `5.27.1`、Accelerate `1.16.0`、Gradio `6.34.0`
- 模型：`Qwen/Qwen2.5-0.5B-Instruct`，本地目录 `models/Qwen2.5-0.5B-Instruct`，`model.safetensors` 为 `988,097,824` 字节

具体验证结果见文末“测试与验收”。

## 模型加载与生成行为

- CUDA 可用时使用 `bfloat16` 加载到 GPU；CUDA 不可用或 `QWEN_CHAT_DEVICE=cpu` 时自动回退到 CPU 的 `float32`，并在页面状态中显示 CPU 提示。
- 模型在启动时加载一次，所有对话复用；并发上限为 1，避免多个生成同时占用显存。
- 上下文总预算为 `8192` tokens（模型原生上限 32768；主动收紧以保证 0.5B 的速度和稳定性）。输入预算 = `8192 − 最大回复长度`。
- 超过预算时，从最旧的完整问答轮次开始丢弃，始终保留系统提示与最新问题。若最新问题单独就超出输入预算，会在聊天区提示缩短问题，不进行截断或生成。
- 系统提示词在 [`chat_logic.py`](chat_logic.py) 的 `DEFAULT_SYSTEM_PROMPT` 中，可按需修改。
- 生成过程中关闭页面、点击“停止”或清空对话，会让停止事件生效并结束后台生成线程；生成异常（如显存不足）只会在聊天区显示可读提示，服务不会退出，详细堆栈保留在终端。

## 环境变量（可选）

在 `cmd` 中先 `set`，或直接在 PowerShell 中设置后运行 `start.bat`：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `QWEN_CHAT_PORT` | `7860` | 首选端口；被占用时自动尝试后续端口。示例：`set QWEN_CHAT_PORT=7861` |
| `QWEN_CHAT_DEVICE` | `auto` | `auto`、`cpu`、`cuda:0`；`auto` 优先 CUDA，不可用则 CPU |
| `QWEN_CHAT_MODEL_DIR` | `models\Qwen2.5-0.5B-Instruct` | 自定义本地模型目录 |
| `QWEN_CHAT_INBROWSER` | `1` | 设为 `0` 时启动后不自动打开浏览器，只打印地址 |
| `QWEN_NO_PAUSE` | 未设置 | 设为 `1` 时脚本结束或出错后不等待按键（供自动化调用时跳过 `pause`） |
| `QWEN_SETUP_PYTHON` | `python` | 创建虚拟环境所用的基础 Python；如果 `python` 不在 PATH 中，可设为 Python 3.13 解释器的完整路径 |

PowerShell 示例：

```powershell
$env:QWEN_CHAT_PORT = "7861"
.\start.bat
```

## 测试与验收

在项目根目录的终端中运行：

```bat
.venv\Scripts\python.exe tests\test_core.py
.venv\Scripts\python.exe tests\smoke_test.py
```

在 GPU 环境强制确认 CUDA：`.venv\Scripts\python.exe tests\smoke_test.py --require-cuda`。

本次在仓库子目录中重新验证的结果（2026-12-28）：

- 单元测试：`17` 项全部通过（上下文裁剪、贪心参数、端口回退、模型完整性、错误提示）。
- CUDA 环境与离线冒烟：通过 `--require-cuda` 检查；在 NVIDIA GeForce RTX 4060 Laptop GPU 上以 CUDA `bfloat16` 离线加载模型，贪心解码返回 16 个流式片段，中文回复为“我叫通义千问，是由阿里云开发的一款预训练语言模型。”
- 启动与回复：通过本目录的 `start.bat` 成功启动并只监听 `127.0.0.1`；向运行中的聊天服务发送中文问题，实际返回了中文回复。

## 常见问题与故障处理

### 1. 模型下载中断 / 提示模型不完整

重新双击 [`setup.bat`](setup.bat) 或运行 `.venv\Scripts\python.exe download_model.py`。脚本会先校验已有文件，再尝试 ModelScope；若失败自动改用 Hugging Face 镜像，已下载分片会尽量复用。模型约 988 MB，校验通过前不会把不完整文件当成可用模型。

### 2. 页面显示 CPU，回复很慢

先运行：

```bat
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
```

若 `torch.cuda.is_available()` 为 `False`：

- 确认 NVIDIA 显卡驱动正常（在终端运行 `nvidia-smi`）。
- 确认 `.venv` 里安装的是 CUDA 版 PyTorch；如装成了 CPU 版，重新运行 `setup.bat` 会尝试切换回 CUDA 版。
- 安装脚本在 CUDA 版 PyTorch 下载失败时会自动安装 CPU 版以保证聊天仍可用，但速度明显更慢；网络恢复后重跑 `setup.bat` 即可切换回 GPU。
- 临时强制 CPU 排查：`set QWEN_CHAT_DEVICE=cpu` 后再运行 `start.bat`。

### 3. 端口被占用

程序默认从 `7860` 开始自动选择下一个空闲端口，并在终端打印实际地址。也可以设置 `QWEN_CHAT_PORT` 指定其他端口（例如 7861）。

### 4. 启动时提示没有完整模型或缺少依赖

运行 `setup.bat`。若只缺模型，可单独运行 `download_model.py` 后重启 `start.bat`。

### 5. 显存不足或生成报错

关闭其他占用显存的程序，调小“最大回复长度”，或重启服务释放缓存。错误会显示在聊天区，终端保留具体堆栈。若反复出现，可将 `QWEN_CHAT_DEVICE` 设为 `cpu` 验证是否为 GPU 环境问题。

### 6. 回复不准确 / 编造内容 / 不记得很久以前的话

0.5B 是一个很小的模型，适合基础问答、改写、简单文本生成和体验本地部署；可能答错或编造，不能当作可靠的事实数据库。它不联网、不调用工具、没有长期记忆；上下文仅限当前对话中最近的轮次（受 8192 tokens 预算限制）。需要更强能力请换用更大的本地模型，但会要求更多显存或内存。

## 停止与卸载

- 停止：在启动终端按 `Ctrl + C`，或关闭该终端窗口。
- 卸载：停止服务后，删除整个项目目录（包含 `.venv`、`models`、`.cache` 与源码）即可。安装过程没有写入全局 Python 环境或注册系统服务；浏览器若留下本地页面记录可按需清理浏览器历史。
- 只清理生成缓存可删除 `.cache/gradio`；不要删除 `.venv` 或 `models`，除非准备重新运行 `setup.bat`。

# 千问 3-VL 2B 本地多模态对话

在自己的 Windows 电脑上完全本地运行 **Qwen3-VL-2B-Instruct**，在浏览器里上传图片并用中文进行多轮对话。模型加载、图片理解、文本生成和聊天界面都由本机完成，不需要登录、API Key 或联网；网页服务只监听 `127.0.0.1`，不会开放到局域网或公网。

## 快速开始

环境和模型已经安装在本目录，日常只需要：

1. 双击 [`start.bat`](start.bat)。
2. 等待终端显示“运行设备：NVIDIA GeForce RTX 4060 Laptop GPU · CUDA · bfloat16”等设备信息并自动打开浏览器。也可以手动访问终端打印的地址（默认从 <http://127.0.0.1:7860> 开始，端口被占用时会自动顺延）。
3. 在输入框输入问题，或点击上传按钮加入图片，按 **Enter** 发送，**Shift + Enter** 换行。
4. 停止服务：在启动窗口按 **Ctrl + C**，或直接关闭那个终端窗口。

如果在新位置重新部署或环境被删掉，双击 [`setup.bat`](setup.bat) 完成一次安装；脚本可以重复运行，已安装的部分会跳过。

## 界面与功能

- 中文浅色聊天界面，标题为“千问 3-VL 2B · 本地多模态对话”；页面样式由本机提供，不加载外部图片、字体或 CDN。
- 支持 **图片 + 文字** 联合提问，也支持纯文字提问；可以连续追问同一张图片中的细节，历史图片会随上下文保留。
- 助手回复流式显示，可复制；回答过程中可点击“停止”。
- 支持多轮上下文；点击“清空对话”会先结束正在进行的生成并开始新对话。
- “生成设置”折叠区可调：
  - **温度**：默认 `0.7`，范围 `0–1.5`；接近或等于 `0` 时使用贪心解码，回答更稳定。
  - **Top-p**：默认 `0.9`，范围 `0.1–1.0`。
  - **最大回复长度**：默认 `512` tokens，范围 `32–2048`。
- 图片消息最多附带 **3 张图片**，每条文字上限 `10000` 字符。
- 对话历史只存在浏览器会话和当前服务进程的内存中，清空或退出即消失，不写入磁盘。
- 页面显示当前运行设备（CUDA 型号或 CPU 回退提示）。

## 图片输入规则

相关逻辑集中在 [`vl_logic.py`](vl_logic.py)：

- 支持 JPEG、PNG、WEBP、BMP、GIF，动图按静态首帧处理。
- 每张图片最大 `20 MB`，每条消息最多 `3` 张。
- 大图会自动缩小到视觉编码器合适的尺寸：长边不超过 `2048`，视觉像素预算约 `768 × 768`（`786432` 像素，尺寸按 32 对齐），以减少显存占用并保留整体构图。模型看到的不是原图全部像素，极小文字、细密图表等可能因此变模糊；需要 OCR 时可先手工裁剪关键区域再上传。
- 为防止解压炸弹和异常图片，源像素超过 `80,000,000` 或无法安全解码的文件会被拒绝并显示原因。
- 当前只处理图片和文字，不支持音频、视频输入；`video_preprocessor_config.json` 只是模型加载所需文件。

## 文件说明

| 路径 | 用途 |
| --- | --- |
| [`start.bat`](start.bat) | 日常启动入口；检查环境与模型后启动聊天窗口 |
| [`setup.bat`](setup.bat) | 一次性（可重复）安装：创建 `.venv`、安装 CUDA 版 PyTorch/TorchVision 与锁定依赖、下载模型 |
| [`app.py`](app.py) | 模型加载、视觉编码优化、流式推理、停止/清空和 Gradio 界面 |
| [`chat_logic.py`](chat_logic.py) | 不依赖模型的纯逻辑：模型常量、消息整理、上下文裁剪、生成参数校验、端口选择 |
| [`vl_logic.py`](vl_logic.py) | 不依赖大模型的图片逻辑：格式校验、解压炸弹防护、自动缩放、图片大小预算 |
| [`download_model.py`](download_model.py) | 下载并校验模型；优先 ModelScope，失败时回退到 Hugging Face 镜像，支持断点续传 |
| [`tests/test_core.py`](tests/test_core.py) | 不加载模型的快速单元测试 |
| [`tests/test_multimodal.py`](tests/test_multimodal.py) | 多模态纯逻辑单元测试：图片处理、对话历史、视觉补丁投影等价性等 |
| [`tests/smoke_test.py`](tests/smoke_test.py) | 离线加载本地模型，验证纯文本、图片和图片追问的冒烟测试 |
| [`requirements.txt`](requirements.txt) | 实测通过的依赖版本锁定 |
| `.venv/` | 独立 Python 虚拟环境，不修改全局 Python |
| `models/Qwen3-VL-2B-Instruct/` | 本地模型文件（约 4.3 GB，`model.safetensors` 为 4,255,140,312 字节，约 4.0 GiB） |
| `.cache/` | 可丢弃的缓存：pip、ModelScope/Hugging Face、Gradio 临时文件、测试临时目录、示例图片、本地安装 wheel 等 |
| `.shim/` | 可选的环境兼容辅助；[`start.bat`](start.bat) 仅在检测到它时用来放宽受限环境下的临时目录权限，普通 Windows 环境可不需要 |

示例图片位于 `.cache/demo-images/left-red-right-blue.png`，左半边红色、右半边蓝色，可直接上传测试图片理解。

## 本地数据与离线说明

- PyTorch、Transformers、Gradio 等的安装包、模型权重和所有缓存都放在本目录内（`.venv`、`models`、`.cache`）。
- [`start.bat`](start.bat) 和 [`app.py`](app.py) 设置了 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`，加载时使用 `local_files_only=True`；启动与聊天不需要网络，也不会上传图片或对话。
- Gradio 统计上报已关闭；服务绑定 `127.0.0.1` 且 `share=False`。只有本机浏览器可以访问该端口。
- 聊天网页内部通过 Gradio 本地队列与推理进程通信；本程序不提供面向公网或局域网的多用户 API、多用户登录或共享服务。请勿将端口转发到公网。
- 初次运行 `setup.bat` 需要联网下载依赖和模型，之后可完全离线使用。

## 本次验证环境

- Windows，Python `3.13.2`（仅用于创建独立 `.venv`）
- NVIDIA GeForce RTX 4060 Laptop GPU（8 GB 显存）
- PyTorch `2.9.1+cu128`、TorchVision `0.24.1+cu128`、Transformers `5.27.1`、Accelerate `1.16.0`、Gradio `6.34.0`
- 模型：`Qwen/Qwen3-VL-2B-Instruct`，本地目录 `models/Qwen3-VL-2B-Instruct`，`model.safetensors` 为 `4,255,140,312` 字节

具体验证结果见文末“测试与验收”。

## 模型加载、性能与生成行为

- CUDA 可用时使用 `bfloat16` 加载到 GPU；CUDA 不可用或 `QWEN_CHAT_DEVICE=cpu` 时自动回退到 CPU 的 `float32`，并在页面状态中显示 CPU 提示。CPU 下 2B 多模态模型会明显更慢、更占内存。
- 模型在启动时加载一次，所有对话复用；并发上限为 1，避免多个生成同时占用显存。生成过程中切换图片或继续提交会按界面并发设置排队。
- **视觉编码优化**：[`LocalQwenChat._optimize_vision_patch_embed`](app.py) 在启动时把 Qwen3-VL 视觉塔中 `patch_embed.proj` 的 `Conv3d` 替换为数学上等价的 `F.linear` 投影（保留原 `proj` 模块、权重和偏置；遇到非预期输入形状时自动回退原卷积）。原实现在本机 Windows + cuDNN 环境下，视觉图块卷积异常缓慢；优化后同一张图片的视觉编码由约 `16.4 s` 降到首次约 `0.77 s`、再次约 `0.12 s`，单次图片生成探针由约 `17.23 s` 降到约 `0.67 s`。
- 上下文总预算为 `6144` tokens（模型原生上限更高，主动收紧以控制 2B 模型的速度和稳定性）。输入预算 = `6144 − 最大回复长度`。
- 超过预算时，从最旧的完整问答轮次开始丢弃，始终保留系统提示与最新问题。若最新问题单独就超出输入预算，会在聊天区提示缩短问题，不进行截断或生成。
- 系统提示词在 [`chat_logic.py`](chat_logic.py) 的 `DEFAULT_SYSTEM_PROMPT` 中，可按需修改。
- 生成过程中关闭页面、点击“停止”或清空对话，会结束当前后台生成并停止流式更新；生成异常（如显存不足）只会在聊天区显示可读提示，服务不会退出，详细堆栈保留在终端。

## 环境变量（可选）

在 `cmd` 中先 `set`，或直接在 PowerShell 中设置后运行 `start.bat`：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `QWEN_CHAT_PORT` | `7860` | 首选端口；被占用时自动尝试后续端口。示例：`set QWEN_CHAT_PORT=7861` |
| `QWEN_CHAT_DEVICE` | `auto` | `auto`、`cpu`、`cuda:0`；`auto` 优先 CUDA，不可用则 CPU |
| `QWEN_CHAT_MODEL_DIR` | `models\\Qwen3-VL-2B-Instruct` | 自定义本地模型目录 |
| `QWEN_CHAT_INBROWSER` | `1` | 设为 `0` 时启动后不自动打开浏览器，只打印地址 |
| `QWEN_NO_PAUSE` | 未设置 | 设为 `1` 时脚本结束或出错后不等待按键（供自动化调用时跳过 `pause`） |
| `QWEN_SETUP_PYTHON` | 自动探测 | `setup.bat` 创建虚拟环境所用的基础 Python 路径；可设为 `python`、`py` 或你的 Python 可执行文件完整路径 |
| `HF_ENDPOINT` | `https://hf-mirror.com` | 仅 `download_model.py` 的 Hugging Face 回退下载源，可换成其他可达镜像 |

PowerShell 示例：

```powershell
$env:QWEN_CHAT_PORT = "7861"
.\\start.bat
```

## 测试与验收

在项目根目录的终端中运行：

```bat
.venv\\Scripts\\python.exe tests\\test_core.py
.venv\\Scripts\\python.exe tests\\test_multimodal.py
.venv\\Scripts\\python.exe tests\\smoke_test.py
```

在 GPU 环境强制确认 CUDA：`.venv\\Scripts\\python.exe tests\\smoke_test.py --require-cuda`。

本次在修复文字模板 token 和视觉编码后重新验证的结果：

- 单元测试：[`tests/test_core.py`](tests/test_core.py) `18` 项全部通过（文本模板、上下文裁剪、生成参数、端口回退、模型完整性、错误提示、“流式生成中清空对话”等）；[`tests/test_multimodal.py`](tests/test_multimodal.py) `18` 项全部通过（图片校验/缩放、对话消息结构、历史图片保留、视觉投影等价性回归等）。
- CUDA 环境与离线冒烟：`torch.cuda.is_available()` 为 `True`，实际使用 RTX 4060 Laptop GPU，CUDA 峰值显存占用约 `4.15 GiB`（PyTorch 统计，不含显示/系统占用）；`tests/smoke_test.py --require-cuda` 在离线模式下通过，`pip check` 无依赖冲突。
  - 纯文本回复：“我是一个多模态AI助手，能理解图片和文字，帮助你解答问题、提供信息和进行创作。”，首 token 约 `1.06 s`，总耗时约 `5.03 s`。
  - 图片（左红右蓝）回复：“左半边是红色，右半边是蓝色。”，首 token 约 `0.52 s`，总耗时约 `2.43 s`（优化前总耗时约 `17.76 s`）。
  - 随后不带图片追问“右半边是什么颜色”：回答“蓝色”，首 token 约 `0.34 s`，总耗时约 `0.48 s`，说明历史图片和上下文生效。
- 本地网页服务实测：成功加载页面，并通过其本地推理接口完成与网页相同的“文字 → 图片 → 图片追问”流程：纯文本回答“你好”（约 `1.23 s`）；图片回答“红色和蓝色”（约 `2.50 s`）；追问回答“蓝色”（约 `1.13 s`）。回答均在前台界面所用流式回调中返回；由于本机桌面自动化授权未通过，未额外录制浏览器截图或做鼠标点击演示，交互控件与纯逻辑由单元测试覆盖。
- Python 依赖安装：`pip check` 无冲突；`requirements.txt` 固定了本次实测版本。

## 常见问题与故障处理

### 1. 模型下载中断 / 提示模型不完整

重新双击 [`setup.bat`](setup.bat) 或运行 `.venv\\Scripts\\python.exe download_model.py`。脚本会先校验已有文件，再尝试 ModelScope；若失败自动改用 Hugging Face 镜像，已下载分片会尽量复用。模型约 `4.3 GB`（`model.safetensors` 约 `4.0 GiB`），校验通过前不会把不完整文件当成可用模型。

### 2. 页面显示 CPU，回复很慢

先运行：

```bat
.venv\\Scripts\\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
```

若 `torch.cuda.is_available()` 为 `False`：

- 确认 NVIDIA 显卡驱动正常（在终端运行 `nvidia-smi`）。
- 确认 `.venv` 里安装的是 CUDA 版 PyTorch；如装成了 CPU 版，重新运行 `setup.bat` 会尝试切换回 CUDA 版。
- 安装脚本在 CUDA 版 PyTorch 下载失败时会自动安装 CPU 版以保证聊天仍可用，但速度明显更慢；网络恢复后重跑 `setup.bat` 即可切换回 GPU。
- 临时强制 CPU 排查：`set QWEN_CHAT_DEVICE=cpu` 后再运行 `start.bat`。

### 3. 端口被占用

程序默认从 `7860` 开始自动选择下一个空闲端口，并在终端打印实际地址。也可以设置 `QWEN_CHAT_PORT` 指定其他端口（例如 7861）。如果浏览器打开的是旧页面，请刷新终端最后打印的地址。

### 4. 启动时提示没有完整模型或缺少依赖

运行 `setup.bat`。若只缺模型，可单独运行 `download_model.py` 后重启 `start.bat`。

### 5. 显存不足或生成报错

关闭其他占用显存的程序，调小“最大回复长度”，或重启服务释放缓存。2B 模型在 8 GB 显存 GPU 上实测峰值约 4.15 GiB，剩余显存还要供桌面/浏览器使用；显存不足时可先试纯文字或较小图片，仍不足则使用 CPU 回退。错误会显示在聊天区，终端保留具体堆栈；若反复出现，可将 `QWEN_CHAT_DEVICE` 设为 `cpu` 验证是否为 GPU 环境问题。

### 6. 图片无法上传或被提示过大

确认格式为 JPEG/PNG/WEBP/BMP/GIF、单张不超过 `20 MB`、单条消息不超过 `3` 张；异常图片可能因无法解码或解压炸弹防护被拒绝。大图自动缩放后细字会变模糊，可先裁剪再上传。

### 7. 回复不准确 / 编造内容 / 不记得很久以前的话

2B 是一个较小的多模态模型，适合本地图片描述、简单 OCR/问答、改写和体验离线多模态；可能看错、答错或编造，不能当作可靠的事实数据库或医疗/法律/金融决策依据。它不联网、不调用工具、没有长期记忆；上下文仅限当前对话中最近的轮次（受 `6144` tokens 预算和最多保留的图片限制）。需要更强能力请换用更大的本地模型，但会要求更多显存或内存。

## 停止与卸载

- 停止：在启动终端按 `Ctrl + C`，或关闭该终端窗口。
- 卸载：停止服务后，删除整个项目目录（包含 `.venv`、`models`、`.cache` 与源码）即可。安装过程没有写入全局 Python 环境或注册系统服务；浏览器若留下本地页面记录可按需清理浏览器历史。
- 只清理生成缓存可删除 `.cache/gradio`；不要删除 `.venv` 或 `models`，除非准备重新运行 `setup.bat`。

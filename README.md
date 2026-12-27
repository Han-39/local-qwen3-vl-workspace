# 本地 AI 实践：轻量对话、多模态聊天、CSV 数据分析与 Transformer NLI

这个仓库把四个可以独立运行的 AI 项目放在一起，覆盖轻量文字对话、多模态图片对话、带工具的数据分析，以及用纯 PyTorch 手写 Transformer 的中文自然语言推理（NLI）。所有推理都在本机完成，不需要云端 API Key。

![本地运行](https://img.shields.io/badge/运行方式-本地推理-2f6f5e) ![模型](https://img.shields.io/badge/模型-Qwen%20%2B%20Erlangshen-3b82f6) ![平台](https://img.shields.io/badge/平台-Windows%20%2B%20CUDA%20%2F%20CPU-555)

## 项目一览

| 项目 | 入口文档 | 功能 |
| --- | --- | --- |
| **Qwen2.5-0.5B 本地聊天窗口** | [详细说明](qwen2.5-0.5b-chat/README.md) | 轻量级中文多轮对话；支持流式输出、停止生成、清空对话与温度、Top-p、最大回复长度设置，基于 Gradio，只监听 `127.0.0.1`。 |
| **Qwen3-VL 本地多模态聊天窗口** | [详细说明](README.qwen-chat.md) | 上传图片并用中文进行多轮对话；支持停止生成、流式输出、清空对话与生成参数调节，基于 Gradio，只监听 `127.0.0.1`。 |
| **CSV 销售数据分析智能体** | [详细说明](csv_analyst/README.md) · [实验报告](csv_analyst/reports/report.html) | 让本地 Qwen3-VL-2B 只负责决策：每轮输出一个 JSON 动作，由 pandas 在完整 CSV 上真实计算，再把观测回填给模型，直到给出有证据的最终回答。 |
| **PyTorch 手写 Transformer 中文 NLI** | [详细说明](pytorch-transformer-nli/README.md) | 不调用 `transformers` 模型，手写 BERT Encoder、WordPiece 分词器与分类头，加载 Erlangshen-Roberta-110M-NLI 权重判断矛盾、中立或蕴含。 |

### 1. Qwen2.5-0.5B 本地聊天

- 面向轻量文本对话：本地模型为 **Qwen2.5-0.5B-Instruct**（约 1GB），在 GPU 上以 CUDA `bfloat16` 推理，也支持 CPU `float32` 回退。
- 中文浅色单页界面，支持多轮上下文、流式回复、停止生成和清空对话；可调温度、Top-p 与最大回复长度。
- 独立放在 [`qwen2.5-0.5b-chat/`](qwen2.5-0.5b-chat/) 目录，有自己的安装、启动脚本与文档；完整说明见 [Qwen2.5-0.5B 文档](qwen2.5-0.5b-chat/README.md)。

### 2. Qwen3-VL 本地多模态聊天

- 上传图片、多轮中文对话；模型在启动时加载一次，之后的交互全部在本机完成。
- 视觉编码在 Windows + cuDNN 环境下做了等价优化，并保留 CPU 回退路径。
- 内置上下文预算、超长输入提示、异常提示和停止/清空时的后台生成取消。
- 适合直接双击 [`start.bat`](start.bat) 使用，完整配置见 [聊天窗口文档](README.qwen-chat.md)。

### 3. CSV 销售数据分析智能体

- 任务：回答关于 2025 年上半年 240 笔销售订单的自然语言问题。
- 同一模型对照：无工具直答 **0/3**；接入工具调用循环后 **3/3** 全部正确（回答、证据、问答同时正确），贪心解码保证可复现。
- 提供 Gradio 交互页面、完整轨迹回放、指标图表与自包含实验报告。
- 适合先打开 [实验报告](csv_analyst/reports/report.html) 看结果，再按 [智能体文档](csv_analyst/README.md) 复现。

### 4. PyTorch 手写 Transformer 中文自然语言推理

- 从零实现 BERT Encoder、缩放点积多头注意力、LayerNorm、池化、分类头与 WordPiece 分词；模型推理只依赖 `torch` 和 Python 标准库，不调用 `nn.TransformerEncoder` 或 `transformers` 模型。
- 加载 `IDEA-CCNL/Erlangshen-Roberta-110M-NLI` 预训练权重，判断前提与假设之间是矛盾（`CONTRADICTION`）、中立（`NEUTRAL`）还是蕴含（`ENTAILMENT`）；支持单条、批量、JSON 和交互式命令行推理。
- 上游项目文档报告 OCNLI 开发集全量 10097 条的 Accuracy 为 **89.94%**、Macro-F1 为 **90.01%**；聚合结果见 [评估指标](pytorch-transformer-nli/evaluation/ocnli_metrics.json)，数据来源与复现命令见 [NLI 项目文档](pytorch-transformer-nli/README.md)。
- 独立放在 [`pytorch-transformer-nli/`](pytorch-transformer-nli/) 目录，内容同步自同一作者的 [pytorch-transformer-nli](https://github.com/Han-39/pytorch-transformer-nli) 仓库（上游快照 [`d62b2c4`](https://github.com/Han-39/pytorch-transformer-nli/commit/d62b2c4c328a2ef6dbd7890f5ad267ffac425ddf)）。

## 目录结构

```text
.
├─ qwen2.5-0.5b-chat/                     # Qwen2.5-0.5B 轻量文字聊天
│  ├─ app.py / chat_logic.py              # 流式推理与 Gradio 界面
│  ├─ download_model.py                   # 模型下载与校验
│  ├─ setup.bat / start.bat               # 独立安装与启动脚本
│  └─ tests/                              # 17 项单元测试与 CUDA 冒烟测试
├─ pytorch-transformer-nli/                # PyTorch 手写 Transformer 中文 NLI
│  ├─ transformer_from_scratch/           # 模型、WordPiece 分词器与推理流水线
│  ├─ run_nli.py / evaluate_ocnli.py      # 推理演示与 OCNLI 评估
│  ├─ evaluation/                         # OCNLI 数据来源说明与聚合指标
│  └─ tests/                              # 22 项单元测试
├─ app.py / vl_logic.py / chat_logic.py   # Qwen3-VL 多模态聊天窗口
├─ download_model.py                      # Qwen3-VL 模型下载脚本
├─ setup.bat / start.bat                  # Qwen3-VL 一键安装与启动脚本
├─ tests/                                 # Qwen3-VL 聊天窗口测试
└─ csv_analyst/                           # CSV 销售数据分析智能体
   ├─ agent/                              # 策略、工具、数据集、评测
   ├─ scripts/                            # 演示、批量评测、报告与图表
   ├─ data/sales_2025.csv                 # 240 笔示例订单
   ├─ runs/demo/                          # 真实运行结果与轨迹
   ├─ reports/                            # 图表与 HTML 报告
   └─ tests/                              # 智能体与评测测试
```

## 快速开始

### 前置条件

- Windows 10/11；建议 NVIDIA 显卡（本次验证为 RTX 4060 Laptop 8GB；CSV 智能体实测峰值显存 5.76GB）。
- 各项目可以独立安装和运行：Qwen2.5-0.5B 模型约 1GB，Qwen3-VL 模型约 4.3GB，NLI 预训练权重约 409MB；只运行某个项目时安装对应环境即可。首次安装需要联网下载依赖和模型，之后可完全离线运行。

### 方式 A：Qwen2.5-0.5B 轻量文字聊天

在 [`qwen2.5-0.5b-chat`](qwen2.5-0.5b-chat/) 目录中双击 [`setup.bat`](qwen2.5-0.5b-chat/setup.bat)（首次安装该项目的环境与约 1GB 模型），完成后再双击 [`start.bat`](qwen2.5-0.5b-chat/start.bat)。服务默认从 <http://127.0.0.1:7860> 启动，端口被占用时会自动顺延。更详细的安装、环境变量、功能与故障排查见 [Qwen2.5-0.5B 文档](qwen2.5-0.5b-chat/README.md)。

### 方式 B：Qwen3-VL 多模态聊天

在仓库根目录双击 [`setup.bat`](setup.bat)（首次安装环境与约 4.3GB 模型），完成后再双击 [`start.bat`](start.bat)。服务默认从 <http://127.0.0.1:7860> 启动，端口被占用时会自动顺延。更详细的安装、环境变量、故障排查见 [README.qwen-chat.md](README.qwen-chat.md)。

### 方式 C：CSV 数据分析智能体

智能体复用仓库根目录的 `.venv` 与 `models/Qwen3-VL-2B-Instruct`，在 `csv_analyst` 目录中执行：

```bat
cd csv_analyst
:: 复用已有真实结果，秒级重建图表和报告
..\.venv\Scripts\python.exe scripts\run_all.py --reuse
:: 打开交互式网页演示（默认 http://127.0.0.1:7861）
..\.venv\Scripts\python.exe scripts\webui.py
```

全量重跑推理、运行测试与从零安装依赖的命令见 [csv_analyst/README.md](csv_analyst/README.md)。

### 方式 D：PyTorch 手写 Transformer 中文 NLI

项目位于 [`pytorch-transformer-nli`](pytorch-transformer-nli/)，需要 Python ≥ 3.10，CPU 即可运行。在项目目录中创建独立环境并运行：

```bat
cd pytorch-transformer-nli
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe download_checkpoint.py
:: 运行 6 条演示；单条推理用 --premise 和 --hypothesis，交互模式用 --interactive
.venv\Scripts\python.exe run_nli.py
:: 运行测试
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

下载脚本会把预训练权重放到 `pytorch-transformer-nli/pretrained/`，该目录不进入版本控制。若已准备好仓库根目录的 `.venv`，也可以把上面的 `.venv\Scripts\python.exe` 换成 `..\.venv\Scripts\python.exe`；首次运行仍必须先执行 `download_checkpoint.py`。完整参数、OCNLI 评估和数值核对方式见 [NLI 项目文档](pytorch-transformer-nli/README.md)。

## 仓库不包含的内容

- 模型权重（`models/`、`pytorch-transformer-nli/pretrained/`）、原始 OCNLI 数据和逐条预测结果、虚拟环境（`.venv/`）、缓存（`.cache/`）、临时工具（`.tools/`）以及 Python 字节码不进入版本控制，需按文档在本地准备。
- 运行结果（`runs/demo/` 与 `reports/`）为示例机器上的真实测量；换机器、显卡或依赖版本后耗时和显存可能变化。

## 许可与致谢

本项目调用的 Qwen2.5、Qwen3-VL 与 Erlangshen-Roberta-110M-NLI 模型版权与许可归其原作者/发布方所有；使用或分发模型权重前请阅读模型发布页的许可条款（上游 NLI 文档注明 Erlangshen 模型卡为 Apache-2.0，OCNLI 数据来源见项目内的 `DATASET_SOURCE.md`）。仓库中的应用代码、实验报告与示例数据由各自项目产生；本仓库暂未附开源许可证，如需复用请先确认授权。

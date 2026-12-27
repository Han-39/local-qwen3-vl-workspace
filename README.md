# 本地 Qwen3-VL 实践：多模态聊天与 CSV 数据分析

这个仓库把两个可以独立运行的本地 AI 项目放在一起，均围绕 **Qwen3-VL-2B-Instruct** 在本机完成推理，不需要云端 API Key。

![本地运行](https://img.shields.io/badge/运行方式-完全本地-2f6f5e) ![模型](https://img.shields.io/badge/模型-Qwen3--VL--2B--Instruct-3b82f6) ![平台](https://img.shields.io/badge/平台-Windows%20%2B%20CUDA-555)

## 项目一览

| 项目 | 入口文档 | 功能 |
| --- | --- | --- |
| **Qwen3-VL 本地多模态聊天窗口** | [详细说明](README.qwen-chat.md) | 上传图片并用中文进行多轮对话；支持停止生成、流式输出、清空对话与生成参数调节，基于 Gradio，只监听 `127.0.0.1`。 |
| **CSV 销售数据分析智能体** | [详细说明](csv_analyst/README.md) · [实验报告](csv_analyst/reports/report.html) | 让本地 Qwen3-VL-2B 只负责决策：每轮输出一个 JSON 动作，由 pandas 在完整 CSV 上真实计算，再把观测回填给模型，直到给出有证据的最终回答。 |

### 1. Qwen3-VL 本地多模态聊天

- 上传图片、多轮中文对话；模型在启动时加载一次，之后的交互全部在本机完成。
- 视觉编码在 Windows + cuDNN 环境下做了等价优化，并保留 CPU 回退路径。
- 内置上下文预算、超长输入提示、异常提示和停止/清空时的后台生成取消。
- 适合直接双击 [`start.bat`](start.bat) 使用，完整配置见 [聊天窗口文档](README.qwen-chat.md)。

### 2. CSV 销售数据分析智能体

- 任务：回答关于 2025 年上半年 240 笔销售订单的自然语言问题。
- 同一模型对照：无工具直答 **0/3**；接入工具调用循环后 **3/3** 全部正确（回答、证据、问答同时正确），贪心解码保证可复现。
- 提供 Gradio 交互页面、完整轨迹回放、指标图表与自包含实验报告。
- 适合先打开 [实验报告](csv_analyst/reports/report.html) 看结果，再按 [智能体文档](csv_analyst/README.md) 复现。

## 目录结构

```text
.
├─ app.py / vl_logic.py / chat_logic.py   # Qwen3-VL 多模态聊天窗口
├─ download_model.py                      # 模型下载脚本
├─ setup.bat / start.bat                  # 一键安装与启动脚本
├─ tests/                                 # 聊天窗口测试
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
- 首次安装需要联网下载依赖和模型；模型权重约 4.2GB，后续可完全离线运行。

### 方式 A：聊天窗口

在仓库根目录双击 [`setup.bat`](setup.bat)（首次安装环境与模型），完成后再双击 [`start.bat`](start.bat)。服务默认从 <http://127.0.0.1:7860> 启动，端口被占用时会自动顺延。更详细的安装、环境变量、故障排查见 [README.qwen-chat.md](README.qwen-chat.md)。

### 方式 B：CSV 数据分析智能体

智能体复用仓库根目录的 `.venv` 与 `models/Qwen3-VL-2B-Instruct`，在 `csv_analyst` 目录中执行：

```bat
cd csv_analyst
:: 复用已有真实结果，秒级重建图表和报告
..\.venv\Scripts\python.exe scripts\run_all.py --reuse
:: 打开交互式网页演示（默认 http://127.0.0.1:7861）
..\.venv\Scripts\python.exe scripts\webui.py
```

全量重跑推理、运行测试与从零安装依赖的命令见 [csv_analyst/README.md](csv_analyst/README.md)。

## 仓库不包含的内容

- 模型权重（`models/`）、虚拟环境（`.venv/`）、缓存（`.cache/`）、临时工具（`.tools/`）以及 Python 字节码不进入版本控制，需按文档在本地准备。
- 运行结果（`runs/demo/` 与 `reports/`）为示例机器上的真实测量；换机器、显卡或依赖版本后耗时和显存可能变化。

## 许可与致谢

本项目调用的 Qwen 模型版权与许可归其原作者/发布方所有；使用或分发模型权重前请阅读模型发布页的许可条款。仓库中的应用代码、实验报告与示例数据由本项目产生；本仓库暂未附开源许可证，如需复用请先确认授权。

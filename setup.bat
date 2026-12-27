@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"

set "ROOT=%CD%"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "TEMP=%ROOT%\.cache\tmp"
set "TMP=%ROOT%\.cache\tmp"
set "TMPDIR=%ROOT%\.cache\tmp"
set "PIP_CACHE_DIR=%ROOT%\.cache\pip"
set "HF_HOME=%ROOT%\.cache\huggingface"
set "MODELSCOPE_CACHE=%ROOT%\.cache\modelscope"
set "GRADIO_TEMP_DIR=%ROOT%\.cache\gradio"
if exist "%ROOT%\.shim\sitecustomize.py" set "PYTHONPATH=%ROOT%\.shim"
if not exist "%TEMP%" mkdir "%TEMP%"
if not exist "%PIP_CACHE_DIR%" mkdir "%PIP_CACHE_DIR%"
if not exist "%HF_HOME%" mkdir "%HF_HOME%"
if not exist "%MODELSCOPE_CACHE%" mkdir "%MODELSCOPE_CACHE%"
if not exist "%GRADIO_TEMP_DIR%" mkdir "%GRADIO_TEMP_DIR%"

set "VENV_PY=%ROOT%\.venv\Scripts\python.exe"
if defined QWEN_SETUP_PYTHON goto :have_python
if exist "D:\phython\python.exe" (
    set "QWEN_SETUP_PYTHON=D:\phython\python.exe"
) else (
    set "QWEN_SETUP_PYTHON=python"
)
:have_python

echo ================================================================
echo   千问 3-VL 2B 本地多模态对话 - 首次安装
echo ================================================================
echo.

if exist "%VENV_PY%" goto :have_venv
echo [1/4] 创建独立虚拟环境 .venv ...
"%QWEN_SETUP_PYTHON%" -m venv "%ROOT%\.venv"
if errorlevel 1 goto :fail
:have_venv
if not exist "%VENV_PY%" goto :fail
"%VENV_PY%" -m pip --version >nul 2>nul
if errorlevel 1 goto :fail
echo [1/4] 虚拟环境已就绪。

rem Skip the download if CUDA-enabled PyTorch and TorchVision are already installed.
"%VENV_PY%" -c "import torch, torchvision; raise SystemExit(0 if torch.version.cuda and torchvision.__version__ else 1)" >nul 2>nul
if not errorlevel 1 goto :torch_done

set "CUDA_WHEEL=%ROOT%\.cache\wheels\torch-2.9.1+cu128-cp313-cp313-win_amd64.whl"
set "TV_WHEEL=%ROOT%\.cache\wheels\torchvision-0.24.1+cu128-cp313-cp313-win_amd64.whl"
if not exist "%CUDA_WHEEL%" goto :torch_online
if not exist "%TV_WHEEL%" goto :torch_online
echo [2/4] 安装本地缓存的 CUDA 版 PyTorch 与 TorchVision ...
"%VENV_PY%" -m pip install --disable-pip-version-check "%CUDA_WHEEL%" "%TV_WHEEL%"
if errorlevel 1 goto :install_cpu
goto :torch_done

:torch_online
echo [2/4] 安装 CUDA 版 PyTorch 与 TorchVision（约 2.8 GB，下载时间取决于网速）...
"%VENV_PY%" -m pip install --disable-pip-version-check "torch==2.9.1" "torchvision==0.24.1" --index-url https://download.pytorch.org/whl/cu128
if not errorlevel 1 goto :torch_done
goto :install_cpu

:install_cpu
echo.
echo [警告] CUDA 版 PyTorch/TorchVision 安装失败，尝试安装 CPU 版。
echo         下载完成后可重新运行 setup.bat，脚本会尝试切换回 CUDA 版。
"%VENV_PY%" -m pip install --disable-pip-version-check "torch==2.9.1" "torchvision==0.24.1" --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :fail
:torch_done
echo [2/4] PyTorch 与 TorchVision 已就绪。

echo [3/4] 安装/校验 Python 依赖（版本已锁定）...
"%VENV_PY%" -m pip install --disable-pip-version-check -r "%ROOT%\requirements.txt"
if errorlevel 1 goto :fail
echo [3/4] Python 依赖已就绪。

echo [4/4] 检查并下载 Qwen3-VL-2B-Instruct 模型（约 4.3 GB，支持续传）...
"%VENV_PY%" "%ROOT%\download_model.py"
if errorlevel 1 goto :fail
echo [4/4] 模型已就绪。

echo.
echo ================================================================
echo   安装完成！现在双击 start.bat 即可打开聊天窗口。
echo ================================================================
if not "%QWEN_NO_PAUSE%"=="1" pause
exit /b 0

:fail
echo.
echo [错误] 安装没有完成。请查看上方提示；网络恢复后重新运行 setup.bat 即可续传/重试。
if not "%QWEN_NO_PAUSE%"=="1" pause
exit /b 1

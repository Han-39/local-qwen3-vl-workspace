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
set "HF_HOME=%ROOT%\.cache\huggingface"
set "MODELSCOPE_CACHE=%ROOT%\.cache\modelscope"
set "GRADIO_TEMP_DIR=%ROOT%\.cache\gradio"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "GRADIO_ANALYTICS_ENABLED=False"
if exist "%ROOT%\.shim\sitecustomize.py" set "PYTHONPATH=%ROOT%\.shim"
if exist "%ROOT%\..\.shim\sitecustomize.py" set "PYTHONPATH=%ROOT%\..\.shim"
if not exist "%TEMP%" mkdir "%TEMP%"
if not exist "%GRADIO_TEMP_DIR%" mkdir "%GRADIO_TEMP_DIR%"

set "VENV_PY=%ROOT%\.venv\Scripts\python.exe"
if not exist "%VENV_PY%" goto :not_installed
if not exist "%ROOT%\models\Qwen2.5-0.5B-Instruct\model.safetensors" goto :not_installed

title 千问 0.5B 本地对话
"%VENV_PY%" "%ROOT%\app.py"
if errorlevel 1 goto :stopped
exit /b 0

:not_installed
echo [提示] 还没有安装运行环境或模型。
echo         请先双击运行 setup.bat，等它完成后再运行 start.bat。
if not "%QWEN_NO_PAUSE%"=="1" pause
exit /b 1

:stopped
echo.
echo 本地聊天服务已停止或启动失败，请查看上方提示。
if not "%QWEN_NO_PAUSE%"=="1" pause
exit /b 1

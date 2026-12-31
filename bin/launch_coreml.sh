#!/usr/bin/env bash
# whisper-input-next 服务启动器（全部在内置盘）
#
# 说明：
#   • CoreML 包装库 rpath 已内置，无需 DYLD_LIBRARY_PATH
#   • 代码 / venv / Python / 模型 都在 /Users/hughguan/Whisper-Input-Next（内置盘）
#   • 不再需要等待外置卷挂载

APP_DIR="/Users/hughguan/Whisper-Input-Next"
VENV_PY="$APP_DIR/.python/cpython-3.12.13-macos-aarch64-none/bin/python3.12"

if [ ! -x "$VENV_PY" ] || [ ! -f "$APP_DIR/main.py" ]; then
  echo "[launch] 应用目录或 venv 缺失，放弃本次启动: $VENV_PY" >&2
  exit 1
fi

export PYTHONPATH="$APP_DIR/.venv/lib/python3.12/site-packages"
# launchd 默认 PATH 不含 Homebrew；补上，让 blueutil 等工具可用
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
cd "$APP_DIR" || exit 1
exec "$VENV_PY" main.py

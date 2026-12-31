#!/usr/bin/env bash
#
# fix-bt-mic.sh — 修复蓝牙耳机麦克风不可用的问题
#
# 症状：CoreAudio 里只有输出设备（in=0），Ctrl+F 报「没有可用的音频输入设备」
# 原因：蓝牙耳机连接时默认走 A2DP（仅输出高音质），
#       麦克风需要 HFP/HSP 配置文件，macOS 有时不会自动切换
# 解决：断开→重连蓝牙设备，强制系统重新协商并激活 HFP
#
# 用法：
#   bash fix-bt-mic.sh                 # 自动找已连接的蓝牙耳机
#   bash fix-bt-mic.sh 14-06-A7-B0-11-3B   # 指定 MAC
#   bash fix-bt-mic.sh --no-restart      # 只修麦克风，不重启服务
#                                        # （供程序内部自动修复调用）
#
set -uo pipefail

# launchd 的 PATH 只有 /usr/bin:/bin:/usr/sbin:/sbin，缺 Homebrew
PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export PATH

NO_RESTART=0
MAC=""
for arg in "$@"; do
  case "$arg" in
    --no-restart) NO_RESTART=1 ;;
    --quiet)      QUIET=1 ;;
    *)            MAC="$arg" ;;
  esac
done
QUIET="${QUIET:-0}"

c()   { [ "$QUIET" = 1 ] || printf '\033[1;36m[bt-mic]\033[0m %s\n' "$*"; }
warn(){ printf '\033[1;33m[bt-mic]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[bt-mic ERROR]\033[0m %s\n' "$*" >&2; exit 1; }

command -v blueutil >/dev/null 2>&1 || die "缺少 blueutil — 运行: brew install blueutil"

# ---------- 1. 找设备 ----------
NEEDS_CONNECT=0
if [ -z "$MAC" ]; then
  # ① 先找「已连接」的蓝牙耳机
  c "搜索已连接的蓝牙音频设备 ..."
  MAC=$(blueutil --connected 2>/dev/null \
        | awk '{
            addr=""; name=""
            if (match($0, /address: [^,]+/)) { addr = substr($0, RSTART+9, RLENGTH-9) }
            if (match($0, /name: "[^"]*"/))  { name = substr($0, RSTART+7, RLENGTH-8) }
            n = tolower(name)
            if (n ~ /headset|headphone|wh-|airpods|buds|sony|bose|jbl|beats|soundcore|edifier/) {
                print addr; exit
            }
          }')
fi

if [ -z "$MAC" ]; then
  # ② 没连上 → 从「已配对」里找耳机，尝试自动连上（开机后常见）
  c "无已连接耳机，从已配对列表中查找 ..."
  MAC=$(blueutil --paired 2>/dev/null \
        | awk '{
            addr=""; name=""
            if (match($0, /address: [^,]+/)) { addr = substr($0, RSTART+9, RLENGTH-9) }
            if (match($0, /name: "[^"]*"/))  { name = substr($0, RSTART+7, RLENGTH-8) }
            n = tolower(name)
            if (n ~ /headset|headphone|wh-|airpods|buds|sony|bose|jbl|beats|soundcore|edifier/) {
                print addr; exit
            }
          }')
  [ -n "$MAC" ] && NEEDS_CONNECT=1
fi

if [ -z "$MAC" ]; then
  warn "未自动识别到蓝牙耳机。已连接的设备："
  blueutil --connected 2>/dev/null || echo "  （无）"
  die "请手动指定 MAC，例如: bash $0 14-06-A7-B0-11-3B"
fi

NAME=$(blueutil --info "$MAC" 2>/dev/null | awk -F'"' '/name:/ {print $2}')
c "目标设备: ${NAME:-未知}  ($MAC)"

# ---------- 2. 断开 → 等待 → 重连 ----------
if [ "$NEEDS_CONNECT" = 1 ]; then
  c "耳机未连接，直接尝试连接 ..."
  blueutil --connect "$MAC" >/dev/null 2>&1
  sleep 6
else
  c "断开连接 ..."
  blueutil --disconnect "$MAC" >/dev/null 2>&1
  sleep 3

  c "重新连接 ..."
  blueutil --connect "$MAC" >/dev/null 2>&1
  sleep 6
fi

# ---------- 3. 验证输入设备 ----------
c "检查音频输入设备 ..."
# 优先用项目 venv 的 python（系统 python 没装 sounddevice 会误报）
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for cand in \
    "/Users/hughguan/Whisper-Input-Next/.venv/bin/python" \
    "$HOME/Whisper-Input-Next/.venv/bin/python" \
    "python3"; do
    if [ -x "$cand" ] || command -v "$cand" >/dev/null 2>&1; then PY="$cand"; break; fi
  done
fi
RESULT=$("$PY" - << 'PY' 2>/dev/null
import sounddevice as sd
ins = [(i, d) for i, d in enumerate(sd.query_devices()) if d['max_input_channels'] > 0]
if not ins:
    print("NONE")
else:
    try:
        d = sd.query_devices(kind='input')
        print(f"{d['name']}|{int(d['default_samplerate'])}")
    except Exception:
        print(f"{ins[0][1]['name']}|{int(ins[0][1]['default_samplerate'])}")
PY
)

if [ "$RESULT" = "NONE" ] || [ -z "$RESULT" ]; then
  warn "仍未检测到输入设备。可尝试："
  echo "   1) 在 系统设置 → 声音 → 输入 中手动选中耳机"
  echo "   2) 移除设备后重新配对（蓝牙设置 → 忽略此设备 → 重新连接）"
  echo "   3) 确认耳机未与其他设备（手机）连接占用"
  exit 1
fi

NAME_IN="${RESULT%|*}"
SR="${RESULT#*|}"
c "✅ 输入设备就绪: $NAME_IN  (${SR}Hz)"

# ---------- 4. 提示重启服务 ----------
echo
if [ "$NO_RESTART" = 1 ]; then
  c "✅ 麦克风已就绪（未重启服务，由调用方处理）"
  exit 0
fi

c "重启服务以加载新设备 ..."
if launchctl print "gui/$(id -u)/com.whisper-input-next.kit" >/dev/null 2>&1; then
  launchctl kickstart -k "gui/$(id -u)/com.whisper-input-next.kit"
  sleep 10
  if ps aux | grep -q "[W]hisper-Input-Next/main.py"; then
    c "✅ 服务已重启，可以按 Ctrl+F 测试了"
  else
    warn "服务未起来，查看日志: <项目>/logs/launchd.err.log"
  fi
else
  warn "LaunchAgent 未加载，请先启动服务"
fi

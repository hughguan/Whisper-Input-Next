import io
import os
import asyncio
import sounddevice as sd
import numpy as np
import queue
import soundfile as sf
import subprocess
from ..utils.logger import logger
import time
import threading
from typing import AsyncGenerator, Optional

# 允许的设备关键字（按优先级从高到低）
# 只允许这些设备，其他设备不使用
ALLOWED_DEVICE_KEYWORDS = [
    "dji mic",                # DJI Mic 系列无线麦克风（最高优先级）
    "wireless mic",           # DJI Wireless Mic 等无线麦克风
    "external microphone",    # 外接麦克风/耳机
    "macbook pro microphone", # 内置麦克风
    "airpods",                # AirPods 蓝牙耳机
    # Fallback: match any device whose name contains these common mic indicators
    "microphone",
    "mic",
    "headset",
    "headphone",
    "audio",
    "plantronics",
    "blackwire",
    "logitech",
    "corsair",
    "razer",
    "steelseries",
    # Ultimate fallback: "input" catches most input devices not matched above
    "input",
]


class AudioRecorder:
    # 自动修复相关
    _AUTO_FIX_COOLDOWN = 30.0      # 两次自动修复最小间隔（秒）
    _AUTO_FIX_SCRIPT = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "bin", "fix-bt-mic.sh",
    )

    def __init__(self):
        self.recording = False
        self.audio_queue = queue.Queue()
        self._recorded_chunks = []
        self.sample_rate = 16000
        # self.temp_dir = tempfile.mkdtemp()
        self.current_device = None
        self.record_start_time = None
        self.min_record_duration = 1.0  # 最小录音时长（秒）
        self.max_record_duration = 600.0  # 最大录音时长（10分钟）
        self.auto_stop_timer = None  # 自动停止定时器
        self.auto_stop_callback = None  # 自动停止时的回调函数
        self.device_disconnect_callback = None  # 设备断开时的回调函数
        self.stream = None
        self._recording_lock = threading.RLock()
        self._device_error_detected = False  # 标记是否检测到设备错误
        self._last_used_device = None  # 上次录音使用的设备（用于判断是否切换）
        self._device_retry_timer = None  # 设备重试定时器
        self._last_auto_fix_ts = 0.0   # 上次自动修复时间
        self.last_input_hint = ""      # 最近一次设备错误的用户指引
        self._check_audio_devices()
        # logger.info(f"初始化完成，临时文件目录: {self.temp_dir}")
        logger.info(f"初始化完成，最大录音时长: {self.max_record_duration/60:.1f}分钟")

    def _drain_audio_queue(self):
        """清空音频队列，避免旧音频污染下一次录音。"""
        while True:
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break

    def _reset_recorded_audio(self):
        self._recorded_chunks = []

    def _capture_audio_chunk(self, indata, *, stream_to_queue: bool):
        chunk = indata.copy()
        self._recorded_chunks.append(chunk)
        # 实时音量 → 指示器（只算一个 RMS，异常一律忽略，绝不影响录音）
        level_cb = getattr(self, "level_callback", None)
        if level_cb is not None:
            try:
                x = chunk.astype(np.float32)
                if chunk.dtype.kind in 'iu':
                    x /= float(np.iinfo(chunk.dtype).max)
                level_cb(float(np.sqrt(np.mean(x * x))))
            except Exception:
                pass
        if stream_to_queue:
            self.audio_queue.put(chunk)

    def _start_capture_session(self, *, clear_queue: bool):
        with self._recording_lock:
            self.recording = True
            self.record_start_time = time.time()
            self._device_error_detected = False
            self._reset_recorded_audio()
            if clear_queue:
                self._drain_audio_queue()

    def _build_audio_buffer(self):
        if not self._recorded_chunks:
            logger.warning("没有收集到音频数据")
            return None

        audio = np.concatenate(self._recorded_chunks)
        logger.info(f"音频数据长度: {len(audio)} 采样点")

        # 返回 WAV 格式（用于存档）+ 附加原始 PCM 数据（用于转录，跳过 WAV 编解码）
        audio_buffer = io.BytesIO()
        sf.write(audio_buffer, audio, self.sample_rate, format='WAV')
        audio_buffer.seek(0)
        audio_buffer._pcm = audio               # 原始 float32 PCM
        audio_buffer._sr  = self.sample_rate    # 原始采样率
        self._reset_recorded_audio()
        return audio_buffer

    def _cancel_auto_stop_timer(self):
        """停止自动录音定时器。"""
        if self.auto_stop_timer and self.auto_stop_timer.is_alive():
            self.auto_stop_timer.cancel()
            logger.info("✅ 已取消自动停止定时器")
        self.auto_stop_timer = None

    def _close_stream_safely(self):
        """安全关闭当前流对象。"""
        stream = self.stream
        self.stream = None

        if not stream:
            return

        try:
            stream.stop()
        except Exception as exc:
            logger.warning(f"停止音频流时出错: {exc}")

        try:
            stream.close()
        except Exception as exc:
            logger.warning(f"关闭音频流时出错: {exc}")

    def _finalize_recording(self, abort=False, *, enforce_min_duration=True, clear_queue=True):
        with self._recording_lock:
            if not self.recording and not self.stream:
                return None

            logger.info("停止录音...")
            self.recording = False
            self._cancel_auto_stop_timer()
            self._close_stream_safely()

        if abort:
            logger.warning("⚠️ 录音已被中止，音频数据已丢弃")
            self.record_start_time = None
            self._reset_recorded_audio()
            if clear_queue:
                self._drain_audio_queue()
            return None

        if enforce_min_duration and self.record_start_time:
            record_duration = time.time() - self.record_start_time
            logger.info(f"📏 录音时长: {record_duration:.1f}秒 ({record_duration/60:.1f}分钟)")
            if record_duration < self.min_record_duration:
                logger.warning(f"录音时长太短 ({record_duration:.1f}秒 < {self.min_record_duration}秒)")
                self.record_start_time = None
                self._reset_recorded_audio()
                if clear_queue:
                    self._drain_audio_queue()
                return "TOO_SHORT"

        audio_buffer = self._build_audio_buffer()
        self.record_start_time = None
        if clear_queue:
            self._drain_audio_queue()
        return audio_buffer

    def reset_streaming_state(self, reason: str = "", drain_queue: bool = True):
        """强制清理流式录音状态，用于异常恢复。"""
        if reason:
            logger.warning(f"♻️ 重置流式录音状态: {reason}")

        with self._recording_lock:
            self.recording = False
            self.record_start_time = None
            self._device_error_detected = False
            self._cancel_auto_stop_timer()
            self._close_stream_safely()

            if drain_queue:
                self._drain_audio_queue()
    
    def _list_audio_devices(self):
        """列出所有可用的音频输入设备"""
        devices = sd.query_devices()
        logger.info("\n=== 可用的音频输入设备 ===")
        for i, device in enumerate(devices):
            if device['max_input_channels'] > 0:  # 只显示输入设备
                status = "默认设备 ✓" if device['name'] == self.current_device else ""
                logger.info(f"{i}: {device['name']} "
                          f"(采样率: {int(device['default_samplerate'])}Hz, "
                          f"通道数: {device['max_input_channels']}) {status}")
        logger.info("========================\n")
    
    def _check_audio_devices(self):
        """检查音频设备状态，使用白名单选择最佳设备"""
        try:
            # 刷新设备列表
            sd._terminate()
            sd._initialize()

            # 使用白名单选择最佳设备
            device_idx, best_device = self._get_best_input_device()

            if best_device is not None:
                self.current_device = best_device['name']
                self.sample_rate = int(best_device['default_samplerate'])
                logger.info("\n=== 当前音频设备信息 ===")
                logger.info(f"选择的输入设备: {self.current_device}")
                logger.info(f"支持的采样率: {self.sample_rate}Hz")
                logger.info("========================\n")
                self._list_audio_devices()
            else:
                # 尝试使用系统默认输入设备
                try:
                    default_input = sd.query_devices(kind='input')
                    self.current_device = default_input['name']
                    self.sample_rate = int(default_input['default_samplerate'])
                    logger.info("\n=== 当前音频设备信息 ===")
                    logger.info(f"选择的输入设备: {self.current_device}")
                    logger.info(f"支持的采样率: {self.sample_rate}Hz")
                    logger.info("========================\n")
                    self._list_audio_devices()
                except Exception:
                    logger.warning("未检测到可用的音频输入设备。请连接麦克风后重试。")
                    logger.warning("服务将继续运行，每30秒重试检测设备...")
                    self.current_device = None
                    self.sample_rate = 16000
                    # 30秒后重试检测设备
                    self._schedule_device_retry()
        except Exception as e:
            logger.error(f"检查音频设备时出错: {e}")
            logger.warning("未检测到可用的音频输入设备。请连接麦克风后重试。")
            self.current_device = None
            # 30秒后重试检测设备
            self._schedule_device_retry()

    def _schedule_device_retry(self):
        """30 秒后重试检测音频设备；若仍无设备则尝试自动修复蓝牙麦克风"""
        def _retry():
            logger.info("正在重试检测音频设备...")
            self._check_audio_devices()

            # 仍无设备 → 主动尝试自动修复（断连重连蓝牙以激活 HFP 麦克风）
            if self.current_device is None:
                if self._try_auto_fix_mic("重试后仍无输入设备"):
                    # 取消 _check_audio_devices 刚排的下一次重试，立即重新检测
                    t = self._device_retry_timer
                    if t is not None:
                        try:
                            t.cancel()
                        except Exception:
                            pass
                    self._check_audio_devices()
        timer = threading.Timer(30.0, _retry)
        timer.daemon = True
        timer.start()
        self._device_retry_timer = timer
    
    def _check_device_changed(self):
        """检查默认音频设备是否发生变化"""
        try:
            default_input = sd.query_devices(kind='input')
            if default_input['name'] != self.current_device:
                logger.warning(f"\n音频设备已切换:")
                logger.warning(f"从: {self.current_device}")
                logger.warning(f"到: {default_input['name']}\n")
                self.current_device = default_input['name']
                self._check_audio_devices()
                return True
            return False
        except Exception as e:
            logger.error(f"检查设备变化时出错: {e}")
            return False

    def _get_best_input_device(self):
        """根据优先级选择最佳输入设备（只从白名单中选择）

        Returns:
            tuple: (device_index, device_info) 或 (None, None) 如果没有可用设备
        """
        try:
            devices = []
            input_devices = []

            # 蓝牙耳机断开/重连后，PortAudio 可能持有陈旧设备表。
            # 最多尝试 3 轮（每轮强制重启 PortAudio 子系），仍无输入设备才放弃。
            for attempt in range(3):
                sd._terminate()
                sd._initialize()
                devices = sd.query_devices()
                input_devices = [(i, d) for i, d in enumerate(devices) if d['max_input_channels'] > 0]
                if input_devices:
                    break
                logger.warning(f"未检测到音频输入设备（第 {attempt + 1}/3 次），0.6s 后重试 ...")
                time.sleep(0.6)

            if not input_devices:
                logger.error(
                    "仍然没有音频输入设备。若使用蓝牙耳机，请执行：\n"
                    "  bash bin/fix-bt-mic.sh\n"
                    "（蓝牙耳机默认走 A2DP 仅输出，需要重新协商 HFP 才能出麦克风）"
                )
                return None, None

            # ⓪ 若 .env 指定了 WHISPER_INPUT_DEVICE，优先锁定该设备（按名称子串匹配）
            pinned = os.getenv("WHISPER_INPUT_DEVICE", "").strip()
            if pinned:
                for idx, device in input_devices:
                    if pinned.lower() in device['name'].lower():
                        logger.info(f"使用指定输入设备 (WHISPER_INPUT_DEVICE={pinned}): {device['name']}")
                        return idx, device
                logger.warning(f"WHISPER_INPUT_DEVICE='{pinned}' 未匹配到设备，回退到系统默认")

            # ① 优先使用系统默认输入设备（用户可在系统设置里自由切换耳机）
            try:
                default_in = sd.query_devices(kind='input')
                default_name = default_in['name']
                for idx, device in input_devices:
                    if device['name'] == default_name:
                        logger.info(f"使用系统默认输入设备: {default_name}")
                        return idx, device
            except Exception as e:
                logger.debug(f"获取系统默认输入设备失败: {e}")

            # ② 按优先级从高到低匹配白名单设备
            for keyword in ALLOWED_DEVICE_KEYWORDS:
                for idx, device in input_devices:
                    if keyword.lower() in device['name'].lower():
                        logger.debug(f"找到匹配设备: {device['name']} (优先级关键字: {keyword})")
                        return idx, device

            # ③ 没有找到白名单设备 — 使用第一个可用输入设备作为降级
            if input_devices:
                idx, device = input_devices[0]
                logger.warning(f"白名单未匹配，使用第一个可用输入设备: {device['name']}")
                return idx, device

            logger.warning("没有找到任何可用的音频输入设备")
            return None, None
        except Exception as e:
            logger.error(f"选择最佳设备时出错: {e}")
            return None, None
    
    def _auto_stop_recording(self):
        """自动停止录音（达到最大时长）"""
        logger.warning(f"⏰ 录音已达到最大时长（{self.max_record_duration/60:.1f}分钟），自动中止录音")
        
        # 如果有自动停止回调，则调用它
        if self.auto_stop_callback:
            self.auto_stop_callback()
        else:
            # 否则直接中止录音（abort=True）
            self.stop_recording(abort=True)
    
    def set_auto_stop_callback(self, callback):
        """设置自动停止时的回调函数"""
        self.auto_stop_callback = callback

    def set_device_disconnect_callback(self, callback):
        """设置设备断开时的回调函数"""
        self.device_disconnect_callback = callback

    def _handle_device_disconnect(self):
        """处理录音过程中设备断开"""
        if not self.recording:
            return

        logger.warning("录音过程中检测到设备断开，保存已录内容")

        # 发送系统通知
        self._send_notification(
            title="音频设备已断开",
            message="录音已停止，正在转录已录制内容",
            subtitle="设备断开"
        )

        # 触发回调（会调用 VoiceAssistant 的停止录音方法）
        if self.device_disconnect_callback:
            # 在新线程中调用回调，避免阻塞音频回调
            threading.Thread(target=self.device_disconnect_callback, daemon=True).start()

    def _send_notification(self, title, message, subtitle=""):
        """
        发送 macOS 系统通知

        Args:
            title: 通知标题
            message: 通知内容
            subtitle: 通知副标题（可选）
        """
        try:
            # 构建 osascript 命令
            script = f'display notification "{message}" with title "{title}"'
            if subtitle:
                script = f'display notification "{message}" with title "{title}" subtitle "{subtitle}"'

            # 执行 AppleScript
            subprocess.run(
                ["osascript", "-e", script],
                check=True,
                capture_output=True,
                text=True,
                timeout=2  # 设置超时避免阻塞
            )
        except Exception as e:
            # 通知失败不影响主流程，只记录日志
            logger.debug(f"发送系统通知失败: {e}")

    # ------------------------------------------------------------------
    # 蓝牙 / 诊断辅助
    # ------------------------------------------------------------------
    _BT_KEYS = (
        "headset", "headphone", "wh-", "airpods", "buds",
        "sony", "bose", "jbl", "beats", "soundcore", "edifier",
    )

    @staticmethod
    def _blueutil_path():
        """定位 blueutil（launchd 下 PATH 只有 /usr/bin:/bin，不包含 Homebrew）"""
        import shutil
        for cand in (
            os.getenv("BLUEUTIL"),
            shutil.which("blueutil"),
            "/opt/homebrew/bin/blueutil",
            "/usr/local/bin/blueutil",
        ):
            if cand and os.path.exists(cand):
                return cand
        return None

    def is_bluetooth_input(self) -> bool:
        """当前选中的输入设备是否是蓝牙耳机（用于决定是否延迟开始提示音）。"""
        name = (self.current_device or "").lower()
        if not name:
            return False
        if "bluetooth" in name or "airpods" in name:
            return True
        return any(k in name for k in self._BT_KEYS)

    def _bt_headsets(self):
        """返回 (已连接耳机名列表, 已配对耳机名列表)"""
        blueutil = self._blueutil_path()
        if not blueutil:
            logger.debug("blueutil 未安装，跳过蓝牙耳机检测")
            return [], []

        def _query(args):
            try:
                out = subprocess.run(
                    [blueutil] + args, capture_output=True, text=True, timeout=5
                ).stdout or ""
            except Exception:
                return []
            names = []
            for line in out.splitlines():
                if 'name: "' not in line:
                    continue
                n = line.split('name: "')[1].split('"')[0]
                if any(k in n.lower() for k in self._BT_KEYS):
                    names.append(n)
            return names

        return _query(["--connected"]), _query(["--paired"])

    def _diagnose_no_input(self) -> str:
        """无输入设备时，给出「下一步该怎么做」的指引"""
        conn, paired = self._bt_headsets()
        if conn:
            return (
                f"蓝牙耳机「{conn[0]}」已连接，但麦克风未激活（HFP）。\n"
                "→ 请打开 系统设置 → 声音 → 输入，选中该耳机；\n"
                "→ 或运行 fix-bt-mic，然后重新按 Ctrl+F 重试"
            )
        if paired:
            return (
                f"蓝牙耳机「{paired[0]}」已配对但未连接。\n"
                "→ 请在菜单栏蓝牙菜单中连接它（或运行 fix-bt-mic），再按 Ctrl+F 重试"
            )
        return (
            "未检测到任何麦克风。\n"
            "→ 请接入 USB 麦克风，或在 系统设置 → 蓝牙 连接耳机；\n"
            "→ 就绪后再次按 Ctrl+F 即可重试（无需重启服务）"
        )

    def _try_auto_fix_mic(self, reason: str = "无输入设备") -> bool:
        """无可用输入设备时，自动重连蓝牙耳机以激活麦克风（HFP）。

        蓝牙耳机默认走 A2DP（仅输出），断连重连可重新协商出 HFP 麦克风。
        带冷却时间，避免反复断连；不重启服务（只修设备）。

        Returns:
            bool: 是否成功（已重新检测到输入设备）
        """
        now = time.time()
        if now - self._last_auto_fix_ts < self._AUTO_FIX_COOLDOWN:
            logger.debug(f"自动修复冷却中（{now - self._last_auto_fix_ts:.0f}s），跳过")
            return False

        # 没有蓝牙耳机 → 自动修复毫无意义，直接给指引（省掉 45s 空转）
        conn, paired = self._bt_headsets()
        if not conn and not paired:
            logger.warning("未发现任何蓝牙耳机（已连接/已配对都没有），跳过自动修复")
            return False

        script = self._AUTO_FIX_SCRIPT
        if not os.path.exists(script):
            logger.warning(f"自动修复脚本不存在: {script}")
            return False

        self._last_auto_fix_ts = now
        logger.warning(f"⚙️  {reason}，尝试自动修复蓝牙麦克风...")
        self._send_notification(
            title="正在修复麦克风",
            message="重连蓝牙耳机（约 10 秒），请稍候",
            subtitle="自动修复",
        )

        try:
            proc = subprocess.run(
                ["/bin/bash", script, "--no-restart", "--quiet"],
                capture_output=True, text=True, timeout=45,
            )
            out = (proc.stdout or "") + (proc.stderr or "")
            if out.strip():
                for line in out.strip().splitlines()[-5:]:
                    logger.info(f"[auto-fix] {line}")
            if proc.returncode != 0:
                logger.warning(f"自动修复脚本退出码 {proc.returncode}")
        except subprocess.TimeoutExpired:
            logger.warning("自动修复超时（45s）")
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"自动修复执行失败: {exc}")

        # 重新检测设备
        _, dev = self._get_best_input_device()
        if dev is not None:
            logger.info(f"✅ 自动修复成功，输入设备: {dev['name']}")
            self._send_notification(
                title="麦克风已恢复",
                message=f"设备: {dev['name']}",
                subtitle="自动修复成功",
            )
            return True

        logger.error("❌ 自动修复后仍无输入设备")
        return False

    def start_recording(self):
        """开始录音"""
        if not self.recording:
            try:
                # 选择最佳设备
                device_idx, best_device = self._get_best_input_device()

                if best_device is None:
                    # 没有可用设备 → 自动尝试修复蓝牙麦克风，然后再试一次
                    if self._try_auto_fix_mic("没有可用的音频输入设备"):
                        device_idx, best_device = self._get_best_input_device()

                if best_device is None:
                    # 仍无可用设备 → 给出具体诊断与下一步指引
                    hint = self._diagnose_no_input()
                    self.last_input_hint = hint
                    logger.error("❌ 无法开始录音。\n" + hint)
                    self._send_notification(
                        title="无可用麦克风",
                        message=hint.splitlines()[0],
                        subtitle="录音失败（按 Ctrl+F 可重试）",
                    )
                    raise RuntimeError(hint)

                # 检查设备是否切换
                new_device_name = best_device['name']
                logger.info(f"设备选择: 最佳设备={new_device_name}, 上次使用={self._last_used_device}")
                device_switched = (self._last_used_device is not None and
                                   self._last_used_device != new_device_name)
                first_recording = (self._last_used_device is None)

                # 更新当前设备和采样率
                self.current_device = new_device_name
                self.sample_rate = int(best_device['default_samplerate'])
                self._last_used_device = new_device_name

                logger.info("开始录音...")
                self._start_capture_session(clear_queue=True)

                # 不再弹出“开始录音 / 设备已切换”通知（仅保留错误/断开提醒）

                def audio_callback(indata, frames, time, status):
                    if status:
                        status_str = str(status).lower()
                        logger.warning(f"音频录制状态: {status}")
                        # 检测设备断开错误（排除普通的 overflow）
                        if ("input" in status_str or "device" in status_str) and "overflow" not in status_str:
                            if not self._device_error_detected:
                                self._device_error_detected = True
                                self._handle_device_disconnect()
                            return
                    if self.recording:
                        self._capture_audio_chunk(indata, stream_to_queue=False)

                self.stream = sd.InputStream(
                    channels=1,
                    samplerate=self.sample_rate,
                    callback=audio_callback,
                    device=device_idx,  # 使用选定的设备
                    latency='low'  # 使用低延迟模式
                )
                self.stream.start()
                logger.info(f"音频流已启动 (设备: {self.current_device})")
                
                # 设置自动停止定时器
                self.auto_stop_timer = threading.Timer(self.max_record_duration, self._auto_stop_recording)
                self.auto_stop_timer.start()
                logger.info(f"⏱️  已设置自动停止定时器: {self.max_record_duration/60:.1f}分钟后自动停止")
            except Exception as e:
                self.recording = False
                error_msg = str(e)
                logger.error(f"启动录音失败: {error_msg}")

                # 设备存在但打不开流（蓝牙丢失/HFP 掉线）→ 尝试自动修复后重试一次
                if self._try_auto_fix_mic(f"打开音频流失败: {error_msg}"):
                    try:
                        device_idx, best_device = self._get_best_input_device()
                        if best_device is not None:
                            self.current_device = best_device["name"]
                            self.sample_rate = int(best_device["default_samplerate"])
                            self._last_used_device = self.current_device
                            self._start_capture_session(clear_queue=True)

                            def _cb(indata, frames, t, status):
                                if status and self.recording:
                                    logger.warning(f"音频录制状态: {status}")
                                if self.recording:
                                    self._capture_audio_chunk(indata, stream_to_queue=False)

                            self.stream = sd.InputStream(
                                channels=1, samplerate=self.sample_rate,
                                callback=_cb, device=device_idx, latency="low",
                            )
                            self.stream.start()
                            logger.info(f"✅ 自动修复后录音已启动 (设备: {self.current_device})")

                            self.auto_stop_timer = threading.Timer(
                                self.max_record_duration, self._auto_stop_recording)
                            self.auto_stop_timer.start()
                            return   # 修复成功，本次 start_recording 结束
                    except Exception as retry_exc:  # noqa: BLE001
                        logger.error(f"自动修复后仍无法录音: {retry_exc}")

                # 通知（带诊断指引）。日志已在上面打过，这里不重复刷屏。
                hint = self._diagnose_no_input() if not self.current_device else str(error_msg)
                self.last_input_hint = hint
                self._send_notification(
                    title="⚠️ 音频设备错误",
                    message=hint.splitlines()[0],
                    subtitle="录音启动失败（按 Ctrl+F 可重试）",
                )
    
    def stop_recording(self, abort=False):
        """停止录音并返回音频数据
        
        Args:
            abort: 是否放弃录音（不返回音频数据）
        """
        return self._finalize_recording(
            abort,
            enforce_min_duration=True,
            clear_queue=True,
        )

    async def stream_audio_chunks(self, chunk_duration_ms: int = 200, target_sample_rate: int = 16000) -> AsyncGenerator[bytes, None]:
        """
        异步生成器，实时 yield 音频块（用于流式转录）

        Args:
            chunk_duration_ms: 每个音频块的时长（毫秒），默认 200ms
            target_sample_rate: 目标采样率（默认 16000Hz，豆包 API 要求）

        Yields:
            bytes: 16-bit PCM 音频数据（重采样到目标采样率）
        """
        # 计算原始采样率下每个 chunk 需要的采样点数
        samples_per_chunk_original = int(self.sample_rate * chunk_duration_ms / 1000)
        accumulated_samples = []
        chunk_count = 0

        # 计算重采样比例
        resample_ratio = target_sample_rate / self.sample_rate
        need_resample = abs(resample_ratio - 1.0) > 0.01

        logger.info(f"🎵 开始生成音频块: {self.sample_rate}Hz -> {target_sample_rate}Hz, 每块 {chunk_duration_ms}ms ({samples_per_chunk_original} samples)")

        while self.recording or not self.audio_queue.empty():
            try:
                # 非阻塞获取音频数据
                chunk = self.audio_queue.get_nowait()
                accumulated_samples.append(chunk)

                # 计算累积的采样点数
                total_samples = sum(len(c) for c in accumulated_samples)

                # 当累积够一个完整的 chunk 时，yield 出去
                if total_samples >= samples_per_chunk_original:
                    # 合并所有累积的音频
                    audio = np.concatenate(accumulated_samples)

                    # 取出完整的 chunk
                    chunk_data = audio[:samples_per_chunk_original]

                    # 保留剩余部分
                    remaining = audio[samples_per_chunk_original:]
                    accumulated_samples = [remaining] if len(remaining) > 0 else []

                    # 重采样（如果需要）
                    if need_resample:
                        # 简单的线性插值重采样
                        target_length = int(len(chunk_data) * resample_ratio)
                        indices = np.linspace(0, len(chunk_data) - 1, target_length)
                        chunk_data = np.interp(indices, np.arange(len(chunk_data)), chunk_data.flatten())

                    # 转换为 bytes (16-bit PCM)
                    # sounddevice 返回的是 float32 格式 [-1, 1]，需要缩放到 int16 范围
                    chunk_data = chunk_data.flatten()
                    # 缩放到 int16 范围 [-32768, 32767]
                    chunk_data = chunk_data * 32767
                    chunk_data = np.clip(chunk_data, -32768, 32767)
                    chunk_bytes = chunk_data.astype(np.int16).tobytes()
                    chunk_count += 1
                    logger.debug(f"🎵 yield 音频块 #{chunk_count}: {len(chunk_bytes)} bytes")
                    yield chunk_bytes

            except queue.Empty:
                # 队列为空，等待一会
                await asyncio.sleep(0.02)  # 20ms

        # 录音结束，输出剩余的音频
        logger.info(f"🎵 录音结束，已输出 {chunk_count} 个块，检查剩余音频...")
        if accumulated_samples:
            audio = np.concatenate(accumulated_samples)
            if len(audio) > 0:
                audio = audio.flatten()
                if need_resample:
                    target_length = int(len(audio) * resample_ratio)
                    indices = np.linspace(0, len(audio) - 1, target_length)
                    audio = np.interp(indices, np.arange(len(audio)), audio)
                # 缩放到 int16 范围
                audio = audio * 32767
                audio = np.clip(audio, -32768, 32767)
                chunk_bytes = audio.astype(np.int16).tobytes()
                chunk_count += 1
                logger.info(f"🎵 yield 最后音频块 #{chunk_count}: {len(chunk_bytes)} bytes")
                yield chunk_bytes
        logger.info(f"🎵 音频生成器结束，共 {chunk_count} 个块")

    def start_streaming_recording(self) -> Optional[str]:
        """
        开始流式录音（用于豆包流式转录）

        Returns:
            None: 成功
            str: 错误信息
        """
        if self.recording:
            # 检查流是否真的还活着，如果流已死则是残留状态（如扣盖恢复后）
            if self.stream:
                try:
                    if self.stream.active:
                        return "已经在录音中"
                except Exception:
                    pass
            # 残留状态，强制清理
            logger.warning("♻️ 检测到残留的录音状态（流已失效），自动清理...")
            self.reset_streaming_state(reason="流已失效，自动清理")

        try:
            # 选择最佳设备
            device_idx, best_device = self._get_best_input_device()

            if best_device is None:
                self._send_notification(
                    title="无可用音频设备",
                    message="请连接麦克风",
                    subtitle="录音失败"
                )
                return "没有可用的音频输入设备"

            # 检查设备是否切换
            new_device_name = best_device['name']
            device_switched = (self._last_used_device is not None and
                               self._last_used_device != new_device_name)
            first_recording = (self._last_used_device is None)

            # 更新当前设备和采样率
            self.current_device = new_device_name
            self.sample_rate = int(best_device['default_samplerate'])
            self._last_used_device = new_device_name

            logger.info("开始流式录音...")
            self._start_capture_session(clear_queue=True)

            # 不再弹出“开始流式录音 / 设备已切换”通知（仅保留错误/断开提醒）

            def audio_callback(indata, frames, time, status):
                if status:
                    status_str = str(status).lower()
                    logger.warning(f"音频录制状态: {status}")
                    if ("input" in status_str or "device" in status_str) and "overflow" not in status_str:
                        if not self._device_error_detected:
                            self._device_error_detected = True
                            self._handle_device_disconnect()
                        return
                if self.recording:
                    self._capture_audio_chunk(indata, stream_to_queue=True)

            self.stream = sd.InputStream(
                channels=1,
                samplerate=self.sample_rate,
                callback=audio_callback,
                device=device_idx,
                latency='low'
            )
            self.stream.start()
            logger.info(f"流式音频流已启动 (设备: {self.current_device})")

            # 设置自动停止定时器
            self.auto_stop_timer = threading.Timer(self.max_record_duration, self._auto_stop_recording)
            self.auto_stop_timer.start()

            return None  # 成功

        except Exception as e:
            self.recording = False
            error_msg = str(e)
            logger.error(f"启动流式录音失败: {error_msg}")
            self._send_notification(
                title="⚠️ 音频设备错误",
                message="麦克风可能已断开，请检查设备连接",
                subtitle="录音启动失败"
            )
            return error_msg

    def stop_streaming_recording(self, abort=False):
        """停止流式录音"""
        return self._finalize_recording(
            abort,
            enforce_min_duration=False,
            clear_queue=False,
        )

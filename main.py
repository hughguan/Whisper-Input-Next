import io
import os
import queue
import subprocess
import sys
import threading
import asyncio
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

from src.audio.recorder import AudioRecorder
from src.audio.archive import AudioArchiveManager
from src.keyboard.listener import KeyboardManager, check_accessibility_permissions
from src.keyboard.inputState import InputState
from src.transcription.whisper import WhisperProcessor
from src.utils.logger import logger
from src.transcription.senseVoiceSmall import SenseVoiceSmallProcessor
from src.transcription.local_whisper import LocalWhisperProcessor


def make_local_processor():
    """根据 LOCAL_ASR_BACKEND 创建本地 ASR 处理器

    whisper（默认）| qwen3 | hybrid
    """
    backend = (os.getenv("LOCAL_ASR_BACKEND") or "whisper").strip().lower()
    if backend in ("qwen3", "qwen", "qwen3-asr"):
        from src.transcription.local_qwen3 import LocalQwen3Processor
        logger.info("本地 ASR 后端: Qwen3-ASR")
        return LocalQwen3Processor()
    if backend in ("hybrid", "hybrid-qwen3-whisper"):
        from src.transcription.local_hybrid import LocalHybridProcessor
        logger.info("本地 ASR 后端: Hybrid (短句 Qwen3 / 长句 Whisper)")
        return LocalHybridProcessor()
    logger.info("本地 ASR 后端: Whisper (CoreML/pywhispercpp)")
    return LocalWhisperProcessor()
from src.transcription.doubao_streaming import DoubaoStreamingProcessor
from src.transcription.ollama_polish import OllamaPolisher
from src.utils.freeze_watchdog import FreezeWatchdog
from src.ui.status_bar import StatusBarController
from src.ui.floating_preview import FloatingPreviewWindow
from src.ui.listening_indicator import ListeningIndicator

# 版本信息
__version__ = "3.3.0"
__author__ = "Mor-Li"
__description__ = "Enhanced Voice Transcription Tool with OpenAI GPT-4o Transcribe"


# ── 状态提示音（macOS 系统音，afplay 异步播放，不阻塞主流程）────────────────
# 提示音可用环境变量覆盖（macOS 系统音名，见 /System/Library/Sounds）
_SOUND_START = os.getenv("SOUND_START", "Submarine")
_SOUND_STOP = os.getenv("SOUND_STOP", "Submarine")
_SOUND_DONE = os.getenv("SOUND_DONE", "Glass")
_SOUND_ERROR = os.getenv("SOUND_ERROR", "Basso")
_SOUND_WARNING = os.getenv("SOUND_WARNING", "Funk")
# 开始提示音延迟（毫秒）：仅蓝牙麦克风时等待，让 HFP 切换完成；其它麦克风不延迟
_SOUND_START_DELAY_MS = int(os.getenv("SOUND_START_DELAY_MS", "300"))
# 底部居中的听写指示器浮窗（呼吸光环/旋转弧）；SHOW_INDICATOR=false 关闭
_SHOW_INDICATOR = os.getenv("SHOW_INDICATOR", "true").lower() == "true"
# 指示器风格：ring（呼吸光环，默认）| capsule（胶囊条）
_INDICATOR_STYLE = os.getenv("INDICATOR_STYLE", "ring").lower()
# 转录后本地 LLM 精炼（Ollama）：POLISH_ENABLED=true 开启；默认关
_POLISH_ENABLED = os.getenv("POLISH_ENABLED", "false").lower() == "true"
# 卡死诊断看门狗：卡在忙碌态超阈值时 dump 全线程栈；WATCHDOG_ENABLED=false 关闭
_WATCHDOG_ENABLED = os.getenv("WATCHDOG_ENABLED", "true").lower() == "true"
_SOUND_FOR_STATE = {
    InputState.RECORDING: _SOUND_START,            # 开始录音
    InputState.RECORDING_TRANSLATE: _SOUND_START,
    InputState.RECORDING_KIMI: _SOUND_START,
    InputState.DOUBAO_STREAMING: _SOUND_START,
    InputState.PROCESSING: _SOUND_STOP,            # 停止录音、开始转录
    InputState.PROCESSING_KIMI: _SOUND_STOP,
    InputState.TRANSLATING: _SOUND_STOP,
    InputState.ERROR: _SOUND_ERROR,                # 出错
    InputState.WARNING: _SOUND_WARNING,            # 警告（如录音过短）
}


# 提示音播放：用 afplay 子进程（不受主线程 UI/Qt 卡顿影响），播放前先终止上一个
_SOUND_LOCK = threading.Lock()
_CURRENT_AFPLAY = None


def _play_sound(name: str) -> None:
    """播放 macOS 系统提示音。

    为什么用 afplay 子进程（而不是进程内 NSSound）：
      NSSound 在主 run loop 上播；而状态变化同时会在主线程上创建/切换
      指示器图层（Core Animation），两者抢主线程 → 偶发卡顿（~1/5 概率）。
      afplay 是独立进程，完全不受影响。

    为什么先终止上一个：
      停录音放 Submarine(1.5s)，转录只花 0.6s 就接 Glass → 两个声音会叠在一起。
    """
    global _CURRENT_AFPLAY
    if not name:
        return          # SOUND_xxx 置空 → 不响
    path = f"/System/Library/Sounds/{name}.aiff"
    with _SOUND_LOCK:
        if _CURRENT_AFPLAY is not None:
            try:
                _CURRENT_AFPLAY.terminate()
            except Exception:
                pass
            _CURRENT_AFPLAY = None
        try:
            _CURRENT_AFPLAY = subprocess.Popen(
                ["afplay", path],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass


def _make_indicator():
    """根据 SHOW_INDICATOR / INDICATOR_STYLE 选择听写指示器实现（ring|capsule）。"""
    if not _SHOW_INDICATOR:
        return None
    try:
        if _INDICATOR_STYLE == "wave":
            from src.ui.wave_indicator import WaveIndicator
            return WaveIndicator()
        if _INDICATOR_STYLE == "capsule":
            from src.ui.capsule_indicator import CapsuleIndicator
            return CapsuleIndicator()
        return ListeningIndicator()
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"指示器创建失败 (style={_INDICATOR_STYLE}): {exc}")
        return None


@dataclass
class TranscriptionJob:
    audio_bytes: bytes
    processor: str
    mode: str = "transcriptions"
    archive_path: Optional[str] = None
    retries_left: int = 0
    attempt: int = 1
    # 原始 PCM 数据（跳过 WAV 编解码，提速 ~0.3s）
    audio_pcm: object = None
    audio_sr: Optional[int] = None


def check_microphone_permissions():
    """检查麦克风权限并提供指导"""
    logger.warning("\n=== macOS 麦克风权限检查 ===")
    logger.warning("此应用需要麦克风权限才能进行录音。")
    logger.warning("\n请按照以下步骤授予权限：")
    logger.warning("1. 打开 系统偏好设置")
    logger.warning("2. 点击 隐私与安全性")
    logger.warning("3. 点击左侧的 麦克风")
    logger.warning("4. 点击右下角的锁图标并输入密码")
    logger.warning("5. 在右侧列表中找到 Terminal（或者您使用的终端应用）并勾选")
    logger.warning("\n授权后，请重新运行此程序。")
    logger.warning("===============================\n")

class VoiceAssistant:
    def __init__(self, openai_processor, local_processor, doubao_processor):
        self.audio_recorder = AudioRecorder()
        self.audio_archive = AudioArchiveManager()
        self.openai_processor = openai_processor  # OpenAI GPT-4o transcribe
        self.local_processor = local_processor    # 本地 whisper
        self.doubao_processor = doubao_processor  # 豆包流式 ASR
        self.job_queue: queue.Queue[TranscriptionJob] = queue.Queue()
        self._current_state = InputState.IDLE

        self.status_controller = StatusBarController()
        self.floating_preview = FloatingPreviewWindow()
        self.listening_indicator = _make_indicator()
        self.polisher = OllamaPolisher(
            os.getenv("OLLAMA_URL", "http://localhost:11434"),
            os.getenv("POLISH_MODEL", "glm-4.7-flash"),
            mode=os.getenv("POLISH_MODE", "light"),
            timeout=float(os.getenv("POLISH_TIMEOUT", "20")),
        ) if _POLISH_ENABLED else None
        self.watchdog = FreezeWatchdog(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "freeze_diagnostics.log"),
            processing_secs=float(os.getenv("WATCHDOG_PROCESSING_SECONDS", "45")),
            recording_secs=float(os.getenv("WATCHDOG_RECORDING_SECONDS", "180")),
        ) if _WATCHDOG_ENABLED else None
        if self.watchdog is not None:
            self.watchdog.start()
        # 实时音量喂给指示器（目前只有 wave 风格用到 set_level）
        if self.listening_indicator is not None and hasattr(self.listening_indicator, "set_level"):
            self.audio_recorder.level_callback = self.listening_indicator.set_level
        self.max_auto_retries = int(os.getenv("AUTO_RETRY_LIMIT", "5"))

        # 转录服务配置: "doubao" (默认，流式) 或 "openai" (批量)
        self.transcription_service = os.getenv("TRANSCRIPTION_SERVICE", "doubao")

        # 流式转录相关
        self._streaming_task: Optional[asyncio.Task] = None
        self._streaming_loop: Optional[asyncio.AbstractEventLoop] = None
        self._streaming_thread: Optional[threading.Thread] = None
        self._current_streaming_archive_path: Optional[str] = None

        # 根据配置选择 Ctrl+F 的处理方式
        if self.transcription_service == "doubao" and self.doubao_processor and self.doubao_processor.is_available():
            ctrl_f_start = self.start_doubao_streaming
            ctrl_f_stop = self.stop_doubao_streaming
            logger.info("Ctrl+F 使用豆包流式识别")
        elif self.transcription_service == "local":
            # 本地模式：**即使 local_processor 未就绪也绑定到本地**，
            # 这样 Ctrl+F 永远可以作为「重试初始化 / 重新加载模型」的入口。
            ctrl_f_start = self.start_local_recording
            ctrl_f_stop = self.stop_local_recording
            logger.info("Ctrl+F 使用本地 whisper.cpp 转录")
        else:
            ctrl_f_start = self.start_openai_recording
            ctrl_f_stop = self.stop_openai_recording
            logger.info("Ctrl+F 使用 OpenAI 批量转录")

        self.keyboard_manager = KeyboardManager(
            on_record_start=ctrl_f_start,    # Ctrl+F: 根据配置选择
            on_record_stop=ctrl_f_stop,
            on_translate_start=self.start_translation_recording,  # 保留翻译功能
            on_translate_stop=self.stop_translation_recording,
            on_kimi_start=self.start_local_recording,       # Ctrl+I: Local Whisper
            on_kimi_stop=self.stop_local_recording,
            on_reset_state=self.reset_state,
            on_state_change=self._on_state_change,
        )

        # 使用状态栏反馈状态，不再向输入框输出"0"/"1"
        self.keyboard_manager.set_state_symbol_enabled(False)

        # 设置自动停止录音的回调
        self.audio_recorder.set_auto_stop_callback(self._handle_auto_stop)

        # 设置设备断开时的回调
        self.audio_recorder.set_device_disconnect_callback(self._handle_device_disconnect)

        # 后台转录线程
        self._worker_thread = threading.Thread(
            target=self._job_worker,
            name="transcription-worker",
            daemon=True,
        )
        self._worker_thread.start()

        # 初始化状态栏显示
        self._notify_status()

    def _handle_auto_stop(self):
        """处理自动停止录音的情况"""
        logger.warning("⏰ 录音时间已达到最大限制，自动中止录音！")

        # 中止录音（不进行转录）
        if self._current_state == InputState.DOUBAO_STREAMING:
            self.audio_recorder.stop_streaming_recording(abort=True)
        else:
            self.audio_recorder.stop_recording(abort=True)

        # 重置键盘状态
        self.keyboard_manager.reset_state()

        logger.info("💡 录音已中止，状态已重置")

    def _handle_device_disconnect(self):
        """处理设备断开时的录音停止（保存并转录已录制内容）"""
        logger.warning("设备断开，触发停止录音并转录")

        # 根据当前状态调用相应的 stop 方法
        if (
            self._current_state == InputState.RECORDING
            and self.transcription_service == "doubao"
            and self.doubao_processor
            and self.doubao_processor.is_available()
        ):
            self.stop_doubao_streaming()
        elif self._current_state == InputState.RECORDING:
            self.stop_openai_recording()
        elif self._current_state == InputState.RECORDING_TRANSLATE:
            self.stop_translation_recording()
        elif self._current_state == InputState.RECORDING_KIMI:
            self.stop_local_recording()
        elif self._current_state == InputState.DOUBAO_STREAMING:
            self.stop_doubao_streaming()
        else:
            # 非录音状态，只重置
            self.keyboard_manager.reset_state()

    def _on_state_change(self, new_state: InputState):
        prev_state = self._current_state
        self._current_state = new_state
        self._notify_status()
        self._play_state_sound(prev_state, new_state)
        self._update_indicator(prev_state, new_state)
        if self.watchdog is not None:
            self.watchdog.note_state(new_state)

    def _update_indicator(self, prev_state: InputState, new_state: InputState):
        """底部听写指示器：录音→呼吸光环，转录中→旋转弧，空闲/错误→隐藏。"""
        if self.listening_indicator is None:
            return
        recording = (
            InputState.RECORDING,
            InputState.RECORDING_TRANSLATE,
            InputState.RECORDING_KIMI,
            InputState.DOUBAO_STREAMING,
        )
        processing = (
            InputState.PROCESSING,
            InputState.PROCESSING_KIMI,
            InputState.TRANSLATING,
        )
        if new_state in recording:
            self.listening_indicator.show_recording()
        elif new_state in processing:
            self.listening_indicator.show_processing()
        elif new_state == InputState.IDLE and prev_state in processing:
            # 转录成功并已粘贴：播放"完成"扩散淡出动画
            self.listening_indicator.complete()
        else:
            self.listening_indicator.hide()

    def _start_sound_delay_ms(self) -> int:
        """蓝牙麦克风延迟提示音（等 HFP 切换）；内置/外置麦克风不延迟。"""
        try:
            if self.audio_recorder.is_bluetooth_input():
                return max(0, _SOUND_START_DELAY_MS)
        except Exception:
            pass
        return 0

    def _play_state_sound(self, prev_state: InputState, new_state: InputState):
        """根据状态变化播放提示音：开始 / 处理中 / 完成 / 错误。"""
        processing = (
            InputState.PROCESSING,
            InputState.PROCESSING_KIMI,
            InputState.TRANSLATING,
        )
        # 处理中 -> 空闲：转录成功并已粘贴 → 成功音
        if new_state == InputState.IDLE and prev_state in processing:
            _play_sound(_SOUND_DONE)
            return
        sound = _SOUND_FOR_STATE.get(new_state)
        if not sound:
            return

        # 录音开始那一刻，蓝牙耳机会从 A2DP 切到 HFP（窄带）——
        # CoreAudio 路由重建期间放音会被切碎/发噪。稍等一会儿再放。
        recording = (
            InputState.RECORDING,
            InputState.RECORDING_TRANSLATE,
            InputState.RECORDING_KIMI,
            InputState.DOUBAO_STREAMING,
        )
        if new_state in recording:
            delay_ms = self._start_sound_delay_ms()
            if delay_ms > 0:
                c = threading.Timer(delay_ms / 1000.0, lambda s=sound: _play_sound(s))
                c.daemon = True
                c.start()
                return
        _play_sound(sound)

    def _notify_status(self):
        queue_length = self.job_queue.qsize()
        try:
            self.status_controller.update_state(
                self._current_state,
                queue_length=queue_length,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"更新状态栏失败: {exc}")

    def _buffer_to_bytes(self, audio_buffer: Optional[io.BytesIO]) -> Optional[bytes]:
        if audio_buffer is None:
            return None
        try:
            audio_buffer.seek(0)
            return audio_buffer.read()
        finally:
            try:
                audio_buffer.close()
            except Exception:
                pass

    def _extract_pcm(self, audio_buffer):
        """从 audio_buffer 提取原始 PCM 数据（如果有）"""
        pcm = getattr(audio_buffer, '_pcm', None)
        sr = getattr(audio_buffer, '_sr', None)
        return pcm, sr

    def _queue_job(
        self,
        audio_bytes: bytes,
        processor: str,
        *,
        mode: str = "transcriptions",
        archive_path: Optional[str] = None,
        max_retries: int = 0,
        attempt: int = 1,
        audio_pcm: object = None,
        audio_sr: Optional[int] = None,
    ) -> None:
        job = TranscriptionJob(
            audio_bytes=audio_bytes,
            processor=processor,
            mode=mode,
            archive_path=archive_path,
            retries_left=max(0, max_retries),
            attempt=attempt,
            audio_pcm=audio_pcm,
            audio_sr=audio_sr,
        )
        self.job_queue.put(job)
        retry_tag = f" [重试 第{attempt}次]" if attempt > 1 else ""
        logger.info(f"📤 已加入 {processor} 队列 (mode: {mode}){retry_tag}")
        self._notify_status()

    def _job_worker(self):
        while True:
            job = self.job_queue.get()
            try:
                self._run_job(job)
            except Exception as exc:  # noqa: BLE001
                logger.error(f"转录任务处理失败: {exc}", exc_info=True)
            finally:
                self.job_queue.task_done()
                self._notify_status()

    def _run_job(self, job: TranscriptionJob):
        logger.info(
            "🎧 开始处理音频 (processor=%s, mode=%s, 尝试 %d)",
            job.processor,
            job.mode,
            job.attempt,
        )

        buffer = io.BytesIO(job.audio_bytes)
        try:
            if job.processor == "openai":
                processor_result = self.openai_processor.process_audio(
                    buffer,
                    mode=job.mode,
                    prompt="",
                    archive_path=job.archive_path,
                )
            elif job.processor == "local":
                # 如果有原始 PCM 数据，跳过 WAV 编解码
                if job.audio_pcm is not None and job.audio_sr is not None:
                    processor_result = self.local_processor.process_audio_pcm(
                        job.audio_pcm, job.audio_sr,
                        mode=job.mode,
                    )
                else:
                    processor_result = self.local_processor.process_audio(
                        buffer,
                        mode=job.mode,
                        prompt="",
                        archive_path=job.archive_path,
                    )
            else:
                raise ValueError(f"未知的处理器: {job.processor}")
        except Exception as exc:  # noqa: BLE001
            logger.error(f"{job.processor} 转录发生异常: {exc}", exc_info=True)
            self._handle_transcription_failure(job, str(exc))
            return
        finally:
            try:
                buffer.close()
            except Exception:
                pass

        text, error = (
            processor_result
            if isinstance(processor_result, tuple)
            else (processor_result, None)
        )

        if error:
            logger.error(f"{job.processor} 转录失败: {error}")
            self._handle_transcription_failure(job, str(error))
            return

        # 转录后本地 LLM 精炼（可选；内部已兜底，失败原样返回，绝不卡听写）
        if self.polisher is not None and text:
            text = self.polisher.polish(text)

        service, model = self._get_job_cache_metadata(job)
        self._save_transcription_cache(
            job.archive_path,
            text,
            service=service,
            model=model,
            mode=job.mode,
        )
        self.keyboard_manager.type_text(text, error)
        logger.info(f"✅ 转录成功 (尝试 {job.attempt})")
        self._notify_status()

    def _handle_transcription_failure(self, job: TranscriptionJob, error_message: str):
        if job.retries_left > 0:
            logger.warning(
                "⚠️ %s 转录失败 (尝试 %d)，将在 %d 次内自动重试",
                job.processor,
                job.attempt,
                job.retries_left,
            )
            self._schedule_retry(job)
            self._notify_status()
            return

        logger.error(
            "❌ %s 转录失败 (尝试 %d)，自动重试已用尽: %s",
            job.processor,
            job.attempt,
            error_message,
        )
        self.keyboard_manager.show_error("❌ 自动转录失败")
        self._notify_status()

    def _schedule_retry(self, job: TranscriptionJob):
        next_retries = max(0, job.retries_left - 1)
        self._queue_job(
            job.audio_bytes,
            job.processor,
            mode=job.mode,
            archive_path=job.archive_path,
            max_retries=next_retries,
            attempt=job.attempt + 1,
        )

    def _archive_audio_bytes(self, audio_bytes: Optional[bytes]) -> Optional[str]:
        if not audio_bytes:
            return None
        return self.audio_archive.save_audio_bytes(audio_bytes)

    def _save_transcription_cache(
        self,
        archive_path: Optional[str],
        transcription_result: Optional[str],
        *,
        service: str,
        model: str,
        mode: str = "transcriptions",
    ) -> None:
        if not archive_path or not transcription_result:
            return
        self.audio_archive.save_transcription_result(
            archive_path,
            transcription_result,
            service=service,
            model=model,
            mode=mode,
        )

    def _get_job_cache_metadata(self, job: TranscriptionJob) -> tuple[str, str]:
        if job.processor == "openai":
            service = getattr(self.openai_processor, "service_platform", "openai")
            model = getattr(self.openai_processor, "DEFAULT_MODEL", "unknown") or "unknown"
            return service, model

        if job.processor == "local":
            model_path = getattr(self.local_processor, "model_path", "")
            model = os.path.basename(model_path) if model_path else "whisper.cpp"
            return "local", model

        return job.processor, "unknown"

    def start_openai_recording(self):
        """开始录音（OpenAI GPT-4o transcribe模式 - Ctrl+F）"""
        self.audio_recorder.start_recording()

    def stop_openai_recording(self):
        """停止录音并处理（OpenAI GPT-4o transcribe模式 - Ctrl+F）"""
        audio = self.audio_recorder.stop_recording()
        if audio == "TOO_SHORT":
            logger.warning("录音时长太短，状态将重置")
            self.keyboard_manager.reset_state()
            return

        pcm, pcm_sr = self._extract_pcm(audio)
        audio_bytes = self._buffer_to_bytes(audio)
        if not audio_bytes:
            logger.error("没有录音数据，状态将重置")
            self.keyboard_manager.reset_state()
            return

        archive_path = self._archive_audio_bytes(audio_bytes)
        self._queue_job(
            audio_bytes,
            "openai",
            archive_path=archive_path,
            max_retries=self.max_auto_retries,
            audio_pcm=pcm,
            audio_sr=pcm_sr,
        )

    def _local_model_hint(self) -> str:
        """模型未就绪时的用户指引"""
        err = getattr(self.local_processor, "_last_load_error", "") or "未知原因"
        model_path = getattr(self.local_processor, "model_path", "(未配置)")
        return (
            f"本地模型未就绪: {err}\n"
            f"→ 模型路径: {model_path}\n"
            "→ 请确认外置卷已挂载、模型文件存在；就绪后再按 Ctrl+F 重试（无需重启服务）"
        )

    def start_local_recording(self):
        """开始录音（本地 Whisper 模式 - Ctrl+I）"""
        # 模型未就绪（开机模型加载失败）→ 每次按快捷键都重试一次加载
        if self.local_processor is None:
            if not self._retry_init_local_processor():
                hint = self._local_model_hint()
                logger.error("❌ 无法录音。\n" + hint)
                self.status_controller.show_error("模型未就绪（Ctrl+F 重试）")
                return
        else:
            # 模型加载失败但对象存在 → 补加载
            ensure = getattr(self.local_processor, "ensure_model", None)
            if callable(ensure) and not ensure():
                hint = self._local_model_hint()
                logger.error("❌ 无法录音。\n" + hint)
                self.status_controller.show_error("模型未就绪（Ctrl+F 重试）")
                return

        # 录音：失败时会带着诊断指引抛出（已在 recorder 里发通知+写日志）
        try:
            self.audio_recorder.start_recording()
        except Exception as exc:  # noqa: BLE001
            hint = str(exc) or self.audio_recorder.last_input_hint
            first_line = hint.splitlines()[0] if hint else "录音启动失败"
            self.status_controller.show_error(first_line[:40] + "（Ctrl+F 重试）")
            logger.error("录音未启动，请按上方指引处理后重按 Ctrl+F")
            # 把键盘状态复位，避免停在「录音中」假状态（下一次 Ctrl+F 仍可重试）
            try:
                self.keyboard_manager.reset_state()
            except Exception:
                pass
    def _retry_init_local_processor(self) -> bool:
        """重新创建 LocalWhisperProcessor（针对开机时模型/外置卷未就绪的情况）"""
        try:
            logger.info("重试初始化本地 Whisper 处理器 ...")
            proc = make_local_processor()
            if not getattr(proc, "_model_ready", True):
                logger.warning(f"本地 Whisper 模型仍未就绪: {getattr(proc, '_last_load_error', '')}")
                return False
            self.local_processor = proc
            logger.info("✅ 本地 Whisper 处理器已就绪")
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error(f"本地 Whisper 处理器初始化失败: {exc}")
            return False


    def stop_local_recording(self):
        """停止录音并处理（本地 Whisper 模式 - Ctrl+I）"""
        if self.local_processor is None:
            return
        audio = self.audio_recorder.stop_recording()
        if audio == "TOO_SHORT":
            logger.warning("录音时长太短，状态将重置")
            self.keyboard_manager.reset_state()
            return

        pcm, pcm_sr = self._extract_pcm(audio)
        audio_bytes = self._buffer_to_bytes(audio)
        if not audio_bytes:
            logger.error("没有录音数据，状态将重置")
            self.keyboard_manager.reset_state()
            return

        archive_path = self._archive_audio_bytes(audio_bytes)
        self._queue_job(audio_bytes, "local", archive_path=archive_path,
                        audio_pcm=pcm, audio_sr=pcm_sr)

    def start_translation_recording(self):
        """开始录音（翻译模式）"""
        self.audio_recorder.start_recording()

    def stop_translation_recording(self):
        """停止录音并处理（翻译模式）"""
        audio = self.audio_recorder.stop_recording()
        if audio == "TOO_SHORT":
            logger.warning("录音时长太短，状态将重置")
            self.keyboard_manager.reset_state()
            return

        pcm, pcm_sr = self._extract_pcm(audio)
        audio_bytes = self._buffer_to_bytes(audio)
        if not audio_bytes:
            logger.error("没有录音数据，状态将重置")
            self.keyboard_manager.reset_state()
            return

        archive_path = self._archive_audio_bytes(audio_bytes)
        self._queue_job(
            audio_bytes,
            "openai",
            mode="translations",
            archive_path=archive_path,
            max_retries=self.max_auto_retries,
            audio_pcm=pcm,
            audio_sr=pcm_sr,
        )

    def start_doubao_streaming(self):
        """开始豆包流式识别"""
        if self.doubao_processor is None or not self.doubao_processor.is_available():
            logger.warning("豆包流式识别不可用，回退到 OpenAI 模式")
            self.start_openai_recording()
            return

        # 启动流式录音（recorder 内部会处理残留状态）
        error = self.audio_recorder.start_streaming_recording()
        if error:
            logger.error(f"启动流式录音失败: {error}")
            self.keyboard_manager.reset_state()
            return

        self._current_streaming_archive_path = None
        self._current_state = InputState.DOUBAO_STREAMING
        self._notify_status()

        # 在新线程中运行异步流式转录
        def run_streaming():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._streaming_loop = loop

            try:
                loop.run_until_complete(self._run_doubao_streaming())
            except Exception as e:
                logger.error(f"流式转录异常: {e}", exc_info=True)
            finally:
                loop.close()
                self._streaming_loop = None
                if self._streaming_thread is threading.current_thread():
                    self._streaming_thread = None

        self._streaming_thread = threading.Thread(
            target=run_streaming,
            name="doubao-streaming",
            daemon=True,
        )
        self._streaming_thread.start()

    async def _run_doubao_streaming(self):
        """运行豆包流式转录"""
        logger.info("🎤 开始豆包流式转录...")

        # 显示浮动预览窗口
        self.floating_preview.show()

        def on_preview_text(text: str):
            """收到文本更新，显示在浮动预览窗口（不输入到目标应用）"""
            self.floating_preview.update_text(text)

        def on_final_text(text: str):
            """流式结束，一次性输入最终文本到目标应用"""
            if text:
                logger.info(f"[最终输入] {text}")
                self._save_transcription_cache(
                    self._current_streaming_archive_path,
                    text,
                    service="doubao",
                    model="bigmodel",
                    mode="transcriptions",
                )
                self.keyboard_manager.type_text(text, None)

        def on_complete():
            """转录完成"""
            logger.info("✅ 豆包流式转录完成")
            self.floating_preview.hide()
            self.audio_recorder.stop_streaming_recording()
            self.keyboard_manager.reset_state()

        def on_error(error: str):
            """发生错误"""
            logger.error(f"❌ 豆包流式转录错误: {error}")
            self.floating_preview.hide()
            self.audio_recorder.reset_streaming_state(reason=f"豆包流式错误: {error}")
            self.keyboard_manager.reset_state()

        # 豆包 API 只支持 16000Hz，stream_audio_chunks 会自动重采样
        try:
            await self.doubao_processor.process_audio_stream(
                self.audio_recorder.stream_audio_chunks(target_sample_rate=16000),
                on_preview_text,
                on_final_text,
                on_complete,
                on_error,
                sample_rate=16000,
            )
        except Exception as exc:
            self.audio_recorder.reset_streaming_state(reason=f"豆包流式运行异常: {exc}")
            self.keyboard_manager.reset_state()
            raise

    def stop_doubao_streaming(self):
        """停止豆包流式识别"""
        logger.info("🛑 停止豆包流式转录...")
        self.floating_preview.hide()
        audio = self.audio_recorder.stop_streaming_recording()
        audio_bytes = self._buffer_to_bytes(audio)
        if audio_bytes:
            self._current_streaming_archive_path = self._archive_audio_bytes(audio_bytes)

    def reset_state(self):
        """重置状态"""
        self.keyboard_manager.reset_state()
    
    def run(self):
        """运行语音助手"""
        logger.info(f"=== 语音助手已启动 (v{__version__}) ===")
        keyboard_thread = threading.Thread(
            target=self.keyboard_manager.start_listening,
            name="keyboard-listener",
            daemon=True,
        )
        keyboard_thread.start()

        # 阻塞在状态栏事件循环，直到用户退出
        self.status_controller.start()

def main():
    # 判断是 OpenAI GPT-4o transcribe 还是 GROQ Whisper 还是 SiliconFlow 还是本地whisper.cpp
    service_platform = os.getenv("SERVICE_PLATFORM", "siliconflow")
    
    # 支持 openai&local 双平台配置（我们的默认维护配置）
    if service_platform == "openai&local" or service_platform == "openai":
        # 双处理器架构：本身就有OpenAI + 本地whisper两个处理器
        pass  # 直接使用下面的双处理器创建逻辑
    elif service_platform == "groq":
        audio_processor = WhisperProcessor()  # 使用 GROQ Whisper
    elif service_platform == "siliconflow":
        audio_processor = SenseVoiceSmallProcessor()
    elif service_platform == "local":
        audio_processor = make_local_processor()
    else:
        raise ValueError(f"无效的服务平台: {service_platform}, 支持的平台: openai&local (推荐), openai, groq, siliconflow, local")
    
    try:
        # 创建三处理器架构：OpenAI + 本地 Whisper + 豆包流式
        original_platform = os.environ.get("SERVICE_PLATFORM")

        # 创建 OpenAI 处理器
        os.environ["SERVICE_PLATFORM"] = "openai"
        openai_processor = WhisperProcessor()

        # 创建本地 ASR 处理器（可选，如果不可用则跳过）
        os.environ["SERVICE_PLATFORM"] = "local"
        try:
            local_processor = make_local_processor()
        except Exception as e:  # noqa: BLE001
            # 不再因为模型/卷未就绪而整个服务崩掉，Ctrl+F 可重试
            logger.warning(f"本地 Whisper 不可用，后续可按 Ctrl+F 重试: {e}")
            local_processor = None

        # 创建豆包流式处理器（可选，如果 API Key 未配置则跳过）
        doubao_processor = DoubaoStreamingProcessor()
        if not doubao_processor.is_available():
            logger.warning("豆包流式 ASR 不可用（未配置 API Key），将使用 OpenAI 作为默认转录服务")
            doubao_processor = None

        # 恢复原始环境变量
        if original_platform:
            os.environ["SERVICE_PLATFORM"] = original_platform
        else:
            os.environ.pop("SERVICE_PLATFORM", None)

        assistant = VoiceAssistant(openai_processor, local_processor, doubao_processor)
        assistant.run()
    except Exception as e:
        error_msg = str(e)
        if "Input event monitoring will not be possible" in error_msg:
            check_accessibility_permissions()
            sys.exit(1)
        elif "无法访问音频设备" in error_msg:
            check_microphone_permissions()
            sys.exit(1)
        else:
            logger.error(f"发生错误: {error_msg}", exc_info=True)
            sys.exit(1)

if __name__ == "__main__":
    main()

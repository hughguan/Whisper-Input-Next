import os
import re
import io
import tempfile
import threading
import time
from functools import wraps

import numpy as np
import soundfile as sf
import dotenv

from src.llm.translate import TranslateProcessor
from src.llm.kimi import KimiProcessor
from ..utils.logger import logger

# 优先使用 CoreML（v3），回退 pywhispercpp（v1）
_COREML_AVAILABLE = False
_COREML_LIB = None
try:
    import ctypes
    import numpy as np
    # CoreML 包装库候选路径（持久化目录在前，/tmp 作为旧位置兑底）
    _CANDIDATES = [
        os.getenv("WHISPER_COREML_LIB", ""),
        "/Users/hughguan/whisper-coreml/whisper.cpp/build/libcoreml_wrapper.dylib",
        "/tmp/whisper.cpp/build/libcoreml_wrapper.dylib",
    ]
    _coreml_lib_path = next((p for p in _CANDIDATES if p and os.path.exists(p)), None)
    if _coreml_lib_path:
        _lib = ctypes.CDLL(_coreml_lib_path)
        _lib.whisper_coreml_init.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
        _lib.whisper_coreml_init.restype = ctypes.c_int
        _lib.whisper_coreml_transcribe.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
        _lib.whisper_coreml_transcribe.restype = ctypes.POINTER(ctypes.c_char)
        _lib.whisper_coreml_free_text.argtypes = [ctypes.POINTER(ctypes.c_char)]
        _lib.whisper_coreml_cleanup.argtypes = []
        _COREML_AVAILABLE = True
        _COREML_LIB = _lib
        logger.info(f"CoreML ANE 后端可用: {_coreml_lib_path}")
    else:
        logger.info("未找到 CoreML 包装库，回退 pywhispercpp")
        from pywhispercpp.model import Model, ContextParams
except Exception as _e:
    logger.warning(f"CoreML 初始化失败 ({_e})，回退 pywhispercpp")
    from pywhispercpp.model import Model, ContextParams

dotenv.load_dotenv()


def timeout_decorator(seconds):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            result = [None]
            error = [None]
            completed = threading.Event()

            def target():
                try:
                    result[0] = func(*args, **kwargs)
                except Exception as e:
                    error[0] = e
                finally:
                    completed.set()

            thread = threading.Thread(target=target)
            thread.daemon = True
            thread.start()

            if completed.wait(seconds):
                if error[0] is not None:
                    raise error[0]
                return result[0]
            raise TimeoutError(f"操作超时 ({seconds}秒)")

        return wrapper
    return decorator


class LocalWhisperProcessor:
    DEFAULT_TIMEOUT = 180

    def __init__(self):
        self.model_path = os.getenv("WHISPER_MODEL_PATH", "models/ggml-large-v3.bin")
        # 注意：不在此处 raise（外置卷/模型晚到）——_load_model() 会记录错误，
        # 后续每次转录或按 Ctrl+F 时都会重试。

        self.timeout_seconds = self.DEFAULT_TIMEOUT
        self.translate_processor = TranslateProcessor()
        self.kimi_processor = KimiProcessor()
        self.enable_kimi_polish = os.getenv("ENABLE_KIMI_POLISH", "false").lower() == "true"
        self.initial_prompt = os.getenv("WHISPER_PROMPT", "以下是一段普通话，请正确断句并加上标点符号。")
        self.fullwidth_punct = os.getenv("WHISPER_FULLWIDTH_PUNCT", "true").lower() == "true"
        # v2: 可调参数（线程数、beam search），可通过 .env 覆盖
        self.n_threads = int(os.getenv("WHISPER_N_THREADS", "8"))
        self.best_of = int(os.getenv("WHISPER_BEST_OF", "5"))
        # 幻觉过滤：音频 RMS 阈值，低于此值跳过转录（防静音幻觉）
        self.rms_threshold = float(os.getenv("WHISPER_RMS_THRESHOLD", "0.001"))
        # 有声帧占比阈值：短促敲击/噪声（RMS 够但几乎无语音）→ 丢弃，防幻觉
        self.min_voiced_ratio = float(os.getenv("WHISPER_MIN_VOICED_RATIO", "0.03"))

        # 术语纠正表：格式 "错=对;错2=对2"，默认为常见听写误识别
        default_fixes = (
            "信仰评估=性能评估;"
            "创复测试=重复测试;"
            "创世测试=重复测试;"
            "创福测试=重复测试;"
            "美云转入=语音转入;"
            "评字测试=性能测试"
        )
        raw_fixes = os.getenv("WHISPER_FIXES", default_fixes)
        self.post_fixes = []
        for pair in raw_fixes.split(";"):
            if "=" in pair:
                wrong, right = pair.split("=", 1)
                wrong, right = wrong.strip(), right.strip()
                if wrong and right and wrong != right:
                    self.post_fixes.append((wrong, right))
        if self.post_fixes:
            logger.info(f"术语纠正表已加载: {len(self.post_fixes)} 条")

        # 延迟/可恢复加载：即使首次加载失败也不报错退出，
        # 后续每次转录会重试加载（让 Ctrl+F 永远可作为重试入口）
        self._model = None
        self._model_lib = None
        self._use_coreml = False
        self._model_ready = False
        self._last_load_error = None
        self._load_model()

    # ------------------------------------------------------------------
    def _load_model(self) -> bool:
        """加载模型（可重复调用）；失败不抛出，记录错误并返回 False"""
        if self._model_ready:
            return True

        if not self.model_path or not os.path.exists(self.model_path):
            self._last_load_error = f"Whisper 模型未找到: {self.model_path}"
            logger.error(self._last_load_error)
            return False

        logger.info(f"正在加载模型: {self.model_path}")
        load_start = time.time()
        try:
            if _COREML_AVAILABLE:
                # v3: CoreML ANE 后端
                rc = _COREML_LIB.whisper_coreml_init(
                    self.model_path.encode(), self.n_threads, self.best_of,
                    self.initial_prompt.encode() if self.initial_prompt else b"")
                if rc != 0:
                    raise RuntimeError(f"CoreML 模型加载失败 (rc={rc}): {self.model_path}")
                self._use_coreml = True
                self._model_lib = _COREML_LIB
                self._model_ready = True
                logger.info(f"CoreML 模型加载完成，耗时: {time.time() - load_start:.1f}秒")
            else:
                # v1: pywhispercpp (Metal GPU)
                self._model = Model(
                    self.model_path,
                    context_params=ContextParams(use_gpu=True, flash_attn=True),
                    n_threads=self.n_threads,
                    language="",
                    no_timestamps=True,
                    initial_prompt=self.initial_prompt if self.initial_prompt else None,
                    greedy={"best_of": self.best_of},
                    print_progress=False,
                    print_timestamps=False,
                )
                self._use_coreml = False
                self._model_ready = True
                logger.info(f"模型加载完成，耗时: {time.time() - load_start:.1f}秒")
            self._last_load_error = None
            return True
        except Exception as exc:  # noqa: BLE001
            self._last_load_error = str(exc)
            self._model_ready = False
            logger.error(f"模型加载失败: {exc}")
            logger.warning("可通过再次按 Ctrl+F 重试加载模型")
            return False

    def ensure_model(self) -> bool:
        """外部重试入口：模型未就绪时重新加载"""
        if self._model_ready:
            return True
        return self._load_model()


    def _load_and_resample(self, audio_buffer) -> np.ndarray:
        """读取音频缓冲区，重采样到 16000 Hz（pywhispercpp 要求）"""
        audio_buffer.seek(0)
        data, sr = sf.read(io.BytesIO(audio_buffer.read()))
        if sr == 16000:
            return data
        # 线性重采样到 16000 Hz
        target_len = int(len(data) * 16000 / sr)
        resampled = np.interp(
            np.linspace(0, len(data) - 1, target_len),
            np.arange(len(data)),
            data,
        ).astype(np.float32)
        return resampled

    @timeout_decorator(180)
    def _transcribe(self, audio_array: np.ndarray) -> str:
        """调用模型转录（自动选择 CoreML / pywhispercpp）"""
        if not self._model_ready:
            # 每次转录前尝试补加载，失败则抛出可读错误
            if not self._load_model():
                raise RuntimeError(f"模型未就绪: {self._last_load_error}")
        if self._use_coreml:
            audio_ptr = audio_array.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            text_ptr = self._model_lib.whisper_coreml_transcribe(audio_ptr, len(audio_array))
            if text_ptr:
                full_txt = ctypes.string_at(text_ptr).decode().strip()
                self._model_lib.whisper_coreml_free_text(text_ptr)
            else:
                full_txt = ""
        else:
            segments = self._model.transcribe(audio_array)
            full_txt = "".join(s.text for s in segments).strip()
        if self.fullwidth_punct:
            full_txt = self._to_fullwidth_punct(full_txt)
        full_txt = self._apply_post_fixes(full_txt)
        return full_txt

    def _apply_post_fixes(self, text: str) -> str:
        """按术语纠正表替换常见误识别（如 信仰评估→性能评估）"""
        if not text or not self.post_fixes:
            return text
        out = text
        for wrong, right in self.post_fixes:
            if wrong in out:
                out = out.replace(wrong, right)
                logger.info(f"术语纠正: {wrong} → {right}")
        return out

    @staticmethod
    def _normalize_commands(text: str) -> str:
        """将口语化命令转写为 AI Agent 命令格式。

        核心逻辑：
          "pi continue" / "pi dash c" → "pi -c"
          "slash X" → "/X"
          "X"（命中命令列表）→ "/X"
        """
        if not text:
            return text

        _COMMANDS = {
            "quit": "/quit", "exit": "/quit",
            "help": "/help", "clear": "/clear",
            "save": "/save", "load": "/load",
            "reset": "/reset", "undo": "/undo", "redo": "/redo",
            "status": "/status", "config": "/config", "model": "/model",
        }

        import re
        t = text.strip().lower().rstrip(".!?/，。、")
        # 预处理: 将单词间的标点替换为空格（如 "pie. continue" → "pie continue"）
        t = re.sub(r'(?<=[a-z])[.,!?]\s*(?=[a-z])', ' ', t)

        # 自定义模式: "pi/π/py/pie ... continue/-c" → "pi -c"
        # 两段式匹配：先匹配 pi 的各种变体，再匹配 continue 的各种变体
        m_first  = re.search(r'\b(pi|π|py|pie)\b', t)
        m_second = re.search(r'\b(continue|continues)\b|[-]c\s*$|dash\s*c', t)
        # 降级: "pi c"（两词以内）
        words = t.split()
        if not m_second and m_first and len(words) <= 2 and words[-1] == 'c':
            m_second = True
        if m_first and m_second:
            return 'pi -c'

        # 核心: "slash X" → "/X"
        m = re.search(r'\bslash\s+([a-zA-Z]+)', t)
        if m:
            cmd = m.group(1)
            if cmd in _COMMANDS:
                return _COMMANDS[cmd]
            return '/' + cmd

        # 降级: 单命令词 → "/word"
        if t in _COMMANDS:
            return _COMMANDS[t]

        # 降级: "/word." / "/word slash" → "/word"
        m = re.match(r'^/([a-zA-Z]+)[./!?]*(\s+slash)?$', t)
        if m and m.group(1) in _COMMANDS:
            return _COMMANDS[m.group(1)]

        return text

    @staticmethod
    def _to_fullwidth_punct(text):
        """把与中文相邻的半角标点转为全角"""
        mapping = {',': '，', '.': '。', '!': '！', '?': '？', ':': '：', ';': '；'}
        chars = list(text)
        out = []
        for i, ch in enumerate(chars):
            if ch in mapping:
                prev_ch = chars[i - 1] if i > 0 else ''
                next_ch = chars[i + 1] if i + 1 < len(chars) else ''
                if ('一' <= prev_ch <= '鿿') or ('一' <= next_ch <= '鿿'):
                    out.append(mapping[ch])
                    continue
            out.append(ch)
        return ''.join(out)

    @staticmethod
    def _voiced_ratio(audio: np.ndarray, sr: int = 16000, frame: float = 0.02,
                      thresh: float = 0.005) -> float:
        """返回「有声帧」占比（20ms 帧中 RMS > thresh 的比例）。

        真实语音一般 10~30%；敲击/按键声只有 ~1%。
        """
        try:
            a = np.asarray(audio, dtype=np.float32)
            if a.ndim > 1:
                a = a.mean(axis=1)
            n = int(sr * frame)
            if n <= 0 or len(a) < n:
                return 0.0
            frames = a[: len(a) // n * n].reshape(-1, n)
            rms = np.sqrt((frames ** 2).mean(axis=1))
            return float((rms > thresh).mean())
        except Exception:
            return 1.0   # 出错时不拦截

    def _pcm_to_16k(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """将 PCM 数据重采样到 16000 Hz（跳过 WAV 编解码）"""
        # 多声道 → 单声道（取平均）
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr == 16000:
            return audio.astype(np.float32, copy=False)
        target_len = int(len(audio) * 16000 / sr)
        return np.interp(
            np.linspace(0, len(audio) - 1, target_len),
            np.arange(len(audio)),
            audio,
        ).astype(np.float32)

    def process_audio_pcm(self, audio: np.ndarray, sr: int, mode="transcriptions"):
        """直接处理 PCM 音频数据（跳过 WAV 编解码，提速 ~0.3s）

        Args:
            audio: float32 PCM 数据
            sr: 原始采样率
            mode: 'transcriptions' 或 'translations'

        Returns:
            tuple: (结果文本, 错误信息)
        """
        try:
            start_time = time.time()
            logger.info(f"正在使用本地 whisper.cpp 处理音频... (模式: {mode})")

            audio_array = self._pcm_to_16k(audio, sr)

            # 能量检测：静音/环境噪声 → 跳过转录，防止幻觉
            rms = float(np.sqrt(np.mean(audio_array ** 2)))
            if rms < self.rms_threshold:
                logger.info(f"音频能量过低 (RMS={rms:.5f})，跳过转录")
                return None, None
            # 有声帧占比：单次敲击/短促噪声能量不低但几乎没有语音 → 丢弃
            vr = self._voiced_ratio(audio_array)
            if vr < self.min_voiced_ratio:
                logger.info(f"语音占比过低 (voiced={vr:.1%})，跳过转录")
                return None, None

            result = self._transcribe(audio_array)

            # 命令规范化: "slash quit" → "/quit"
            result = self._normalize_commands(result)

            # 只剩标点（如 "。"）→ 视为无内容，避免粘贴一个孤零零的标点
            if result and not re.search(r"[0-9A-Za-z\u4e00-\u9fff]", result):
                logger.info(f"转录结果无有效文字（仅标点 {result!r}），丢弃")
                result = None

            logger.info(f"本地处理成功 ({mode}), 耗时: {time.time() - start_time:.1f}秒")
            logger.info(f"转录结果: {result}")

            if self.enable_kimi_polish and result:
                result = self.kimi_processor.polish_text(result)

            if mode == "translations" and result:
                logger.info("正在翻译结果...")
                result = self.translate_processor.translate(result)
                logger.info(f"翻译结果: {result}")

            return result, None

        except TimeoutError:
            error_msg = f"❌ 本地处理超时 ({self.timeout_seconds}秒)"
            logger.error(error_msg)
            return None, error_msg
        except Exception as e:
            error_msg = f"❌ {str(e)}"
            logger.error(f"本地音频处理错误: {str(e)}", exc_info=True)
            return None, error_msg
        finally:
            pass

    def process_audio(self, audio_buffer, mode="transcriptions", prompt="", archive_path=None):
        """处理音频（转录或翻译）

        Args:
            audio_buffer: 音频数据缓冲
            mode: 'transcriptions' 或 'translations'
            prompt: 提示词（暂不支持）

        Returns:
            tuple: (结果文本, 错误信息)
        """
        try:
            start_time = time.time()
            logger.info(f"正在使用本地 whisper.cpp 处理音频... (模式: {mode})")

            audio_array = self._load_and_resample(audio_buffer)

            # 能量检测：静音/环境噪声 → 跳过转录，防止幻觉
            rms = float(np.sqrt(np.mean(audio_array ** 2)))
            if rms < self.rms_threshold:
                logger.info(f"音频能量过低 (RMS={rms:.5f})，跳过转录")
                return None, None
            # 有声帧占比：单次敲击/短促噪声能量不低但几乎没有语音 → 丢弃
            vr = self._voiced_ratio(audio_array)
            if vr < self.min_voiced_ratio:
                logger.info(f"语音占比过低 (voiced={vr:.1%})，跳过转录")
                return None, None

            result = self._transcribe(audio_array)

            # 命令规范化: "slash quit" → "/quit"
            result = self._normalize_commands(result)

            # 只剩标点（如 "。"）→ 视为无内容，避免粘贴一个孤零零的标点
            if result and not re.search(r"[0-9A-Za-z\u4e00-\u9fff]", result):
                logger.info(f"转录结果无有效文字（仅标点 {result!r}），丢弃")
                result = None

            logger.info(f"本地处理成功 ({mode}), 耗时: {time.time() - start_time:.1f}秒")
            logger.info(f"转录结果: {result}")

            if self.enable_kimi_polish and result:
                result = self.kimi_processor.polish_text(result)

            if mode == "translations" and result:
                logger.info("正在翻译结果...")
                result = self.translate_processor.translate(result)
                logger.info(f"翻译结果: {result}")

            return result, None

        except TimeoutError:
            error_msg = f"❌ 本地处理超时 ({self.timeout_seconds}秒)"
            logger.error(error_msg)
            return None, error_msg
        except Exception as e:
            error_msg = f"❌ {str(e)}"
            logger.error(f"本地音频处理错误: {str(e)}", exc_info=True)
            return None, error_msg
        finally:
            try:
                audio_buffer.close()
            except Exception:
                pass

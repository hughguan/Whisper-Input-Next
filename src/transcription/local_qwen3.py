"""本地 Qwen3-ASR 转录（MLX 4bit，Apple Silicon GPU）

用法：
  .env:  LOCAL_ASR_BACKEND=qwen3  或 hybrid

选型（2026-12 实测，同批 12 条录音）：
  格式                磁盘    内存(footprint)  加载    中位延迟  相对 bf16 差异
  bf16 (qwen-asr)     4.4GB   6.03 GB        14.1s   1.47s      —
  8bit (MLX)          2.3GB   2.55 GB         2.3s   1.04s      7.2%
  4bit (MLX)  ← 采用  1.5GB   1.73 GB         1.4s   0.80s      6.9%
  Whisper CoreML      2.7GB   1.67 GB         2~3s   1.60s       —

  → 4bit 比 bf16 省 4.3GB 内存、快 ~45%，精度差异仅标点/语气词级别（噪声）。

特点：
  • 中文 + 英文技术词都强（对比 Whisper：中文 WER 减半）
  • 支持 hotwords（列表）偏置，实测 "Lootus" → "Bluetooth"
  • 复用 LocalWhisperProcessor 的全部后处理：RMS 静音过滤 / 全角标点 / 术语纠正 / 命令归一化
"""

import os
import re
import time

import numpy as np

from .local_whisper import LocalWhisperProcessor
from ..utils.logger import logger

DEFAULT_MODEL_DIR = "/Users/hughguan/Whisper-Input-Next/models/qwen3-asr-1.7b-4bit"

# 默认热词（可用 .env 的 QWEN3_HOTWORDS 覆盖，逗号分隔）
DEFAULT_HOTWORDS = (
    "Qwen3-ASR,千问三,1.7B,Bluetooth,GitHub CLI,fork,remote,push,CoreML,Agent,"
    "Whisper,SenseVoice,ASR,性能评估,重复测试,术语纠正表,Readme,Markdown,Hybrid,Whisper"
)


class LocalQwen3Processor(LocalWhisperProcessor):
    """Qwen3-ASR-1.7B（MLX 4bit 量化）本地转录"""

    _FILLERS = "啊|呃|嗯|哦|哎|唉"

    def __init__(self):
        self.q3_model = None
        self._q3_dir = os.getenv("QWEN3_MODEL_DIR", DEFAULT_MODEL_DIR)
        self._q3_lang = os.getenv("QWEN3_LANG", "Chinese") or None
        self._q3_max_tokens = int(os.getenv("QWEN3_MAX_NEW_TOKENS", "256"))
        raw_hw = os.getenv("QWEN3_HOTWORDS", DEFAULT_HOTWORDS)
        self._q3_hotwords = [w.strip() for w in raw_hw.split(",") if w.strip()]
        super().__init__()

    # ------------------------------------------------------------------
    def _load_model(self) -> bool:
        if self._model_ready:
            return True
        try:
            from mlx_audio.stt.utils import load_model  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            self._last_load_error = f"mlx-audio 未安装: {exc}"
            logger.error(self._last_load_error)
            return False

        if not os.path.isdir(self._q3_dir):
            self._last_load_error = f"Qwen3-ASR 模型目录不存在: {self._q3_dir}"
            logger.error(self._last_load_error)
            return False

        logger.info(f"正在加载 Qwen3-ASR (MLX): {self._q3_dir}")
        t0 = time.time()
        try:
            from mlx_audio.stt.utils import load_model
            self.q3_model = load_model(self._q3_dir)
            self._model_ready = True
            self._use_coreml = False
            self._last_load_error = None
            logger.info(f"Qwen3-ASR 加载完成，耗时: {time.time() - t0:.1f}秒")
        except Exception as exc:  # noqa: BLE001
            self._last_load_error = str(exc)
            self._model_ready = False
            logger.error(f"Qwen3-ASR 加载失败: {exc}")
            return False

        # 预热：首次推理有 MPS/MLX JIT 开销（~2-3s），启动时先跑一次静音
        self._warm_up()
        return True

    def _warm_up(self):
        """启动后做一次 dummy 推理，消除首次使用的冷启动延迟"""
        try:
            from mlx_audio.stt.generate import generate_transcription
            dummy = np.zeros(16000, dtype=np.float32)  # 1s 静音
            t0 = time.time()
            generate_transcription(
                model=self.q3_model, audio=dummy, verbose=False,
                max_tokens=8, **(({"language": self._q3_lang}) if self._q3_lang else {}),
            )
            logger.info(f"Qwen3 预热完成，耗时: {time.time() - t0:.1f}秒")
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Qwen3 预热失败（不影响使用）: {exc}")

    # ------------------------------------------------------------------
    def _strip_fillers(self, text: str) -> str:
        """去掉 Qwen 保留的语气词（啊/呃/嗯…），保留语义与标点"""
        if not text:
            return text
        f = self._FILLERS
        out = text
        out = re.sub(rf"[，、]\s*(?:{f})\s*[，、]", "，", out)      # ，啊， → ，
        out = re.sub(rf"^[，、]?\s*(?:{f})\s*[，、]?", "", out)      # 句首 啊，→ 删
        out = re.sub(rf"\s*(?:{f})\s*(?=[。！？])|[，、]\s*(?:{f})\s*$", "", out)  # 句尾
        out = re.sub(rf"\s*(?:{f})\s*", "", out)                   # 其余残留
        out = re.sub(r"[，、]\s*([。！？])", r"\1", out)              # ，。 → 。
        out = re.sub(r"([。！？])\s*[，、]", r"\1", out)              # 。， → 。
        out = re.sub(r"\s+", " ", out)
        return out.strip()

    # ------------------------------------------------------------------
    def _looks_like_hotword_echo(self, text: str) -> bool:
        """检测「热词提示词被回显」的幻觉。

        mlx-audio 把 hotwords 折进 system_prompt；当录音太短/无语音时，
        LLM 会直接“继续”这个提示词，输出一串热词（如 "Qwen3-ASR, 千问三, 1.7B, ..."）。

        判据：命中的热词 **≥ 8 个（或热词表的 40%）**，**且**去掉这些热词后几乎
        不剩其他内容。阈值调高是因为「GitHub CLI fork remote push」这类**真实的
        中英混说短句**只会命中 4 个热词，不能误杀。
        """
        if not text or not self._q3_hotwords:
            return False
        hits = [w for w in self._q3_hotwords if w and w in text]
        need = max(8, int(len(self._q3_hotwords) * 0.4))
        if len(hits) < need:
            return False

        rest = text
        for w in sorted(hits, key=len, reverse=True):
            rest = rest.replace(w, "")
        rest = re.sub(r"[\s,，、。．.!?！？;；:：\-—_/()（）\"'“”‘’]", "", rest)
        # 回显：去掉热词后几乎无剩余内容
        return len(rest) <= max(3, int(len(text) * 0.1))

    def _transcribe(self, audio_array: np.ndarray) -> str:
        if not self._model_ready and not self._load_model():
            raise RuntimeError(f"模型未就绪: {self._last_load_error}")

        from mlx_audio.stt.generate import generate_transcription

        audio = np.asarray(audio_array, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        dur = len(audio) / 16000.0

        kwargs = dict(max_tokens=self._q3_max_tokens, verbose=False)
        if self._q3_lang:
            kwargs["language"] = self._q3_lang
        # 热词仅对“足够长”的录音生效：极短/无语音时 hotwords 会被回显
        if self._q3_hotwords and dur >= float(os.getenv("QWEN3_HOTWORDS_MIN_SECONDS", "3")):
            kwargs["hotwords"] = self._q3_hotwords

        res = generate_transcription(model=self.q3_model, audio=audio, **kwargs)
        text = (getattr(res, "text", "") or "")

        if self._looks_like_hotword_echo(text):
            # 命中回显 → 去掉 hotwords 重跑一次（无热词提示就不会被续写）
            logger.warning(f"检测到热词回显，改用无热词方式重试: {text[:60]}")
            retry_kwargs = {k: v for k, v in kwargs.items() if k != "hotwords"}
            res = generate_transcription(model=self.q3_model, audio=audio, **retry_kwargs)
            text = (getattr(res, "text", "") or "")
            if self._looks_like_hotword_echo(text):
                logger.warning(f"无热词重试仍为回显，丢弃: {text[:80]}")
                return ""
            logger.info(f"无热词重试成功: {text.strip()[:80]}")

        text = self._strip_fillers(text)

        if self.fullwidth_punct:
            text = self._to_fullwidth_punct(text)
        text = self._apply_post_fixes(text)
        return text.strip()

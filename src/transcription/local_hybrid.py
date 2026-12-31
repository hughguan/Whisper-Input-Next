"""Hybrid 本地 ASR：短句走 Qwen3-ASR，长句走 Whisper(CoreML ANE)

依据实测（同一批 30 条录音）：

    录音长度    Qwen3-1.7B    Whisper+CoreML    胜者
    2.9–10s     0.36–1.2s     1.5–1.7s          Qwen3（快 2–4x，中文术语更准）
    12s         1.17s         1.7s              Qwen3
    18–20s      2.1–2.9s      1.8–2.1s          Whisper
    24–37s      3.0–6.4s      1.8–2.2s          Whisper（快 2–3x）

交叉点约 14 秒，所以：
    ≤ HYBRID_LONG_SECONDS（默认 14s）→ Qwen3-ASR
    >  HYBRID_LONG_SECONDS           → Whisper + CoreML ANE
"""

import os

import numpy as np

from .local_whisper import LocalWhisperProcessor
from ..utils.logger import logger


class LocalHybridProcessor(LocalWhisperProcessor):
    """短句 Qwen3 / 长句 Whisper 自动路由"""

    def __init__(self):
        self._long_seconds = float(os.getenv("HYBRID_LONG_SECONDS", "14"))
        self._q3 = None
        self._wh = None
        self._q3_ok = False
        self._wh_ok = False
        super().__init__()

    # ------------------------------------------------------------------
    def _load_model(self) -> bool:
        if self._model_ready:
            return True
        try:
            from .local_qwen3 import LocalQwen3Processor
        except Exception as exc:  # noqa: BLE001
            self._last_load_error = f"Qwen3 处理器不可用: {exc}"
            logger.error(self._last_load_error)
            return False

        logger.info("Hybrid: 加载 Qwen3-ASR（短句）与 Whisper CoreML（长句）...")
        try:
            self._q3 = LocalQwen3Processor()
            self._q3_ok = bool(getattr(self._q3, "_model_ready", False))
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Hybrid: Qwen3 初始化失败: {exc}")
            self._q3_ok = False
        try:
            self._wh = LocalWhisperProcessor()
            self._wh_ok = bool(getattr(self._wh, "_model_ready", False))
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Hybrid: Whisper 初始化失败: {exc}")
            self._wh_ok = False

        self._model_ready = self._q3_ok or self._wh_ok
        if not self._model_ready:
            self._last_load_error = "Qwen3 与 Whisper 都不可用"
            return False
        logger.info(
            f"Hybrid 就绪: Qwen3={'✅' if self._q3_ok else '❌'} "
            f"Whisper={'✅' if self._wh_ok else '❌'} "
            f"阈值={self._long_seconds:.0f}s"
        )
        return True

    # ------------------------------------------------------------------
    def _transcribe(self, audio_array: np.ndarray) -> str:
        if not self._model_ready and not self._load_model():
            raise RuntimeError(f"模型未就绪: {self._last_load_error}")

        audio = np.asarray(audio_array, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        dur = len(audio) / 16000.0
        use_q3 = dur <= self._long_seconds

        # 优先所选引擎，失败则回退另一个
        order = []
        if use_q3:
            order = [(self._q3, self._q3_ok, "Qwen3"), (self._wh, self._wh_ok, "Whisper")]
        else:
            order = [(self._wh, self._wh_ok, "Whisper"), (self._q3, self._q3_ok, "Qwen3")]

        last_err = None
        for proc, ok, name in order:
            if not ok or proc is None:
                continue
            try:
                logger.info(f"Hybrid: {dur:.1f}s → {name}")
                text = proc._transcribe(audio)
                return text
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                logger.warning(f"Hybrid: {name} 转录失败，尝试另一个: {exc}")

        raise RuntimeError(f"Hybrid 转录失败: {last_err}")

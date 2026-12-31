"""macOS 状态栏控制器，显示 Whisper-Input 的运行状态。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from AppKit import NSBezierPath, NSColor, NSImageOnly, NSImageScaleProportionallyDown, NSMakePoint, NSMakeRect
from Cocoa import (
    NSApplication,
    NSApplicationActivationPolicyProhibited,
    NSImage,
    NSMenu,
    NSMenuItem,
    NSStatusBar,
    NSVariableStatusItemLength,
)
from PyObjCTools import AppHelper

from src.keyboard.inputState import InputState


@dataclass(frozen=True)
class _StateVisual:
    fallback_text: str
    description: str
    env_key: str


_STATE_VISUALS = {
    InputState.IDLE: _StateVisual("🎙️", "空闲", "IDLE"),
    InputState.RECORDING: _StateVisual("🔴", "录音中 (OpenAI)", "RECORDING"),
    InputState.RECORDING_TRANSLATE: _StateVisual("🔴", "录音中 (翻译)", "RECORDING"),
    InputState.RECORDING_KIMI: _StateVisual("🟠", "录音中 (本地 Whisper)", "RECORDING"),
    InputState.DOUBAO_STREAMING: _StateVisual("🟢", "流式识别中 (豆包)", "RECORDING"),
    InputState.PROCESSING: _StateVisual("🔵", "转录处理中", "PROCESSING"),
    InputState.PROCESSING_KIMI: _StateVisual("🔵", "转录处理中", "PROCESSING"),
    InputState.TRANSLATING: _StateVisual("🟡", "翻译中", "PROCESSING"),
    InputState.WARNING: _StateVisual("⚠️", "警告", "PROCESSING"),
    InputState.ERROR: _StateVisual("❗️", "错误", "PROCESSING"),
}


class StatusBarController:
    """管理状态栏图标和提示信息。"""

    def __init__(self) -> None:
        self._status_item = None
        self._menu = None
        self._current_state: InputState = InputState.IDLE
        self._queue_length: int = 0

        self._custom_icons: Dict[str, NSImage] = {}
        self._load_custom_icons()

    def start(self) -> None:
        """启动状态栏控件并进入事件循环。"""
        AppHelper.callAfter(self._setup)
        # 用 runEventLoop（而非 runConsoleEventLoop）：后者只跑 run loop、不派发 NSApp 的
        # 鼠标事件，导致悬浮窗收不到点击（长按重启失效）。runEventLoop 才会把鼠标事件
        # 投递给窗口；状态栏/动画/callAfter 一切照常。
        AppHelper.runEventLoop()

    def update_state(
        self,
        state: InputState,
        *,
        queue_length: int = 0,
    ) -> None:
        """更新状态显示"""

        queue_length = max(0, queue_length)

        def _apply() -> None:
            self._current_state = state
            self._queue_length = queue_length
            self._refresh()

        AppHelper.callAfter(_apply)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _setup(self) -> None:
        app = NSApplication.sharedApplication()
        app.setActivationPolicy_(NSApplicationActivationPolicyProhibited)

        status_bar = NSStatusBar.systemStatusBar()
        self._status_item = status_bar.statusItemWithLength_(NSVariableStatusItemLength)

        button = self._status_item.button()
        if button is not None:
            button.setTitle_("🎙️")
            button.setToolTip_("Whisper-Input - 空闲")

        self._menu = NSMenu.alloc().init()
        quit_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "Quit Whisper-Input", "terminate:", ""
        )
        self._menu.addItem_(quit_item)
        self._status_item.setMenu_(self._menu)

        self._refresh()

    def _refresh(self) -> None:
        if self._status_item is None:
            return
        button = self._status_item.button()
        if button is None:
            return

        title, image, tooltip = self._icon_and_tooltip()

        if image is not None:
            image.setSize_((18.0, 18.0))
            button.setImage_(image)
            button.setTitle_(title)
            button.setImageScaling_(NSImageScaleProportionallyDown)
            button.setImagePosition_(NSImageOnly)
        else:
            button.setImage_(None)
            button.setTitle_(title)
            button.setImagePosition_(0)

        button.setToolTip_(tooltip)

    def _icon_and_tooltip(self) -> Tuple[str, Optional[NSImage], str]:
        visual = _STATE_VISUALS.get(self._current_state, _STATE_VISUALS[InputState.IDLE])

        image = self._custom_icons.get(visual.env_key)
        title = ""

        if image is None:
            title = visual.fallback_text
            if self._queue_length:
                title = f"{title}{self._queue_length}" if self._queue_length < 10 else f"{title}*"
        elif self._queue_length:
            # 使用自定义图片时将排队数量显示为文字
            title = f" {self._queue_length if self._queue_length < 10 else '*'}"

        tooltip = f"Whisper-Input - {visual.description}"
        if self._queue_length:
            tooltip += f" | 待处理任务 {self._queue_length}"

        return title, image, tooltip

    def _load_custom_icons(self) -> None:
        template_flag = os.getenv("STATUS_ICON_TEMPLATE", "false").lower() == "true"

        base_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "assets", "icons")
        )

        def _resolve_path(env_key: str) -> Optional[str]:
            env_path = os.getenv(f"STATUS_ICON_{env_key}")
            if env_path:
                return env_path
            default_name = {
                "IDLE": "idle.png",
                "RECORDING": "recording.png",
                "PROCESSING": "transcripting.png",
            }.get(env_key)
            if not default_name:
                return None
            return os.path.join(base_dir, default_name)

        def _try_load(env_key: str) -> None:
            path = _resolve_path(env_key)
            if not path or not os.path.exists(path):
                return
            image = NSImage.alloc().initWithContentsOfFile_(path)
            if image is None:
                print(f"[StatusBar] 图标加载失败: {path}")
                return
            image.setTemplate_(template_flag)
            self._custom_icons[env_key] = image
            print(f"[StatusBar] 已加载图标: {env_key} <- {path}")

        # 没有找到自定义 PNG 时，使用内置 Flat 风格矢量图标
        self._build_flat_icons()

    def _build_flat_icons(self) -> None:
        """生成现代 Flat 风格的平直状态栏图标（idle / recording / processing）。"""
        if "IDLE" not in self._custom_icons:
            self._custom_icons["IDLE"] = self._draw_flat_icon("idle")
        if "RECORDING" not in self._custom_icons:
            self._custom_icons["RECORDING"] = self._draw_flat_icon("recording")
        if "PROCESSING" not in self._custom_icons:
            self._custom_icons["PROCESSING"] = self._draw_flat_icon("processing")

    @staticmethod
    def _draw_flat_icon(kind: str) -> NSImage:
        """用 NSBezierPath 直接绘制 18x18 的 Flat 图标，避免外部图片/emoji 依赖。"""
        image = NSImage.alloc().initWithSize_((18.0, 18.0))

        if kind == "processing":
            # Flat 波形/处理中：四根圆角竖条，蓝色强调
            image.lockFocus()
            NSColor.colorWithCalibratedRed_green_blue_alpha_(0.039, 0.518, 1.0, 1.0).set()
            bars = [
                (2.8, 6.5, 2.6, 5.0),
                (7.0, 4.0, 2.6, 10.0),
                (11.2, 5.5, 2.6, 7.0),
                (15.4, 7.2, 2.6, 3.6),
            ]
            for x, y, w, h in bars:
                path = NSBezierPath.bezierPath()
                path.appendBezierPathWithRoundedRect_xRadius_yRadius_(NSMakeRect(x, y, w, h), 1.3, 1.3)
                path.fill()
            image.unlockFocus()
            image.setTemplate_(False)
            return image

        if kind == "recording":
            # 录音：Flat 红色麦克风
            color = NSColor.colorWithCalibratedRed_green_blue_alpha_(1.0, 0.271, 0.227, 1.0)
            return StatusBarController._draw_flat_mic(image, color, template=False)

        # 空闲：单色模板图标，自动适配浅色/深色菜单栏
        color = NSColor.colorWithCalibratedRed_green_blue_alpha_(0.0, 0.0, 0.0, 1.0)
        return StatusBarController._draw_flat_mic(image, color, template=True)

    @staticmethod
    def _draw_flat_mic(image: NSImage, color: NSColor, *, template: bool) -> NSImage:
        image.lockFocus()
        color.set()

        # 麦克风主体：圆角胶囊
        body = NSBezierPath.bezierPath()
        body.appendBezierPathWithRoundedRect_xRadius_yRadius_(NSMakeRect(6.4, 7.4, 5.2, 8.2), 2.6, 2.6)
        body.fill()

        # 麦克风托架：底部圆弧
        cradle = NSBezierPath.bezierPath()
        cradle.appendBezierPathWithArcWithCenter_radius_startAngle_endAngle_(
            NSMakePoint(9.0, 9.1), 5.0, 202.0, 338.0
        )
        cradle.setLineWidth_(1.7)
        cradle.setLineCapStyle_(1)
        cradle.stroke()

        # 竖杆
        stem = NSBezierPath.bezierPath()
        stem.moveToPoint_(NSMakePoint(9.0, 4.1))
        stem.lineToPoint_(NSMakePoint(9.0, 2.7))
        stem.setLineWidth_(1.7)
        stem.setLineCapStyle_(1)
        stem.stroke()

        # 底座横线
        base = NSBezierPath.bezierPath()
        base.moveToPoint_(NSMakePoint(6.4, 2.7))
        base.lineToPoint_(NSMakePoint(11.6, 2.7))
        base.setLineWidth_(1.7)
        base.setLineCapStyle_(1)
        base.stroke()

        image.unlockFocus()
        image.setTemplate_(template)
        return image

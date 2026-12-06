"""纯只读悬浮窗 AI 军师包（零自动点击、零内存注入、YOLO+OCR 全自动盯屏 + 本地毫秒级 ONNX 推理）。"""

from .capture import ScreenReading, ScreenStateReader, WindowInfo, list_candidate_windows
from .inference import AdvisorOutput, LiveProduceAdvisor, MacroONNXBackend
from .vision import CardNameMatcher, SmartScreenAnalyzer, VisionReading, YoloProduceDetector

__all__ = [
    "AdvisorOutput",
    "CardNameMatcher",
    "LiveProduceAdvisor",
    "MacroONNXBackend",
    "ScreenReading",
    "ScreenStateReader",
    "SmartScreenAnalyzer",
    "VisionReading",
    "WindowInfo",
    "YoloProduceDetector",
    "list_candidate_windows",
]

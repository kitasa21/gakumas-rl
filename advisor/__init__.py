"""纯只读悬浮窗 AI 军师包（零自动点击、零内存注入、本地毫秒级 ONNX 推理）。"""

from .capture import ScreenReading, ScreenStateReader, WindowInfo, list_candidate_windows
from .inference import AdvisorOutput, LiveProduceAdvisor, MacroONNXBackend

__all__ = [
    "AdvisorOutput",
    "LiveProduceAdvisor",
    "MacroONNXBackend",
    "ScreenReading",
    "ScreenStateReader",
    "WindowInfo",
    "list_candidate_windows",
]

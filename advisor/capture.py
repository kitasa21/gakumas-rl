"""纯只读游戏窗口截屏与可选 OCR 数值感知模块（严格只读，零模拟输入，零 pywin32 依赖）。

设计原则：
- 仅通过 Python 标准库 ctypes 调用只读 Win32 窗口几何查询 API + PIL.ImageGrab 像素抓取，
  无需额外安装 pywin32，且绝不包含任何鼠标点击、键盘注入、ADB 控制或游戏内存读取代码；
- 面向 9:16 竖屏基准（720×1280）：若游戏运行在宽屏窗口/模拟器中，会自动居中裁剪 9:16 画面再缩放；
- OCR 后端（rapidocr-onnxruntime）为可选依赖：未安装时仍可正常截屏并回退到手动快速校准。
"""

from __future__ import annotations

import ctypes
import re
import sys
from ctypes import wintypes
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from PIL import Image, ImageGrab

    PIL_AVAILABLE = True
except ImportError:
    Image = None  # type: ignore
    ImageGrab = None  # type: ignore
    PIL_AVAILABLE = False

try:
    from rapidocr_onnxruntime import RapidOCR

    OCR_AVAILABLE = True
except ImportError:
    RapidOCR = None  # type: ignore
    OCR_AVAILABLE = False

WIN32_AVAILABLE = sys.platform == "win32"

if WIN32_AVAILABLE:
    _user32 = ctypes.windll.user32
    _WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
else:
    _user32 = None
    _WNDENUMPROC = None


# 常见《学园偶像大师》运行宿主窗口关键词（大小写不敏感）
GAME_WINDOW_KEYWORDS: Tuple[str, ...] = (
    "学マス",
    "学園アイドルマスター",
    "gakumas",
    "mumu",
    "scrcpy",
    "dmm",
    "ldplayer",
    "bluestacks",
    "nox",
    "雷电",
    "夜神",
)

# 基于 720×1280 竖屏坐标系的数值 ROI: (x, y, w, h)
PORTRAIT_ROIS_720X1280: Dict[str, Tuple[int, int, int, int]] = {
    "stamina": (20, 88, 200, 62),
    "p_points": (315, 88, 140, 56),
    "votes": (460, 88, 230, 62),
    "vo": (150, 668, 136, 80),
    "da": (300, 668, 136, 80),
    "vi": (450, 668, 136, 80),
}


@dataclass
class WindowInfo:
    hwnd: int
    title: str
    width: int
    height: int
    is_priority: bool = False

    def display_label(self) -> str:
        star = "★ " if self.is_priority else ""
        short = self.title if len(self.title) <= 34 else self.title[:31] + "..."
        return f"{star}{short} ({self.width}×{self.height})"


@dataclass
class ScreenReading:
    ok: bool
    ocr_available: bool
    stamina: Optional[int] = None
    max_stamina: Optional[int] = None
    p_points: Optional[int] = None
    params: Optional[Tuple[int, int, int]] = None
    votes: Optional[int] = None
    raw_texts: Dict[str, str] = field(default_factory=dict)
    message: str = ""
    image_size: Tuple[int, int] = (0, 0)


def _is_priority_title(title: str) -> bool:
    low = title.lower()
    return any(kw in low for kw in GAME_WINDOW_KEYWORDS)


def _get_window_title(hwnd: int) -> str:
    length = int(_user32.GetWindowTextLengthW(hwnd))
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    _user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value.strip()


def _get_client_size(hwnd: int) -> Tuple[int, int]:
    rect = wintypes.RECT()
    if not _user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return 0, 0
    return int(rect.right - rect.left), int(rect.bottom - rect.top)


def list_candidate_windows(min_size: int = 200) -> List[WindowInfo]:
    """枚举当前可见桌面窗口，优先置顶疑似学マス/模拟器窗口（纯只读查询）。"""
    if not WIN32_AVAILABLE or _user32 is None or _WNDENUMPROC is None:
        return []

    found: List[WindowInfo] = []

    def _enum_cb(hwnd: int, _lparam: int) -> bool:
        try:
            if not _user32.IsWindowVisible(hwnd):
                return True
            title = _get_window_title(hwnd)
            if not title:
                return True
            w, h = _get_client_size(hwnd)
            if w < min_size or h < min_size:
                return True
            found.append(
                WindowInfo(
                    hwnd=int(hwnd),
                    title=title,
                    width=w,
                    height=h,
                    is_priority=_is_priority_title(title),
                )
            )
        except Exception:
            pass
        return True

    try:
        cb = _WNDENUMPROC(_enum_cb)
        _user32.EnumWindows(cb, 0)
    except Exception:
        return []

    found.sort(key=lambda x: (not x.is_priority, x.title.lower()))
    return found


def capture_window_client(hwnd: int) -> Tuple[Optional[Any], str]:
    """抓取指定窗口客户区的 RGB 图像（只读截屏，不激活或点击窗口）。"""
    if not WIN32_AVAILABLE or _user32 is None:
        return None, "当前系统非 Windows，无法使用 Win32 窗口抓取。"
    if not PIL_AVAILABLE:
        return None, "当前环境缺少 Pillow (PIL)，无法截屏。"
    try:
        if not _user32.IsWindow(hwnd):
            return None, "目标窗口已关闭，请点击“刷新”重新选择。"
        if _user32.IsIconic(hwnd):
            return None, "目标窗口处于最小化状态，请先还原游戏窗口（无需最大化）。"
        w, h = _get_client_size(hwnd)
        if w <= 10 or h <= 10:
            return None, "窗口客户区尺寸无效。"
        pt = wintypes.POINT(0, 0)
        if not _user32.ClientToScreen(hwnd, ctypes.byref(pt)):
            return None, "无法转换窗口屏幕坐标。"
        bbox = (int(pt.x), int(pt.y), int(pt.x + w), int(pt.y + h))
        try:
            img = ImageGrab.grab(bbox=bbox, all_screens=True)
        except TypeError:
            # 兼容 Pillow 5.x（不支持 all_screens 参数）
            img = ImageGrab.grab(bbox=bbox)
        return img.convert("RGB"), "ok"
    except Exception as exc:
        return None, f"截屏失败: {exc}"


def normalize_portrait_720x1280(img: Any) -> Any:
    """将任意尺寸窗口图像归一到 720×1280 竖屏坐标系。"""
    w, h = img.size
    # 若模拟器/DMM 窗口为横屏带黑边，先居中裁剪出 9:16 竖屏内容区
    if h > 0 and (float(w) / float(h)) > 0.62:
        target_w = max(1, int(round(h * 9.0 / 16.0)))
        if target_w < w:
            x0 = (w - target_w) // 2
            img = img.crop((x0, 0, x0 + target_w, h))
    return img.resize((720, 1280), Image.BILINEAR)


# ---------------------------------------------------------------------- 纯文本解析工具（便于单测）
def parse_stamina_text(text: str) -> Tuple[Optional[int], Optional[int]]:
    """从 OCR 字符串中解析 '当前体力/最大体力'，如 '34 / 46' 或 '32\\n/32'。"""
    cleaned = re.sub(r"\s+", "", text or "").replace("｜", "/").replace("|", "/")
    m = re.search(r"(\d{1,3})/(\d{1,3})", cleaned)
    if not m:
        return None, None
    cur, mx = int(m.group(1)), int(m.group(2))
    if 1 <= mx <= 150 and 0 <= cur <= mx:
        return cur, mx
    return None, None


def parse_int_in_range(text: str, lo: int, hi: int) -> Optional[int]:
    """从 OCR 字符串中提取落在 [lo, hi] 范围内的整数（忽略逗号和 +增益前缀）。"""
    # 剔除形如 "+45" 的预览增益，避免误当成当前三维
    stripped = re.sub(r"\+\s*\d+", " ", text)
    candidates = re.findall(r"\d[\d,]*", stripped)
    valid: List[int] = []
    for tok in candidates:
        try:
            val = int(tok.replace(",", ""))
        except ValueError:
            continue
        if lo <= val <= hi:
            valid.append(val)
    if not valid:
        return None
    return valid[0]


class ScreenStateReader:
    """只读屏幕数值识别器：截屏 + 可选 RapidOCR 提取体力 / P点 / Vo·Da·Vi / 投票数。"""

    def __init__(self) -> None:
        self._ocr: Optional[Any] = None
        self._ocr_init_error: Optional[str] = None

    @property
    def ocr_available(self) -> bool:
        return OCR_AVAILABLE and self._ocr_init_error is None

    def _get_ocr(self) -> Optional[Any]:
        if not OCR_AVAILABLE:
            return None
        if self._ocr is None and self._ocr_init_error is None:
            try:
                self._ocr = RapidOCR()
            except Exception as exc:
                self._ocr_init_error = str(exc)
                return None
        return self._ocr

    def _ocr_crop(self, img_720: Any, roi: Tuple[int, int, int, int]) -> str:
        ocr = self._get_ocr()
        if ocr is None:
            return ""
        x, y, w, h = roi
        crop = img_720.crop((x, y, x + w, y + h))
        arr = np.array(crop)
        res, _ = ocr(arr)
        if not res:
            return ""
        texts: List[str] = []
        for item in res:
            if len(item) >= 2 and isinstance(item[1], str):
                texts.append(item[1].strip())
        return " ".join(texts).strip()

    def read_window(self, hwnd: int) -> ScreenReading:
        """对指定游戏窗口执行一次只读截屏并尝试 OCR 读数。"""
        img, status = capture_window_client(hwnd)
        if img is None:
            return ScreenReading(
                ok=False,
                ocr_available=self.ocr_available,
                message=status,
            )

        orig_size = (int(img.size[0]), int(img.size[1]))
        if not self.ocr_available:
            return ScreenReading(
                ok=True,
                ocr_available=False,
                image_size=orig_size,
                message=(
                    f"已成功只读抓取窗口 ({orig_size[0]}×{orig_size[1]})。"
                    "未安装 rapidocr-onnxruntime，请使用下方快速校准栏输入数值。"
                ),
            )

        norm = normalize_portrait_720x1280(img)
        raw: Dict[str, str] = {}
        for key, roi in PORTRAIT_ROIS_720X1280.items():
            raw[key] = self._ocr_crop(norm, roi)

        stamina, max_stamina = parse_stamina_text(raw.get("stamina", ""))
        p_points = parse_int_in_range(raw.get("p_points", ""), 0, 9999)
        votes = parse_int_in_range(raw.get("votes", ""), 0, 500000)
        vo = parse_int_in_range(raw.get("vo", ""), 0, 2600)
        da = parse_int_in_range(raw.get("da", ""), 0, 2600)
        vi = parse_int_in_range(raw.get("vi", ""), 0, 2600)
        params = (vo, da, vi) if (vo is not None and da is not None and vi is not None) else None

        hits = []
        if stamina is not None and max_stamina is not None:
            hits.append(f"体力 {stamina}/{max_stamina}")
        if p_points is not None:
            hits.append(f"P点 {p_points}")
        if params is not None:
            hits.append(f"三维 {params[0]}/{params[1]}/{params[2]}")
        if votes is not None:
            hits.append(f"票数 {votes:,}")

        if hits:
            msg = "OCR 读取成功: " + " | ".join(hits)
        else:
            msg = "已完成截屏，但当前画面未识别到数值（请确认处于周行动大地图界面，或手动校准）。"

        return ScreenReading(
            ok=True,
            ocr_available=True,
            stamina=stamina,
            max_stamina=max_stamina,
            p_points=p_points,
            params=params,
            votes=votes,
            raw_texts=raw,
            message=msg,
            image_size=orig_size,
        )

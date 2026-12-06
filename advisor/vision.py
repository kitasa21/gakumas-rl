"""全自动只读视觉感知引擎（YOLO ONNX 目标检测 + RapidOCR + 官方 935 卡池模糊匹配）。

严格只读边界：
- 仅分析只读截屏得到的 RGB 图像，绝不包含任何点击、按键、ADB 或内存读写代码；
- 双层架构：
  1. 若本地 models/ 目录存在外部 YOLO Produce 检测模型（如 producer.onnx），优先使用纯 onnxruntime + OpenCV
     （零 PyTorch / 零 Ultralytics 依赖）定位画面上的体力、P点、Vo/Da/Vi、剩余周数、SP 标记、技能卡与按钮框，
     自适应任意窗口分辨率与缩放比例；
  2. 若不存在 YOLO 模型，自动回退到全画面 RapidOCR + 关键词与坐标启发式解析。
- 内置基于官方 gakumas-data (BSD-3-Clause) 全量 935 技能卡名称的模糊匹配器，可自动识别 3 选 1 候选技能卡并实时给出推荐。
"""

from __future__ import annotations

import ast
import difflib
import json
import os
import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from gakumas_rl.catalog import GameCatalog, get_catalog
from gakumas_rl.nia_env import Phase

from .capture import (
    OCR_AVAILABLE,
    capture_window_client,
    normalize_portrait_720x1280,
    parse_int_in_range,
    parse_stamina_text,
)

try:
    import cv2

    CV2_AVAILABLE = True
except ImportError:
    cv2 = None  # type: ignore
    CV2_AVAILABLE = False

try:
    import onnxruntime as ort

    ORT_AVAILABLE = True
except ImportError:
    ort = None  # type: ignore
    ORT_AVAILABLE = False

try:
    from rapidocr_onnxruntime import RapidOCR
except ImportError:
    RapidOCR = None  # type: ignore


# 外部可选 YOLO 检测模型的默认类别名（标准 44 类 Produce UI 标注）
DEFAULT_YOLO_CLASS_NAMES: Dict[int, str] = {
    0: "Card: Item Exchange",
    1: "Back Button",
    2: "General Item",
    3: "Skill Card: Mental",
    4: "Blank Slot",
    5: "Universal button",
    6: "Producer Challenge: Stamina",
    7: "Dance",
    8: "Producer Challenge: P Manual",
    9: "Producer Challenge: Progress",
    10: "Producer Challenge: Skip",
    11: "Universal Options",
    12: "P Drink",
    13: "Producer Challenge: Target",
    14: "Producer Challenge: Skill Card Remove",
    15: "Fast Forward Button",
    16: "Producer Challenge: Skill Card Enhancement",
    17: "Producer Challenge: P Point",
    18: "Universal Tab Bar",
    19: "Skill Card: Info",
    20: "Producer Challenge: Bonus Indicator",
    21: "Special Item",
    22: "Producer Challenge: Action Info",
    23: "Close Button",
    24: "Universal Confirm button",
    25: "Producer Challenge: Training: Score",
    26: "Universal Checkbox",
    27: "Producer Challenge: Card Group",
    28: "Producer Challenge: Action",
    29: "Skip Button",
    30: "Universal Disable Button",
    31: "Vocal",
    32: "Skill Card: Active",
    33: "Skill Card: Trap",
    34: "Universal Modal Header",
    35: "Producer Challenge: Vacation",
    36: "Universal Switch",
    37: "Producer Challenge: Training: Remaining Rounds",
    38: "Producer Challenge: Recommend Action",
    39: "Current Location",
    40: "Universal Cancel button",
    41: "Visual",
    42: "Producer Challenge: Card Library",
    43: "Producer Challenge: Menu",
}


@dataclass
class Detection:
    class_id: int
    label: str
    conf: float
    box: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in original image coords

    @property
    def cx(self) -> float:
        return 0.5 * (self.box[0] + self.box[2])

    @property
    def cy(self) -> float:
        return 0.5 * (self.box[1] + self.box[3])

    @property
    def width(self) -> int:
        return max(0, self.box[2] - self.box[0])

    @property
    def height(self) -> int:
        return max(0, self.box[3] - self.box[1])


@dataclass
class VisionReading:
    ok: bool
    changed: bool = True
    scene: str = "UNKNOWN"  # WEEK_ACTION | CARD_DRAFT | SHOP_MENU | SPECIAL_GUIDANCE | WORK_CHOICE | AUDITION_TIER | IN_BATTLE | UNKNOWN
    yolo_active: bool = False
    ocr_active: bool = False
    latency_ms: float = 0.0
    week: Optional[int] = None
    remaining_weeks: Optional[int] = None
    stamina: Optional[int] = None
    max_stamina: Optional[int] = None
    p_points: Optional[int] = None
    params: Optional[Tuple[int, int, int]] = None
    param_bonuses: Optional[Tuple[float, float, float]] = None
    votes: Optional[int] = None
    sp_flags: Optional[Tuple[bool, bool, bool]] = None
    visible_options: List[str] = field(default_factory=list)
    draft_card_ids: List[int] = field(default_factory=list)
    draft_card_names: List[str] = field(default_factory=list)
    detection_count: int = 0
    summary: str = ""
    raw_texts: Dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------- 工具函数：文本规范化与解析
def normalize_jp_text(text: str) -> str:
    """将日文 OCR 文本统一规范化（NFKC、去除空白与常见标点噪声），便于精确/模糊卡名匹配。"""
    s = unicodedata.normalize("NFKC", text or "").strip()
    s = s.replace("＋", "+").replace("－", "-").replace("ー", "ー")
    s = re.sub(r"[\s・･·「」『』【】()（）\[\].,。、!！?？:：;；~～\"'`]+", "", s)
    return s.lower()


def parse_week_from_text(
    text: str,
    current_week: int = 1,
    allow_bare_int: bool = False,
) -> Tuple[Optional[int], Optional[int]]:
    """解析进度栏 OCR 文本，返回 (推断的 NIA MASTER 第几周 1..26, 剩余周数)。"""
    norm = unicodedata.normalize("NFKC", text or "")
    # 1) 直接出现 "第 X 週" 或 "X/26"
    m_direct = re.search(r"第\s*(\d{1,2})\s*[週周]", norm)
    if m_direct:
        w = int(m_direct.group(1))
        if 1 <= w <= 26:
            return w, max(0, 26 - w)
    m_ratio = re.search(r"(\d{1,2})\s*/\s*26", norm)
    if m_ratio:
        w = int(m_ratio.group(1))
        if 1 <= w <= 26:
            return w, max(0, 26 - w)

    # 2) 游戏内常见格式："あと X 週" / "残り X 週"（兼容 OCR 将 "週" 误识为 "周/调/調"）
    m_rem = re.search(r"(?:あと|残り|残)\s*(\d{1,2})\s*[週周调調]?", norm)
    if not m_rem:
        m_rem = re.search(r"(\d{1,2})\s*[週周调調]", norm)
    if not m_rem and allow_bare_int:
        # 剔除形如 "1次/2次/3次" 的场次编号，避免误把场次当剩余周数
        stripped_stage = re.sub(r"\d+\s*次", " ", norm)
        m_rem = re.search(r"\b(\d{1,2})\b", stripped_stage)
    if not m_rem:
        return None, None
    rem = int(m_rem.group(1))
    if not (0 <= rem <= 26):
        return None, None

    low = norm.lower()
    if any(k in low for k in ("一次", "1次", "melobang", "メロウ")):
        target_aud = 9
    elif any(k in low for k in ("二次", "2次", "galaxy", "quartet", "ギャラクシー", "カルテット")):
        target_aud = 17
    elif any(k in low for k in ("最終", "finale", "フィナーレ")):
        target_aud = 26
    else:
        # 根据当前追踪阶段推算距离下一次试镜的目标周（容错 OCR 把 "1次" 误读成 "3次"）
        if current_week <= 9 and rem <= 9:
            target_aud = 9
        elif current_week <= 17 and rem <= 8:
            target_aud = 17
        else:
            target_aud = 26

    inferred_week = max(1, min(26, target_aud - rem))
    return inferred_week, rem


def parse_bonus_pct_from_text(text: str) -> Optional[float]:
    """从属性栏 OCR 文本（如 '118\\n/2600\\n51.0%'）中提取三维加成百分比。"""
    norm = unicodedata.normalize("NFKC", text or "")
    m = re.search(r"(\d{1,3}(?:\.\d+)?)\s*%", norm)
    if not m:
        return None
    val = float(m.group(1))
    if 0.0 <= val <= 200.0:
        return val
    return None


def parse_stat_value_from_text(text: str) -> Optional[int]:
    """从属性栏 OCR 文本（如 '118\\n/2600\\n51.0%'）中精准提取当前三维，剔除上限 /2600 与 % 加成。"""
    norm = unicodedata.normalize("NFKC", text or "")
    cleaned = re.sub(r"/\s*\d+", " ", norm)
    cleaned = re.sub(r"\d+(?:\.\d+)?\s*%", " ", cleaned)
    return parse_int_in_range(cleaned, 10, 2600)


def _classify_action_by_button_color(rgb_arr: np.ndarray, box: Tuple[int, int, int, int]) -> Optional[str]:
    """当行动按钮 OCR 未能清晰识出文字时，按学マス各行动按钮官方独特 HSV 色相精准归类。

    实测 OpenCV Hue (0..179):
      - 差し入れ (activity): 橘红 H=2..14 (中位 ~8)
      - Vi 自主课: 明黄 H=18..34 (中位 ~23)
      - 相談 (shop): 翠绿 H=48..78
      - おでかけ (outing): 青绿/薄荷青 H=80..93 (中位 ~89)
      - Da 自主课: 天蓝/宝蓝 H=94..120 (中位 ~98)
      - 営業 (work): 薰衣草紫 H=124..152 (中位 ~131)
      - Vo 自主课: 品红粉 H=155..176 (中位 ~165)
    """
    if not CV2_AVAILABLE:
        return None
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if w < 12 or h < 12:
        return None
    patch = rgb_arr[y1 + int(h * 0.18) : y1 + int(h * 0.70), x1 + int(w * 0.15) : x2 - int(w * 0.15)]
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    sat_mask = (hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 80)
    if int(np.sum(sat_mask)) < max(10, int(patch.shape[0] * patch.shape[1] * 0.10)):
        return None
    hues = hsv[:, :, 0][sat_mask]
    scores = [
        (float(np.mean((hues >= 155) & (hues <= 176))), "lesson_vo"),
        (float(np.mean((hues >= 94) & (hues <= 120))), "lesson_da"),
        (float(np.mean((hues >= 18) & (hues <= 34))), "lesson_vi"),
        (float(np.mean((hues >= 80) & (hues <= 93))), "outing"),
        (float(np.mean((hues >= 2) & (hues <= 14))), "activity"),
        (float(np.mean((hues >= 48) & (hues <= 78))), "shop"),
        (float(np.mean((hues >= 124) & (hues <= 152))), "work"),
    ]
    best_score, best_key = max(scores, key=lambda x: x[0])
    return best_key if best_score >= 0.35 else None


def _has_sp_badge_on_button(rgb_arr: np.ndarray, box: Tuple[int, int, int, int]) -> bool:
    """检测自主课按钮左上角向外突出的紫青彩虹 SP 徽章（严格避开 Da 按钮蓝色主体）。"""
    if not CV2_AVAILABLE:
        return False
    ih, iw = rgb_arr.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    # SP 徽章主体突出在按钮左上角边缘上方
    rx1 = max(0, x1 - int(bw * 0.14))
    ry1 = max(0, y1 - int(bh * 0.24))
    rx2 = min(iw, x1 + int(bw * 0.34))
    ry2 = min(ih, y1 + int(bh * 0.09))
    patch = rgb_arr[ry1:ry2, rx1:rx2]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    sp_violet = (hsv[:, :, 0] >= 124) & (hsv[:, :, 0] <= 158) & (hsv[:, :, 1] >= 60) & (hsv[:, :, 2] >= 90)
    return float(np.mean(sp_violet)) >= 0.065


def classify_week_action_text(text: str) -> Optional[str]:
    """将单个行动按钮的 OCR 日文文本映射为标准 NIAEnv 选项 key。"""
    norm = unicodedata.normalize("NFKC", text or "").lower()
    if not norm.strip():
        return None
    if any(k in norm for k in ("営業", "お仕事", "仕事", "リゾート", "商業", "企業")):
        return "work"
    if any(k in norm for k in ("特別指導", "特別", "指導", "カスタム")):
        return "guidance"
    if any(k in norm for k in ("相談", "ショップ")):
        return "shop"
    if any(k in norm for k in ("おでかけ", "お出かけ", "外出")):
        return "outing"
    if any(k in norm for k in ("活動支給", "差し入れ", "差入れ", "活動")):
        return "activity"
    if any(k in norm for k in ("休む", "休息", "休み")):
        return "rest"
    if any(k in norm for k in ("ボーカル", "ﾎﾞｰｶﾙ", "vocal", "vo")):
        return "lesson_vo"
    if any(k in norm for k in ("ダンス", "ﾀﾞﾝｽ", "dance", "da")):
        return "lesson_da"
    if any(k in norm for k in ("ビジュアル", "ﾋﾞｼﾞｭｱﾙ", "visual", "vi")):
        return "lesson_vi"
    return None


def parse_votes_from_text(text: str) -> Optional[int]:
    """解析目标/粉丝投票栏文本，提取当前粉丝投票数。"""
    norm = unicodedata.normalize("NFKC", text or "")
    # 若出现 "12,340 / 25,000"，左侧为当前投票数
    m_pair = re.search(r"(\d[\d,]{1,7})\s*/\s*(\d[\d,]{2,7})", norm)
    if m_pair:
        val = int(m_pair.group(1).replace(",", ""))
        if 0 <= val <= 500000:
            return val
    # 剔除明显属于“あとX週”的小数字，优先取 >= 100 的票数
    cleaned = re.sub(r"(?:あと|残り)\s*\d+\s*[週周]?", " ", norm)
    nums = [int(tok.replace(",", "")) for tok in re.findall(r"\d[\d,]*", cleaned)]
    plausible = [v for v in nums if 100 <= v <= 500000]
    if plausible:
        return plausible[0]
    return None


def compute_frame_diff(prev_thumb: Optional[np.ndarray], rgb_arr: np.ndarray) -> Tuple[float, np.ndarray]:
    """计算 64×64 灰度缩略图帧差，用于自动盯屏去重省电。"""
    if CV2_AVAILABLE:
        small = cv2.resize(rgb_arr, (64, 64), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    else:
        step_y = max(1, rgb_arr.shape[0] // 64)
        step_x = max(1, rgb_arr.shape[1] // 64)
        small = rgb_arr[::step_y, ::step_x, :]
        gray = small.mean(axis=2).astype(np.float32)
    if prev_thumb is None or prev_thumb.shape != gray.shape:
        return 999.0, gray
    diff = float(np.mean(np.abs(gray - prev_thumb)))
    return diff, gray


# ---------------------------------------------------------------------- 官方 935 卡名模糊匹配器
class CardNameMatcher:
    """基于官方 gakumas-data 全量技能卡名，将 OCR 识别出的日文片断匹配回精确 card_id。"""

    def __init__(self, catalog: Optional[GameCatalog] = None) -> None:
        self.catalog = catalog or get_catalog()
        # (norm_name, card_id, plan, upgraded)
        self._entries: List[Tuple[str, int, str, bool]] = []
        for cid, spec in self.catalog.cards.items():
            if spec.category == "trouble":
                continue
            base_norm = normalize_jp_text(spec.name)
            if not base_norm:
                continue
            self._entries.append((base_norm, cid, spec.plan, spec.upgraded))

    def match_text(
        self,
        ocr_text: str,
        plan: str = "anomaly",
        min_score: float = 0.56,
    ) -> Optional[Tuple[int, float]]:
        """把单张技能卡区域的 OCR 文本匹配到最可信的官方 (card_id, score)。"""
        raw_norm = normalize_jp_text(ocr_text)
        if len(raw_norm) < 2:
            return None

        has_plus = "+" in raw_norm
        query_clean = raw_norm.replace("+", "")
        # 按行切分，技能卡标题通常是较短的日文行
        lines = [normalize_jp_text(ln).replace("+", "") for ln in re.split(r"[\n|｜/]+", ocr_text) if ln.strip()]
        candidates_q = [q for q in lines if len(q) >= 2]
        if query_clean and query_clean not in candidates_q:
            candidates_q.append(query_clean)

        best_cid: Optional[int] = None
        best_score: float = 0.0

        for norm_name, cid, card_plan, is_up in self._entries:
            if card_plan not in ("free", plan):
                continue
            name_clean = norm_name.replace("+", "")
            if len(name_clean) < 2:
                continue
            # 强化符号 (+) 一致性加权
            up_bonus = 0.04 if (is_up == has_plus) else -0.04

            local_best = 0.0
            for q in candidates_q:
                if name_clean == q:
                    local_best = 1.0
                    break
                if len(name_clean) >= 3 and name_clean in q:
                    local_best = max(local_best, 0.94)
                elif len(q) >= 3 and q in name_clean:
                    local_best = max(local_best, 0.78 * (len(q) / len(name_clean)))
                else:
                    # 长度差距过大时跳过耗时比对
                    if abs(len(q) - len(name_clean)) > max(8, len(name_clean) * 2):
                        continue
                    ratio = difflib.SequenceMatcher(None, q, name_clean).ratio()
                    if ratio > local_best:
                        local_best = ratio

            total = local_best + up_bonus
            if total > best_score:
                best_score = total
                best_cid = cid

        if best_cid is not None and best_score >= min_score:
            return best_cid, min(1.0, best_score)
        return None


# ---------------------------------------------------------------------- 纯 ONNX Runtime YOLO 检测器
class YoloProduceDetector:
    """运行本地外部 YOLO Produce ONNX 检测模型（纯 onnxruntime + cv2，零 PyTorch 依赖）。"""

    def __init__(self, onnx_path: str, meta_path: Optional[str] = None, conf_thresh: float = 0.35) -> None:
        if not ORT_AVAILABLE:
            raise ImportError("缺少 onnxruntime")
        if not CV2_AVAILABLE:
            raise ImportError("缺少 opencv-python (cv2)")
        if not os.path.isfile(onnx_path):
            raise FileNotFoundError(f"未找到 YOLO 模型: {onnx_path}")

        self.onnx_path = onnx_path
        self.conf_thresh = float(conf_thresh)
        self.imgsz = 640
        self.names: Dict[int, str] = dict(DEFAULT_YOLO_CLASS_NAMES)
        self._load_meta(meta_path)

        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def _load_meta(self, meta_path: Optional[str]) -> None:
        if meta_path is None:
            cand = os.path.splitext(self.onnx_path)[0] + "_meta.json"
            if os.path.isfile(cand):
                meta_path = cand
        if not meta_path or not os.path.isfile(meta_path):
            return
        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            raw_names = meta.get("names")
            if isinstance(raw_names, str):
                parsed = ast.literal_eval(raw_names)
                if isinstance(parsed, dict):
                    self.names = {int(k): str(v) for k, v in parsed.items()}
            elif isinstance(raw_names, dict):
                self.names = {int(k): str(v) for k, v in raw_names.items()}
            raw_imgsz = meta.get("imgsz")
            if isinstance(raw_imgsz, str):
                parsed_sz = ast.literal_eval(raw_imgsz)
                if isinstance(parsed_sz, (list, tuple)) and parsed_sz:
                    self.imgsz = int(parsed_sz[0])
            elif isinstance(raw_imgsz, (list, tuple)) and raw_imgsz:
                self.imgsz = int(raw_imgsz[0])
        except Exception:
            pass

    def detect(self, rgb_arr: np.ndarray) -> List[Detection]:
        """输入 RGB ndarray (H, W, 3)，返回原图坐标系下的 Detection 列表。"""
        h0, w0 = rgb_arr.shape[:2]
        if h0 <= 0 or w0 <= 0:
            return []

        size = self.imgsz
        scale = min(float(size) / float(w0), float(size) / float(h0))
        new_w = max(1, int(round(w0 * scale)))
        new_h = max(1, int(round(h0 * scale)))
        pad_x = (size - new_w) // 2
        pad_y = (size - new_h) // 2

        resized = cv2.resize(rgb_arr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

        blob = canvas.astype(np.float32) * (1.0 / 255.0)
        blob = np.transpose(blob, (2, 0, 1))[None, :, :, :]  # (1, 3, S, S)

        raw_out = self.session.run(None, {self.input_name: blob})[0]
        # 兼容 end2end (1, N, 6): [x1, y1, x2, y2, score, class_id]
        preds = raw_out[0] if raw_out.ndim == 3 else raw_out
        if preds.ndim != 2 or preds.shape[1] < 6:
            return []

        dets: List[Detection] = []
        for row in preds:
            conf = float(row[4])
            if conf < self.conf_thresh:
                continue
            x1 = int(round((float(row[0]) - pad_x) / scale))
            y1 = int(round((float(row[1]) - pad_y) / scale))
            x2 = int(round((float(row[2]) - pad_x) / scale))
            y2 = int(round((float(row[3]) - pad_y) / scale))
            x1 = max(0, min(w0 - 1, x1))
            y1 = max(0, min(h0 - 1, y1))
            x2 = max(x1 + 1, min(w0, x2))
            y2 = max(y1 + 1, min(h0, y2))
            cls_id = int(round(float(row[5])))
            dets.append(
                Detection(
                    class_id=cls_id,
                    label=self.names.get(cls_id, f"cls_{cls_id}"),
                    conf=conf,
                    box=(x1, y1, x2, y2),
                )
            )
        dets.sort(key=lambda d: d.conf, reverse=True)
        return dets


def discover_yolo_producer_onnx(project_root: Optional[str] = None) -> Optional[str]:
    """自动查找本地 models/producer.onnx（外部可选检测模型，不在仓库中分发）。"""
    root = project_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cand = os.path.join(root, "models", "producer.onnx")
    return cand if os.path.isfile(cand) else None


# ---------------------------------------------------------------------- 智能全自动读屏核心引擎
class SmartScreenAnalyzer:
    """结合 YOLO UI 定位 + RapidOCR + 官方 935 卡名模糊匹配的全自动读屏引擎。"""

    def __init__(
        self,
        catalog: Optional[GameCatalog] = None,
        yolo_onnx_path: Optional[str] = None,
    ) -> None:
        self.catalog = catalog or get_catalog()
        self.card_matcher = CardNameMatcher(self.catalog)
        self._ocr: Optional[Any] = None
        self._ocr_err: Optional[str] = None
        self._yolo: Optional[YoloProduceDetector] = None
        self._yolo_err: Optional[str] = None
        self._prev_thumb: Optional[np.ndarray] = None

        resolved_yolo = yolo_onnx_path or discover_yolo_producer_onnx()
        if resolved_yolo:
            self.load_yolo(resolved_yolo)

    @property
    def yolo_available(self) -> bool:
        return self._yolo is not None

    @property
    def ocr_available(self) -> bool:
        return OCR_AVAILABLE and self._ocr_err is None

    def load_yolo(self, onnx_path: str) -> Tuple[bool, str]:
        try:
            self._yolo = YoloProduceDetector(onnx_path)
            self._yolo_err = None
            return True, f"YOLO 视觉定位已启用 ({os.path.basename(onnx_path)})"
        except Exception as exc:
            self._yolo = None
            self._yolo_err = str(exc)
            return False, f"YOLO 加载失败（回退纯 OCR）: {exc}"

    def reset_debounce(self) -> None:
        self._prev_thumb = None

    def _get_ocr(self) -> Optional[Any]:
        if not OCR_AVAILABLE:
            return None
        if self._ocr is None and self._ocr_err is None:
            try:
                self._ocr = RapidOCR()
            except Exception as exc:
                self._ocr_err = str(exc)
                return None
        return self._ocr

    def _ocr_box(self, rgb_arr: np.ndarray, box: Tuple[int, int, int, int], pad: int = 6) -> str:
        ocr = self._get_ocr()
        if ocr is None:
            return ""
        h, w = rgb_arr.shape[:2]
        x1 = max(0, box[0] - pad)
        y1 = max(0, box[1] - pad)
        x2 = min(w, box[2] + pad)
        y2 = min(h, box[3] + pad)
        if x2 - x1 < 6 or y2 - y1 < 6:
            return ""
        crop = rgb_arr[y1:y2, x1:x2]
        # 既保证小数字清晰，又限制过大裁剪框加速 4~5 倍
        if CV2_AVAILABLE:
            ch, cw = crop.shape[:2]
            max_dim = max(ch, cw)
            if min(ch, cw) < 42:
                crop = cv2.resize(crop, None, fx=1.4, fy=1.4, interpolation=cv2.INTER_CUBIC)
            elif max_dim > 360:
                scale = 360.0 / float(max_dim)
                crop = cv2.resize(
                    crop,
                    (max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
        res, _ = ocr(crop)
        if not res:
            return ""
        return "\n".join(str(item[1]).strip() for item in res if len(item) >= 2 and item[1]).strip()

    def _ocr_full_lines(self, rgb_arr: np.ndarray) -> List[Tuple[Tuple[int, int, int, int], str]]:
        """对整帧运行一次 RapidOCR，返回 [((x1,y1,x2,y2), text), ...]。"""
        ocr = self._get_ocr()
        if ocr is None:
            return []
        res, _ = ocr(rgb_arr)
        if not res:
            return []
        out: List[Tuple[Tuple[int, int, int, int], str]] = []
        for item in res:
            if len(item) < 2 or not item[1]:
                continue
            poly = item[0]
            xs = [int(round(p[0])) for p in poly]
            ys = [int(round(p[1])) for p in poly]
            out.append(((min(xs), min(ys), max(xs), max(ys)), str(item[1]).strip()))
        return out

    def analyze_window(
        self,
        hwnd: int,
        *,
        plan: str = "anomaly",
        current_week: int = 1,
        force: bool = False,
        diff_threshold: float = 1.6,
    ) -> VisionReading:
        """只读抓取目标窗口并执行完整视觉解析。"""
        img, status = capture_window_client(hwnd)
        if img is None:
            return VisionReading(
                ok=False,
                changed=False,
                yolo_active=self.yolo_available,
                ocr_active=self.ocr_available,
                summary=status,
            )
        rgb_arr = np.array(img)
        return self.analyze_rgb(
            rgb_arr,
            plan=plan,
            current_week=current_week,
            force=force,
            diff_threshold=diff_threshold,
        )

    def analyze_rgb(
        self,
        rgb_arr: np.ndarray,
        *,
        plan: str = "anomaly",
        current_week: int = 1,
        force: bool = False,
        diff_threshold: float = 1.6,
    ) -> VisionReading:
        """对任意 RGB 画面执行：帧差防抖 → YOLO 定位 → 精准局部 OCR → 场景/SP/3选1卡识别。"""
        t0 = time.perf_counter()
        diff, thumb = compute_frame_diff(self._prev_thumb, rgb_arr)
        if (not force) and diff < diff_threshold:
            return VisionReading(
                ok=True,
                changed=False,
                yolo_active=self.yolo_available,
                ocr_active=self.ocr_available,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                summary="画面无变化（已省电跳过）",
            )
        self._prev_thumb = thumb

        if self._yolo is not None:
            return self._analyze_with_yolo(rgb_arr, plan=plan, current_week=current_week, t0=t0)
        return self._analyze_ocr_only(rgb_arr, plan=plan, current_week=current_week, t0=t0)

    # ------------------------------------------------------------------ 路径 A: YOLO + 局部精准 OCR
    def _analyze_with_yolo(
        self,
        rgb_arr: np.ndarray,
        *,
        plan: str,
        current_week: int,
        t0: float,
    ) -> VisionReading:
        assert self._yolo is not None
        h, w = rgb_arr.shape[:2]
        dets = self._yolo.detect(rgb_arr)
        by_lbl: Dict[str, List[Detection]] = {}
        for d in dets:
            by_lbl.setdefault(d.label, []).append(d)

        # 1) 战斗/打牌画面检测：避免在打牌动画中误改外层状态
        if (
            any(d.conf >= 0.45 for d in by_lbl.get("Producer Challenge: Training: Score", []))
            or any(d.conf >= 0.45 for d in by_lbl.get("Producer Challenge: Training: Remaining Rounds", []))
        ):
            return VisionReading(
                ok=True,
                changed=True,
                scene="IN_BATTLE",
                yolo_active=True,
                ocr_active=self.ocr_available,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                detection_count=len(dets),
                summary="检测到正在打牌/试镜中，已自动暂停覆写外层数值。",
            )

        raw: Dict[str, str] = {}
        stamina: Optional[int] = None
        max_stamina: Optional[int] = None
        p_points: Optional[int] = None
        week: Optional[int] = None
        rem_weeks: Optional[int] = None
        votes: Optional[int] = None

        # 2) HUD 基础数值（直接读取 YOLO 给出的精准框，不依赖固定分辨率！）
        if by_lbl.get("Producer Challenge: Stamina"):
            box = by_lbl["Producer Challenge: Stamina"][0].box
            txt = self._ocr_box(rgb_arr, box, pad=8)
            raw["stamina"] = txt
            stamina, max_stamina = parse_stamina_text(txt)

        if by_lbl.get("Producer Challenge: P Point"):
            box = by_lbl["Producer Challenge: P Point"][0].box
            txt = self._ocr_box(rgb_arr, box, pad=8)
            raw["p_points"] = txt
            p_points = parse_int_in_range(txt, 0, 9999)

        if by_lbl.get("Producer Challenge: Progress"):
            box = by_lbl["Producer Challenge: Progress"][0].box
            txt = self._ocr_box(rgb_arr, box, pad=10)
            raw["progress"] = txt
            week, rem_weeks = parse_week_from_text(txt, current_week=current_week, allow_bare_int=True)

        if by_lbl.get("Producer Challenge: Target"):
            box = by_lbl["Producer Challenge: Target"][0].box
            txt = self._ocr_box(rgb_arr, box, pad=10)
            raw["target"] = txt
            votes = parse_votes_from_text(txt)
            # 若目标框中也包含 "あとX週" 而进度框未识别，补充解析周数
            if week is None:
                week, rem_weeks = parse_week_from_text(txt, current_week=current_week)

        # 3) Vo / Da / Vi 三维与局内 % 加成同步识别
        attr_vals: List[Optional[int]] = [None, None, None]
        attr_bonuses: List[Optional[float]] = [None, None, None]
        attr_hud_boxes: List[Optional[Detection]] = [None, None, None]
        for idx, lbl in enumerate(("Vocal", "Dance", "Visual")):
            cands = by_lbl.get(lbl, [])
            best_val: Optional[int] = None
            best_bonus: Optional[float] = None
            best_det: Optional[Detection] = None
            for d in cands:
                # YOLO 的 Vocal/Dance/Visual 框本身已完整包含「当前值 + /2600 + XX.X%」三行
                txt = self._ocr_box(rgb_arr, d.box, pad=8)
                val = parse_stat_value_from_text(txt)
                if val is not None:
                    raw[lbl.lower()] = txt
                    best_val = val
                    best_bonus = parse_bonus_pct_from_text(txt)
                    best_det = d
                    break
            attr_vals[idx] = best_val
            attr_bonuses[idx] = best_bonus
            attr_hud_boxes[idx] = best_det
        params = (
            (attr_vals[0], attr_vals[1], attr_vals[2])
            if (attr_vals[0] is not None and attr_vals[1] is not None and attr_vals[2] is not None)
            else None
        )
        param_bonuses = (
            (attr_bonuses[0], attr_bonuses[1], attr_bonuses[2])
            if (attr_bonuses[0] is not None and attr_bonuses[1] is not None and attr_bonuses[2] is not None)
            else None
        )

        # 4) 识别弹窗标题与场景类型
        modal_text = ""
        if by_lbl.get("Universal Modal Header"):
            modal_text = self._ocr_box(rgb_arr, by_lbl["Universal Modal Header"][0].box, pad=8)
            raw["modal"] = modal_text

        card_dets = (
            by_lbl.get("Skill Card: Active", [])
            + by_lbl.get("Skill Card: Mental", [])
        )
        card_dets = [d for d in card_dets if d.conf >= 0.38]
        card_dets.sort(key=lambda d: d.cx)

        action_dets = by_lbl.get("Producer Challenge: Action", []) + by_lbl.get("Producer Challenge: Vacation", [])
        bonus_dets = by_lbl.get("Producer Challenge: Bonus Indicator", [])

        # 判断当前场景 Phase
        scene = "UNKNOWN"
        draft_card_ids: List[int] = []
        draft_card_names: List[str] = []
        sp_flags: Optional[Tuple[bool, bool, bool]] = None
        visible_options: List[str] = []

        if any(k in modal_text for k in ("特別指導", "特訓", "カスタマイズ")):
            scene = "SPECIAL_GUIDANCE"
        elif any(k in modal_text for k in ("相談", "ショップ")):
            scene = "SHOP_MENU"
        elif any(k in modal_text for k in ("営業",)):
            scene = "WORK_CHOICE"
        elif any(k in modal_text for k in ("オーディション", "試験")):
            scene = "AUDITION_TIER"
        elif 2 <= len(card_dets) <= 4 and (
            any(k in modal_text for k in ("スキルカード", "獲得", "受け取", "選択", "選")) or not action_dets
        ):
            # 3 选 1 技能卡界面：逐卡 OCR 标题并模糊匹配官方 935 卡池！
            scene = "CARD_DRAFT"
            seen_ids = set()
            for i, cd in enumerate(card_dets[:4]):
                # 稍微扩展下沿，避免卡名在卡图下方
                cbox = (
                    cd.box[0],
                    max(0, cd.box[1] - int(cd.height * 0.12)),
                    cd.box[2],
                    min(h, cd.box[3] + int(cd.height * 0.35)),
                )
                ctxt = self._ocr_box(rgb_arr, cbox, pad=6)
                raw[f"card_{i+1}"] = ctxt
                matched = self.card_matcher.match_text(ctxt, plan=plan)
                if matched is not None:
                    cid, _score = matched
                    if cid not in seen_ids:
                        seen_ids.add(cid)
                        draft_card_ids.append(cid)
                        draft_card_names.append(self.catalog.cards[cid].name)
        elif action_dets or (params is not None and stamina is not None):
            scene = "WEEK_ACTION"
            # 1) 直接扫描屏幕上真实出现的行动按钮（包含 营业 / 外出 / 商谈 / 特别指导 / 自主课 / 休息）
            seen_opts: List[str] = []
            # 行动区属性图标（排除已用于顶部/属性栏读数的 HUD 框）
            action_attr_anchors: List[Tuple[int, Detection]] = []
            for idx, lbl in enumerate(("Vocal", "Dance", "Visual")):
                for d in by_lbl.get(lbl, []):
                    if attr_hud_boxes[idx] is not None and d is attr_hud_boxes[idx]:
                        continue
                    action_attr_anchors.append((idx, d))

            # 先解析每个 Producer Challenge: Action 按钮（按从左到右）
            act_boxes = sorted(by_lbl.get("Producer Challenge: Action", []), key=lambda d: d.cx)
            lesson_btn_boxes: Dict[int, Tuple[Detection, str]] = {}
            for bi, ad in enumerate(act_boxes):
                opt_key: Optional[str] = None
                atxt = ""
                # 优先检查按钮框内/极近处是否有 Vocal/Dance/Visual 图标
                for idx, icon in action_attr_anchors:
                    if (
                        ad.box[0] - 20 <= icon.cx <= ad.box[2] + 20
                        and ad.box[1] - 25 <= icon.cy <= ad.box[3] + 25
                    ):
                        opt_key = ("lesson_vo", "lesson_da", "lesson_vi")[idx]
                        break
                # 优先 OCR 按钮底部文字条（更干净地识别 営業/特別指導/相談/おでかけ/差し入れ/Vo/Da/Vi）
                if opt_key is None:
                    bot_box = (
                        max(0, ad.box[0] - 4),
                        ad.box[1] + int(ad.height * 0.65),
                        min(w, ad.box[2] + 4),
                        min(h, ad.box[3] + 6),
                    )
                    atxt = self._ocr_box(rgb_arr, bot_box, pad=4)
                    opt_key = classify_week_action_text(atxt)
                    if opt_key is None:
                        full_atxt = self._ocr_box(rgb_arr, ad.box, pad=6)
                        atxt = (atxt + "\n" + full_atxt).strip()
                        opt_key = classify_week_action_text(full_atxt)
                    raw[f"act_{bi+1}"] = atxt
                # 若文字仍模糊，按按钮独特配色精准归类（营业/外出/差入れ/商谈/Vo/Da/Vi）
                if opt_key is None:
                    opt_key = _classify_action_by_button_color(rgb_arr, ad.box)
                if opt_key and opt_key not in seen_opts:
                    seen_opts.append(opt_key)
                if opt_key in ("lesson_vo", "lesson_da", "lesson_vi"):
                    l_idx = ("lesson_vo", "lesson_da", "lesson_vi").index(opt_key)
                    lesson_btn_boxes[l_idx] = (ad, atxt)

            # 休む (Vacation) 按钮
            if by_lbl.get("Producer Challenge: Vacation"):
                if "rest" not in seen_opts:
                    seen_opts.append("rest")

            visible_options = seen_opts

            # 2) 自动识别 Vo / Da / Vi 的 SP 标记（三重证据：按钮左上角 SP 紫青徽章 + 体力差值 + YOLO Bonus Indicator）
            sp_list = [False, False, False]
            # 证据 A：直接检测每个自主课按钮左上角的 SP 紫青徽章
            for l_idx, (ad, atxt) in lesson_btn_boxes.items():
                if "sp" in atxt.lower() or _has_sp_badge_on_button(rgb_arr, ad.box):
                    sp_list[l_idx] = True
            # 证据 B：YOLO Bonus Indicator 邻近按钮/图标匹配
            if bonus_dets:
                for bd in bonus_dets:
                    nearest_idx: Optional[int] = None
                    nearest_dist = 1e9
                    for l_idx, (ad, _atxt) in lesson_btn_boxes.items():
                        dist = ((bd.cx - ad.cx) ** 2 + (bd.cy - ad.cy) ** 2) ** 0.5
                        if dist < nearest_dist and dist < max(w, h) * 0.22:
                            nearest_dist = dist
                            nearest_idx = l_idx
                    if nearest_idx is not None:
                        sp_list[nearest_idx] = True
            sp_flags = (sp_list[0], sp_list[1], sp_list[2])

        dt_ms = (time.perf_counter() - t0) * 1000.0
        summary = self._format_summary(
            scene=scene,
            week=week,
            params=params,
            param_bonuses=param_bonuses,
            stamina=stamina,
            max_stamina=max_stamina,
            p_points=p_points,
            votes=votes,
            sp_flags=sp_flags,
            visible_options=visible_options,
            draft_card_names=draft_card_names,
            dt_ms=dt_ms,
            yolo=True,
        )
        return VisionReading(
            ok=True,
            changed=True,
            scene=scene,
            yolo_active=True,
            ocr_active=self.ocr_available,
            latency_ms=dt_ms,
            week=week,
            remaining_weeks=rem_weeks,
            stamina=stamina,
            max_stamina=max_stamina,
            p_points=p_points,
            params=params,
            param_bonuses=param_bonuses,
            votes=votes,
            sp_flags=sp_flags,
            visible_options=visible_options,
            draft_card_ids=draft_card_ids,
            draft_card_names=draft_card_names,
            detection_count=len(dets),
            summary=summary,
            raw_texts=raw,
        )

    # ------------------------------------------------------------------ 路径 B: 纯全画面 RapidOCR 兜底
    def _analyze_ocr_only(
        self,
        rgb_arr: np.ndarray,
        *,
        plan: str,
        current_week: int,
        t0: float,
    ) -> VisionReading:
        if not self.ocr_available:
            return VisionReading(
                ok=True,
                changed=True,
                scene="UNKNOWN",
                yolo_active=False,
                ocr_active=False,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                summary="未检测到 YOLO 或 RapidOCR，请手动校准数值。",
            )

        lines = self._ocr_full_lines(rgb_arr)
        full_text = "\n".join(txt for _, txt in lines)
        stamina, max_stamina = parse_stamina_text(full_text)
        week, rem_weeks = parse_week_from_text(full_text, current_week=current_week)
        votes = parse_votes_from_text(full_text)

        # 尝试匹配屏幕中出现的真实技能卡名（用于 3 选 1 兜底）
        draft_ids: List[int] = []
        draft_names: List[str] = []
        seen = set()
        if any(k in full_text for k in ("スキルカード", "獲得", "受け取")):
            for _, txt in lines:
                m = self.card_matcher.match_text(txt, plan=plan, min_score=0.68)
                if m is not None and m[0] not in seen:
                    seen.add(m[0])
                    draft_ids.append(m[0])
                    draft_names.append(self.catalog.cards[m[0]].name)
                    if len(draft_ids) >= 3:
                        break

        scene = "CARD_DRAFT" if len(draft_ids) >= 2 else ("WEEK_ACTION" if stamina is not None else "UNKNOWN")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        summary = self._format_summary(
            scene=scene,
            week=week,
            params=None,
            param_bonuses=None,
            stamina=stamina,
            max_stamina=max_stamina,
            p_points=None,
            votes=votes,
            sp_flags=None,
            visible_options=[],
            draft_card_names=draft_names,
            dt_ms=dt_ms,
            yolo=False,
        )
        return VisionReading(
            ok=True,
            changed=True,
            scene=scene,
            yolo_active=False,
            ocr_active=True,
            latency_ms=dt_ms,
            week=week,
            remaining_weeks=rem_weeks,
            stamina=stamina,
            max_stamina=max_stamina,
            votes=votes,
            draft_card_ids=draft_ids,
            draft_card_names=draft_names,
            summary=summary,
            raw_texts={"full": full_text[:300]},
        )

    @staticmethod
    def _format_summary(
        *,
        scene: str,
        week: Optional[int],
        params: Optional[Tuple[int, int, int]],
        param_bonuses: Optional[Tuple[float, float, float]],
        stamina: Optional[int],
        max_stamina: Optional[int],
        p_points: Optional[int],
        votes: Optional[int],
        sp_flags: Optional[Tuple[bool, bool, bool]],
        visible_options: Sequence[str],
        draft_card_names: Sequence[str],
        dt_ms: float,
        yolo: bool,
    ) -> str:
        mode = "YOLO+OCR" if yolo else "OCR"
        scene_cn = {
            "WEEK_ACTION": "周行动",
            "CARD_DRAFT": "3选1抓牌",
            "SHOP_MENU": "商谈",
            "SPECIAL_GUIDANCE": "特别指导",
            "WORK_CHOICE": "营业",
            "AUDITION_TIER": "试镜",
            "IN_BATTLE": "打牌中",
            "UNKNOWN": "识别中",
        }.get(scene, scene)
        opt_cn = {
            "lesson_vo": "Vo课",
            "lesson_da": "Da课",
            "lesson_vi": "Vi课",
            "work": "营业",
            "outing": "外出",
            "activity": "差入れ",
            "shop": "商谈",
            "guidance": "特指",
            "rest": "休息",
        }
        parts: List[str] = [f"[{mode} {dt_ms:.0f}ms · {scene_cn}]"]
        if week is not None:
            parts.append(f"W{week}")
        if params is not None:
            parts.append(f"三维 {params[0]}/{params[1]}/{params[2]}")
        if param_bonuses is not None:
            parts.append(f"加成 {param_bonuses[0]:.1f}%/{param_bonuses[1]:.1f}%/{param_bonuses[2]:.1f}%")
        if stamina is not None and max_stamina is not None:
            parts.append(f"体 {stamina}/{max_stamina}")
        if p_points is not None:
            parts.append(f"P {p_points}")
        if votes is not None:
            parts.append(f"票 {votes:,}")
        if sp_flags is not None and any(sp_flags):
            tags = [n for n, f in zip(("Vo", "Da", "Vi"), sp_flags) if f]
            parts.append("SP:" + "+".join(tags))
        if visible_options:
            parts.append("屏幕选项: " + "/".join(opt_cn.get(o, o) for o in visible_options))
        if draft_card_names:
            parts.append("候选卡: " + " / ".join(draft_card_names))
        return " | ".join(parts)

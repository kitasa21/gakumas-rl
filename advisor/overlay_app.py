"""纯只读悬浮窗 AI 军师 GUI（基于 Python 原生 tkinter，零额外 UI 依赖）。

严格只读设计：
- 置顶半透明浮窗（支持透明度滑块与随时取消置顶），停靠在游戏窗口旁即可使用；
- 通过本地 ONNX Runtime 毫秒级输出 Top-K 行动推荐、5 分位数最终评价分预测与足切り/投票数/钥匙扣预警；
- 支持一键只读抓屏（win32gui + PIL + 可选 RapidOCR）以及快速手工同步当周 SP 标记、3 选 1 抓牌、牌库增删与一键撤销；
- 绝不包含任何自动点击、模拟按键、ADB 操作或内存读写逻辑。
"""

from __future__ import annotations

import ctypes
import glob
import os
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional, Tuple

from gakumas_rl.nia_env import Phase

from .capture import (
    OCR_AVAILABLE,
    WindowInfo,
    list_candidate_windows,
)
from .inference import AdvisorOutput, LiveProduceAdvisor, ORT_AVAILABLE, QUANTILE_LABELS
from .vision import SmartScreenAnalyzer, VisionReading

# ---------------------------------------------------------------------- 深色现代主题配色
BG_MAIN = "#111622"
BG_CARD = "#1A2233"
BG_INPUT = "#0E131D"
BG_ROW = "#222C42"
BG_ROW_TOP = "#1B364F"
BG_ROW_HOVER = "#2A3A57"
BORDER_SUBTLE = "#2B364F"

FG_TEXT = "#ECF2FC"
FG_MUTED = "#8FA1BE"
ACCENT_CYAN = "#38BDF8"
ACCENT_GOLD = "#F5B942"
ACCENT_GREEN = "#34D399"
ACCENT_RED = "#F87171"
ACCENT_PURPLE = "#A78BFA"

PHASE_CN: Dict[Phase, str] = {
    Phase.WEEK_ACTION: "周主行动选择",
    Phase.WORK_CHOICE: "营业 3 选 1",
    Phase.EVENT_CHOICE: "外出 / 事件选择",
    Phase.SHOP_MENU: "商谈货架",
    Phase.SPECIAL_GUIDANCE: "NIA 特别指导",
    Phase.AUDITION_TIER: "试镜舞台档位",
    Phase.CARD_DRAFT: "技能卡 3 选 1",
    Phase.CARD_EDIT: "牌库强化 / 删改",
    Phase.DRINK_MANAGE: "饮料满格取舍",
    Phase.TERMINAL: "本局已结束",
}

RANK_COLORS: Dict[str, str] = {
    "SSS+": ACCENT_GOLD,
    "SSS": ACCENT_GOLD,
    "SS+": ACCENT_CYAN,
    "SS": ACCENT_CYAN,
    "S+": ACCENT_GREEN,
    "S": ACCENT_GREEN,
    "A+": ACCENT_PURPLE,
    "A": ACCENT_PURPLE,
}


def _tcl_safe(text: str) -> str:
    """过滤超过 BMP 范围 (> U+FFFF) 的字符，避免 Windows Tcl/Tk 抛出 TclError。"""
    return "".join(ch for ch in text if ord(ch) <= 0xFFFF)


def enable_windows_hidpi() -> float:
    """在创建 Tk 窗口前开启 Windows 原生高分屏 DPI 感知，彻底消除 125%/150%/200% 缩放模糊。"""
    if sys.platform != "win32":
        return 1.0
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
    try:
        dpi = int(ctypes.windll.user32.GetDpiForSystem())
        if dpi >= 96:
            return float(dpi) / 96.0
    except Exception:
        pass
    return 1.0


def discover_default_onnx(project_root: Optional[str] = None) -> Optional[str]:
    """自动扫描 E:\\gakumas-rl\\models 目录，优先选用最新修改的策略模型（排除 YOLO 视觉模型）。"""
    root = project_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(root, "models")
    if not os.path.isdir(models_dir):
        return None
    excluded = {"producer.onnx", "base_ui.onnx", "clip_visual.onnx"}
    candidates = [
        p
        for p in glob.glob(os.path.join(models_dir, "*.onnx"))
        if os.path.basename(p).lower() not in excluded
    ]
    if not candidates:
        return None
    # 优先选择 nia_macro*.onnx，其次按修改时间最新
    candidates.sort(
        key=lambda p: (not os.path.basename(p).lower().startswith("nia_macro"), -os.path.getmtime(p))
    )
    return candidates[0]


class AdvisorOverlayApp:
    """N.I.A MASTER 只读悬浮窗 AI 军师主应用。"""

    def __init__(
        self,
        root: tk.Tk,
        onnx_path: Optional[str] = None,
        p_idol_id: Optional[int] = None,
        alpha: float = 0.94,
    ) -> None:
        self.root = root
        self.project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.models_dir = os.path.join(self.project_root, "models")

        resolved_onnx = onnx_path or discover_default_onnx(self.project_root)
        self.advisor = LiveProduceAdvisor(
            p_idol_id=p_idol_id if p_idol_id is not None else -1,
            onnx_path=resolved_onnx,
        )
        self.analyzer = SmartScreenAnalyzer(catalog=self.advisor.catalog)
        self._watch_active = False
        self._watch_stop = threading.Event()
        self._watch_thread: Optional[threading.Thread] = None
        self._windows: List[WindowInfo] = []
        self._idol_label_to_id: Dict[str, int] = {}
        self._idol_id_to_label: Dict[int, str] = {}
        self._card_label_to_id: Dict[str, int] = {}
        self._filtered_card_labels: List[str] = []

        self._configure_window(alpha)
        self._configure_styles()
        self._build_ui()
        self._refresh_windows()
        self._refresh_card_catalog_choices()
        self.refresh_all()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------ 窗口与主题初始化
    def _configure_window(self, alpha: float) -> None:
        self._dpi_scale = enable_windows_hidpi()
        s = self._dpi_scale
        self._wrap_px = int(round(390 * s))
        win_w = int(round(440 * s))
        screen_h = self.root.winfo_screenheight() or 1080
        win_h = min(int(round(860 * s)), max(600, screen_h - 80))
        self.root.title("Gakumas NIA MASTER · 只读 AI 军师")
        self.root.geometry(f"{win_w}x{win_h}+24+24")
        self.root.minsize(int(round(400 * s)), int(round(580 * s)))
        self.root.configure(bg=BG_MAIN)
        self.topmost_var = tk.BooleanVar(value=True)
        self.alpha_var = tk.DoubleVar(value=max(0.65, min(1.0, float(alpha))))
        try:
            self.root.attributes("-topmost", True)
            self.root.attributes("-alpha", self.alpha_var.get())
        except tk.TclError:
            pass

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TCombobox", fieldbackground=BG_INPUT, background=BG_ROW, foreground=FG_TEXT)
        style.configure("TNotebook", background=BG_MAIN, borderwidth=0)
        style.configure("TNotebook.Tab", background=BG_ROW, foreground=FG_MUTED, padding=(10, 4))
        style.map(
            "TNotebook.Tab",
            background=[("selected", BG_CARD)],
            foreground=[("selected", ACCENT_CYAN)],
        )

    # ------------------------------------------------------------------ 构建全部 UI 面板
    def _build_ui(self) -> None:
        # 顶部固定工具栏
        top_bar = tk.Frame(self.root, bg="#0D111A", padx=10, pady=8)
        top_bar.pack(fill=tk.X)

        title_row = tk.Frame(top_bar, bg="#0D111A")
        title_row.pack(fill=tk.X)
        tk.Label(
            title_row,
            text="NIA MASTER AI 军师",
            bg="#0D111A",
            fg=FG_TEXT,
            font=("Microsoft YaHei UI", 11, "bold"),
        ).pack(side=tk.LEFT)
        tk.Label(
            title_row,
            text=" ◆ 纯只读 · 零点击 ",
            bg="#12322A",
            fg=ACCENT_GREEN,
            font=("Microsoft YaHei UI", 8, "bold"),
            padx=4,
            pady=1,
        ).pack(side=tk.LEFT, padx=(8, 0))

        tk.Checkbutton(
            title_row,
            text="置顶",
            variable=self.topmost_var,
            command=self._on_toggle_topmost,
            bg="#0D111A",
            fg=FG_MUTED,
            activebackground="#0D111A",
            activeforeground=FG_TEXT,
            selectcolor=BG_CARD,
            font=("Microsoft YaHei UI", 8),
            bd=0,
        ).pack(side=tk.RIGHT)

        alpha_row = tk.Frame(top_bar, bg="#0D111A")
        alpha_row.pack(fill=tk.X, pady=(4, 0))
        tk.Label(
            alpha_row,
            text="透明度:",
            bg="#0D111A",
            fg=FG_MUTED,
            font=("Microsoft YaHei UI", 8),
        ).pack(side=tk.LEFT)
        tk.Scale(
            alpha_row,
            from_=0.65,
            to=1.0,
            resolution=0.02,
            orient=tk.HORIZONTAL,
            variable=self.alpha_var,
            command=self._on_alpha_change,
            showvalue=False,
            bg="#0D111A",
            fg=FG_TEXT,
            troughcolor=BG_ROW,
            highlightthickness=0,
            length=110,
            sliderlength=12,
        ).pack(side=tk.LEFT, padx=(4, 10))

        self.env_badge_lbl = tk.Label(
            alpha_row,
            text=self._env_capability_text(),
            bg="#0D111A",
            fg=FG_MUTED,
            font=("Microsoft YaHei UI", 8),
        )
        self.env_badge_lbl.pack(side=tk.RIGHT)

        # 中部可滚动容器（适配不同屏幕 DPI）
        scroll_host = tk.Frame(self.root, bg=BG_MAIN)
        scroll_host.pack(fill=tk.BOTH, expand=True)

        self._canvas = tk.Canvas(scroll_host, bg=BG_MAIN, highlightthickness=0)
        scrollbar = tk.Scrollbar(scroll_host, orient=tk.VERTICAL, command=self._canvas.yview)
        self.body = tk.Frame(self._canvas, bg=BG_MAIN, padx=8, pady=6)
        self.body.bind(
            "<Configure>",
            lambda _e: self._canvas.configure(scrollregion=self._canvas.bbox("all")),
        )
        self._canvas_win = self._canvas.create_window((0, 0), window=self.body, anchor="nw")
        self._canvas.bind(
            "<Configure>",
            lambda e: self._canvas.itemconfigure(self._canvas_win, width=e.width),
        )
        self._canvas.configure(yscrollcommand=scrollbar.set)
        self._canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self._canvas.bind_all("<MouseWheel>", self._on_mousewheel)

        # 依次搭建 6 个业务卡片
        self._build_model_and_idol_card(self.body)
        self._build_capture_card(self.body)
        self._build_forecast_card(self.body)
        self._build_warnings_card(self.body)
        self._build_recommendations_card(self.body)
        self._build_calibration_card(self.body)
        self._build_tools_notebook(self.body)

    def _env_capability_text(self) -> str:
        ort_tag = "ONNX✓" if ORT_AVAILABLE else "ONNX✗"
        yolo_tag = "YOLO✓" if self.analyzer.yolo_available else "YOLO✗"
        ocr_tag = "OCR✓" if OCR_AVAILABLE else "OCR✗"
        return f"{ort_tag} · {yolo_tag} · {ocr_tag}"

    def _make_card(self, parent: tk.Widget, title: str) -> tk.Frame:
        outer = tk.Frame(
            parent,
            bg=BG_CARD,
            highlightbackground=BORDER_SUBTLE,
            highlightthickness=1,
            padx=8,
            pady=7,
        )
        outer.pack(fill=tk.X, pady=(0, 7))
        if title:
            tk.Label(
                outer,
                text=title,
                bg=BG_CARD,
                fg=FG_MUTED,
                font=("Microsoft YaHei UI", 8, "bold"),
            ).pack(anchor="w", pady=(0, 4))
        return outer

    def _make_btn(
        self,
        parent: tk.Widget,
        text: str,
        cmd,
        bg: str = BG_ROW,
        fg: str = FG_TEXT,
        padx: int = 8,
        pady: int = 3,
    ) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=cmd,
            bg=bg,
            fg=fg,
            activebackground=BG_ROW_HOVER,
            activeforeground=FG_TEXT,
            relief=tk.FLAT,
            bd=0,
            padx=padx,
            pady=pady,
            cursor="hand2",
            font=("Microsoft YaHei UI", 8, "bold"),
        )

    # 1. 模型与偶像选择卡
    def _build_model_and_idol_card(self, parent: tk.Widget) -> None:
        card = self._make_card(parent, "模型与培育偶像")

        row1 = tk.Frame(card, bg=BG_CARD)
        row1.pack(fill=tk.X)
        self.model_status_lbl = tk.Label(
            row1,
            text="",
            bg=BG_CARD,
            fg=ACCENT_CYAN,
            font=("Microsoft YaHei UI", 8),
            anchor="w",
        )
        self.model_status_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._make_btn(row1, "加载 .onnx", self._on_browse_onnx, bg="#203752", fg=ACCENT_CYAN).pack(
            side=tk.RIGHT
        )

        row2 = tk.Frame(card, bg=BG_CARD)
        row2.pack(fill=tk.X, pady=(6, 0))
        self._populate_idol_choices()
        self.idol_var = tk.StringVar(value=self._idol_id_to_label.get(self.advisor.state.config.p_idol_id, ""))
        self.idol_combo = ttk.Combobox(
            row2,
            textvariable=self.idol_var,
            values=list(self._idol_label_to_id.keys()),
            state="readonly",
            font=("Microsoft YaHei UI", 8),
        )
        self.idol_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self._make_btn(row2, "↻ 新开局", self._on_new_run, bg="#2B2740", fg=ACCENT_PURPLE).pack(side=tk.RIGHT)

    def _populate_idol_choices(self) -> None:
        self._idol_label_to_id.clear()
        self._idol_id_to_label.clear()
        plan_rank = {"anomaly": 0, "sense": 1, "logic": 2}
        rarity_rank = {"SSR": 0, "SR": 1, "R": 2}
        plan_cn = {"anomaly": "非凡", "sense": "感性", "logic": "理性"}
        idols = sorted(
            self.advisor.catalog.p_idols.values(),
            key=lambda p: (plan_rank.get(p.plan, 9), rarity_rank.get(p.rarity, 9), p.id),
        )
        for p in idols:
            lbl = f"[{plan_cn.get(p.plan, p.plan)}·{p.rarity}] {p.idol_name} [{p.title}] (#{p.id})"
            self._idol_label_to_id[lbl] = p.id
            self._idol_id_to_label[p.id] = lbl

    # 2. 只读窗口绑定与全自动盯屏卡
    def _build_capture_card(self, parent: tk.Widget) -> None:
        card = self._make_card(parent, "全自动只读盯屏（YOLO+OCR 实时读数 · 零模拟点击）")

        row = tk.Frame(card, bg=BG_CARD)
        row.pack(fill=tk.X)
        self.win_var = tk.StringVar(value="")
        self.win_combo = ttk.Combobox(
            row,
            textvariable=self.win_var,
            state="readonly",
            font=("Microsoft YaHei UI", 8),
        )
        self.win_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self._make_btn(row, "刷新", self._refresh_windows, padx=6).pack(side=tk.LEFT)

        row2 = tk.Frame(card, bg=BG_CARD)
        row2.pack(fill=tk.X, pady=(5, 0))
        self.watch_btn = self._make_btn(
            row2,
            "▶ 开启自动盯屏（实时读屏给建议）",
            self._on_toggle_watch,
            bg="#15473A",
            fg=ACCENT_GREEN,
            padx=10,
            pady=4,
        )
        self.watch_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        self._make_btn(
            row2,
            "抓屏一次",
            self._on_capture_screen,
            bg="#203752",
            fg=ACCENT_CYAN,
            padx=8,
            pady=4,
        ).pack(side=tk.RIGHT)

        self.capture_status_lbl = tk.Label(
            card,
            text="选中游戏/模拟器窗口后，点「开启自动盯屏」即可每秒自动识别周数、三维、体力、P点、SP 与 3选1 技能卡。",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Microsoft YaHei UI", 8),
            wraplength=self._wrap_px,
            justify=tk.LEFT,
        )
        self.capture_status_lbl.pack(anchor="w", pady=(5, 0))

    # 3. 最终评价分 5 分位数预测卡
    def _build_forecast_card(self, parent: tk.Widget) -> None:
        card = self._make_card(parent, "")

        top = tk.Frame(card, bg=BG_CARD)
        top.pack(fill=tk.X)

        left = tk.Frame(top, bg=BG_CARD)
        left.pack(side=tk.LEFT)
        tk.Label(
            left,
            text="AI 局面终局预期分（中位 50%，含过关风险）",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Microsoft YaHei UI", 8),
        ).pack(anchor="w")
        self.median_score_lbl = tk.Label(
            left,
            text="—",
            bg=BG_CARD,
            fg=FG_TEXT,
            font=("Consolas", 20, "bold"),
        )
        self.median_score_lbl.pack(anchor="w")

        right = tk.Frame(top, bg=BG_CARD)
        right.pack(side=tk.RIGHT, anchor="e")
        self.rank_badge_lbl = tk.Label(
            right,
            text="—",
            bg="#263148",
            fg=ACCENT_GOLD,
            font=("Consolas", 16, "bold"),
            padx=10,
            pady=3,
        )
        self.rank_badge_lbl.pack(anchor="e")
        self.latency_lbl = tk.Label(
            right,
            text="0.0 ms",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Consolas", 8),
        )
        self.latency_lbl.pack(anchor="e", pady=(3, 0))

        self.quantile_strip_lbl = tk.Label(
            card,
            text="",
            bg="#131926",
            fg=FG_MUTED,
            font=("Consolas", 8),
            padx=6,
            pady=4,
            anchor="w",
        )
        self.quantile_strip_lbl.pack(fill=tk.X, pady=(6, 0))

    # 4. 风险与节奏预警卡
    def _build_warnings_card(self, parent: tk.Widget) -> None:
        card = self._make_card(parent, "实时局面预警")
        self.warnings_box = tk.Frame(card, bg=BG_CARD)
        self.warnings_box.pack(fill=tk.X)

    # 5. AI Top-K 推荐动作卡
    def _build_recommendations_card(self, parent: tk.Widget) -> None:
        card = self._make_card(parent, "")

        header = tk.Frame(card, bg=BG_CARD)
        header.pack(fill=tk.X, pady=(0, 5))
        self.phase_title_lbl = tk.Label(
            header,
            text="",
            bg=BG_CARD,
            fg=ACCENT_CYAN,
            font=("Microsoft YaHei UI", 9, "bold"),
        )
        self.phase_title_lbl.pack(side=tk.LEFT)
        self.undo_btn = self._make_btn(header, "↶ 撤销上步", self._on_undo, bg="#362A24", fg=ACCENT_GOLD)
        self.undo_btn.pack(side=tk.RIGHT)

        # 周主行动阶段显示 SP 同步开关
        self.sp_frame = tk.Frame(card, bg="#141C2B", padx=6, pady=4)
        tk.Label(
            self.sp_frame,
            text="本周游戏内 SP 标记:",
            bg="#141C2B",
            fg=FG_MUTED,
            font=("Microsoft YaHei UI", 8),
        ).pack(side=tk.LEFT, padx=(0, 6))
        self.vo_sp_var = tk.BooleanVar(value=False)
        self.da_sp_var = tk.BooleanVar(value=False)
        self.vi_sp_var = tk.BooleanVar(value=False)
        for text, var, col in (
            ("Vo SP", self.vo_sp_var, "#FB7185"),
            ("Da SP", self.da_sp_var, "#60A5FA"),
            ("Vi SP", self.vi_sp_var, "#FBBF24"),
        ):
            tk.Checkbutton(
                self.sp_frame,
                text=text,
                variable=var,
                command=self._on_sp_changed,
                bg="#141C2B",
                fg=col,
                activebackground="#141C2B",
                activeforeground=col,
                selectcolor=BG_CARD,
                font=("Microsoft YaHei UI", 8, "bold"),
            ).pack(side=tk.LEFT, padx=3)

        tk.Label(
            card,
            text="点击下方任意行动项，同步你在游戏里实际执行的决策：",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Microsoft YaHei UI", 7),
        ).pack(anchor="w", pady=(2, 4))

        self.actions_box = tk.Frame(card, bg=BG_CARD)
        self.actions_box.pack(fill=tk.X)

    # 6. 数值快速校准卡
    def _build_calibration_card(self, parent: tk.Widget) -> None:
        card = self._make_card(parent, "实时面板数值校准（可随时覆写对齐实机）")

        self.cal_vars: Dict[str, tk.StringVar] = {
            "week": tk.StringVar(),
            "vo": tk.StringVar(),
            "da": tk.StringVar(),
            "vi": tk.StringVar(),
            "stamina": tk.StringVar(),
            "max_stamina": tk.StringVar(),
            "p_points": tk.StringVar(),
            "votes": tk.StringVar(),
            "rest": tk.StringVar(),
        }

        row1 = tk.Frame(card, bg=BG_CARD)
        row1.pack(fill=tk.X)
        self._add_num_field(row1, "周", "week", width=4)
        self._add_num_field(row1, "Vo", "vo", width=6)
        self._add_num_field(row1, "Da", "da", width=6)
        self._add_num_field(row1, "Vi", "vi", width=6)

        row2 = tk.Frame(card, bg=BG_CARD)
        row2.pack(fill=tk.X, pady=(5, 0))
        self._add_num_field(row2, "体力", "stamina", width=4)
        self._add_num_field(row2, "上限", "max_stamina", width=4)
        self._add_num_field(row2, "P点", "p_points", width=5)
        self._add_num_field(row2, "票数", "votes", width=7)
        self._add_num_field(row2, "休", "rest", width=3)

        btn_row = tk.Frame(card, bg=BG_CARD)
        btn_row.pack(fill=tk.X, pady=(6, 0))
        self._make_btn(btn_row, "✓ 应用数值校准", self._on_apply_calibration, bg="#203752", fg=ACCENT_CYAN).pack(
            side=tk.RIGHT
        )

    def _add_num_field(self, parent: tk.Widget, label: str, key: str, width: int) -> None:
        tk.Label(
            parent,
            text=label,
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Microsoft YaHei UI", 8),
        ).pack(side=tk.LEFT, padx=(0, 2))
        tk.Entry(
            parent,
            textvariable=self.cal_vars[key],
            width=width,
            bg=BG_INPUT,
            fg=FG_TEXT,
            insertbackground=FG_TEXT,
            relief=tk.FLAT,
            font=("Consolas", 9),
        ).pack(side=tk.LEFT, padx=(0, 6))

    # 7. 底部工具标签页（3 选 1 抓牌同步 / 牌组与饮料管理）
    def _build_tools_notebook(self, parent: tk.Widget) -> None:
        nb = ttk.Notebook(parent)
        nb.pack(fill=tk.X, pady=(0, 6))

        # Tab A: 3 选 1 抓牌同步
        tab_draft = tk.Frame(nb, bg=BG_CARD, padx=8, pady=7)
        nb.add(tab_draft, text=" 同步 3 选 1 抓牌 ")

        search_row = tk.Frame(tab_draft, bg=BG_CARD)
        search_row.pack(fill=tk.X, pady=(0, 5))
        tk.Label(
            search_row,
            text="筛选卡名/ID:",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Microsoft YaHei UI", 8),
        ).pack(side=tk.LEFT, padx=(0, 4))
        self.card_filter_var = tk.StringVar(value="")
        self.card_filter_var.trace_add("write", lambda *_: self._apply_card_filter())
        tk.Entry(
            search_row,
            textvariable=self.card_filter_var,
            bg=BG_INPUT,
            fg=FG_TEXT,
            insertbackground=FG_TEXT,
            relief=tk.FLAT,
            font=("Microsoft YaHei UI", 8),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.draft_vars: List[tk.StringVar] = [tk.StringVar() for _ in range(3)]
        self.draft_combos: List[ttk.Combobox] = []
        for idx in range(3):
            r = tk.Frame(tab_draft, bg=BG_CARD)
            r.pack(fill=tk.X, pady=2)
            tk.Label(
                r,
                text=f"候选 {idx + 1}:",
                bg=BG_CARD,
                fg=FG_MUTED,
                width=7,
                anchor="w",
                font=("Microsoft YaHei UI", 8),
            ).pack(side=tk.LEFT)
            cb = ttk.Combobox(r, textvariable=self.draft_vars[idx], state="readonly", font=("Microsoft YaHei UI", 8))
            cb.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.draft_combos.append(cb)

        self._make_btn(
            tab_draft,
            "▶ 同步这 3 张卡并计算 AI 抓牌推荐",
            self._on_sync_draft,
            bg="#1E3A5F",
            fg=ACCENT_CYAN,
        ).pack(fill=tk.X, pady=(6, 0))

        # Tab B: 牌组与饮料追踪
        tab_deck = tk.Frame(nb, bg=BG_CARD, padx=8, pady=7)
        nb.add(tab_deck, text=" 牌组与饮料同步 ")

        self.drinks_lbl = tk.Label(
            tab_deck,
            text="",
            bg=BG_CARD,
            fg=ACCENT_GOLD,
            font=("Microsoft YaHei UI", 8),
            wraplength=self._wrap_px,
            justify=tk.LEFT,
        )
        self.drinks_lbl.pack(anchor="w", pady=(0, 5))

        self.deck_listbox = tk.Listbox(
            tab_deck,
            height=7,
            bg=BG_INPUT,
            fg=FG_TEXT,
            selectbackground="#29466E",
            relief=tk.FLAT,
            font=("Microsoft YaHei UI", 8),
        )
        self.deck_listbox.pack(fill=tk.X)

        deck_ctrl = tk.Frame(tab_deck, bg=BG_CARD)
        deck_ctrl.pack(fill=tk.X, pady=(5, 0))
        self.add_card_var = tk.StringVar()
        self.add_card_combo = ttk.Combobox(
            deck_ctrl,
            textvariable=self.add_card_var,
            state="readonly",
            font=("Microsoft YaHei UI", 8),
        )
        self.add_card_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self._make_btn(deck_ctrl, "+加卡", self._on_add_card_manual, bg="#19413A", fg=ACCENT_GREEN, padx=6).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        self._make_btn(deck_ctrl, "-删选中", self._on_remove_card_manual, bg="#47232B", fg=ACCENT_RED, padx=6).pack(
            side=tk.LEFT
        )

    # ------------------------------------------------------------------ 刷新视图
    def refresh_all(self) -> None:
        s = self.advisor.state
        adv: AdvisorOutput = self.advisor.advise()

        # 模型状态
        self.model_status_lbl.configure(
            text=adv.backend_name,
            fg=ACCENT_GREEN if self.advisor.backend is not None else ACCENT_GOLD,
        )

        # 预测分数卡片
        median = adv.score_quantiles.get("50%", 0)
        self.median_score_lbl.configure(text=f"{median:,}" if median > 0 else "—")
        rank_col = RANK_COLORS.get(adv.median_rank, FG_TEXT)
        self.rank_badge_lbl.configure(text=adv.median_rank, fg=rank_col)
        self.latency_lbl.configure(text=f"推理 {adv.latency_ms:.1f} ms")
        q_text = "  |  ".join(f"{k}: {adv.score_quantiles.get(k, 0):,}" for k in QUANTILE_LABELS)
        self.quantile_strip_lbl.configure(text=q_text)

        # 预警区
        for child in self.warnings_box.winfo_children():
            child.destroy()
        for w in adv.warnings:
            col = ACCENT_GREEN if w.startswith("✓") else (ACCENT_RED if "低体力" in w or "足切り" in w else ACCENT_GOLD)
            tk.Label(
                self.warnings_box,
                text=_tcl_safe(w),
                bg=BG_CARD,
                fg=col,
                font=("Microsoft YaHei UI", 8),
                wraplength=self._wrap_px,
                justify=tk.LEFT,
                anchor="w",
            ).pack(fill=tk.X, pady=1)

        # 阶段标题与撤销按钮
        phase_cn = PHASE_CN.get(s.phase, str(s.phase))
        self.phase_title_lbl.configure(text=f"第 {s.week}/26 周 · {phase_cn}")
        self.undo_btn.configure(state=tk.NORMAL if self.advisor.can_undo() else tk.DISABLED)

        # 周主行动阶段显示 SP 同步栏
        if s.phase == Phase.WEEK_ACTION:
            sp = s.ctx.get("sp_flags", {})
            self.vo_sp_var.set(bool(sp.get("vo", False)))
            self.da_sp_var.set(bool(sp.get("da", False)))
            self.vi_sp_var.set(bool(sp.get("vi", False)))
            if not self.sp_frame.winfo_ismapped():
                self.sp_frame.pack(fill=tk.X, pady=(0, 4), before=self.actions_box)
        else:
            if self.sp_frame.winfo_ismapped():
                self.sp_frame.pack_forget()

        # 推荐动作列表
        for child in self.actions_box.winfo_children():
            child.destroy()

        if not adv.ranked_actions:
            tk.Label(
                self.actions_box,
                text="本局培育已结束，可点击上方“新开局”开启下一局。",
                bg=BG_CARD,
                fg=FG_MUTED,
                font=("Microsoft YaHei UI", 9),
                pady=8,
            ).pack(fill=tk.X)
        else:
            medals = ("①", "②", "③")
            for rank_i, act in enumerate(adv.ranked_actions[:10]):
                is_top = rank_i == 0
                row_bg = BG_ROW_TOP if is_top else BG_ROW
                row = tk.Frame(
                    self.actions_box,
                    bg=row_bg,
                    highlightbackground=ACCENT_CYAN if is_top else BORDER_SUBTLE,
                    highlightthickness=1,
                    padx=7,
                    pady=5,
                    cursor="hand2",
                )
                row.pack(fill=tk.X, pady=2)

                prefix = medals[rank_i] if rank_i < 3 else f"{rank_i + 1}."
                pct = act.prob * 100.0
                top_line = tk.Frame(row, bg=row_bg)
                top_line.pack(fill=tk.X)

                lbl_text = tk.Label(
                    top_line,
                    text=_tcl_safe(f"{prefix} {act.label}"),
                    bg=row_bg,
                    fg=FG_TEXT if is_top else "#D2DCF0",
                    font=("Microsoft YaHei UI", 9, "bold" if is_top else "normal"),
                    anchor="w",
                    cursor="hand2",
                )
                lbl_text.pack(side=tk.LEFT, fill=tk.X, expand=True)

                lbl_pct = tk.Label(
                    top_line,
                    text=f"{pct:5.1f}%",
                    bg=row_bg,
                    fg=ACCENT_GOLD if is_top else ACCENT_CYAN,
                    font=("Consolas", 9, "bold"),
                    cursor="hand2",
                )
                lbl_pct.pack(side=tk.RIGHT)

                bar_h = max(5, int(round(5 * self._dpi_scale)))
                bar = tk.Canvas(row, height=bar_h, bg="#101521", highlightthickness=0, cursor="hand2")
                bar.pack(fill=tk.X, pady=(4, 0))
                bar_w = max(2, int(round(370.0 * self._dpi_scale * min(1.0, max(0.0, act.prob)))))
                bar_color = ACCENT_GOLD if is_top else (ACCENT_CYAN if rank_i == 1 else "#5B739E")
                bar.create_rectangle(0, 0, bar_w, bar_h, fill=bar_color, outline="")

                action_idx = act.index
                for widget in (row, top_line, lbl_text, lbl_pct, bar):
                    widget.bind("<Button-1>", lambda _e, idx=action_idx: self._on_pick_action(idx))

        # 同步校准输入框
        self.cal_vars["week"].set(str(s.week))
        self.cal_vars["vo"].set(str(s.params[0]))
        self.cal_vars["da"].set(str(s.params[1]))
        self.cal_vars["vi"].set(str(s.params[2]))
        self.cal_vars["stamina"].set(str(s.stamina))
        self.cal_vars["max_stamina"].set(str(s.max_stamina))
        self.cal_vars["p_points"].set(str(s.p_points))
        self.cal_vars["votes"].set(str(s.votes))
        self.cal_vars["rest"].set(str(s.rest_remaining))

        # 同步牌组与饮料列表
        if s.drinks:
            drink_names = [self.advisor.catalog.drinks[d].name for d in s.drinks if d in self.advisor.catalog.drinks]
            self.drinks_lbl.configure(text=f"当前饮料 ({len(s.drinks)}/3): " + " / ".join(drink_names))
        else:
            self.drinks_lbl.configure(text="当前饮料 (0/3): 无")

        self.deck_listbox.delete(0, tk.END)
        for i, inst in enumerate(s.deck):
            spec = self.advisor.catalog.cards.get(inst.card_id)
            if spec is None:
                continue
            cust_tag = f" [定制×{inst.customize_count()}]" if inst.customize_count() > 0 else ""
            self.deck_listbox.insert(tk.END, f"{i + 1:02d}. [{spec.rarity}] {spec.name}{cust_tag}")

    # ------------------------------------------------------------------ 事件处理
    def _on_mousewheel(self, event) -> None:
        try:
            self._canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        except Exception:
            pass

    def _on_toggle_topmost(self) -> None:
        try:
            self.root.attributes("-topmost", bool(self.topmost_var.get()))
        except tk.TclError:
            pass

    def _on_alpha_change(self, _val: str) -> None:
        try:
            self.root.attributes("-alpha", float(self.alpha_var.get()))
        except tk.TclError:
            pass

    def _on_browse_onnx(self) -> None:
        init_dir = self.models_dir if os.path.isdir(self.models_dir) else self.project_root
        path = filedialog.askopenfilename(
            title="选择 Colab 导出的 ONNX 模型",
            initialdir=init_dir,
            filetypes=[("ONNX Model", "*.onnx"), ("All Files", "*.*")],
        )
        if not path:
            return
        ok, msg = self.advisor.load_onnx(path)
        if not ok:
            messagebox.showwarning("ONNX 加载提示", msg)
        self.refresh_all()

    def _on_new_run(self) -> None:
        lbl = self.idol_var.get()
        pid = self._idol_label_to_id.get(lbl, self.advisor.state.config.p_idol_id)
        self.advisor.new_run(p_idol_id=pid)
        self._refresh_card_catalog_choices()
        self.refresh_all()

    def _refresh_windows(self) -> None:
        self._windows = list_candidate_windows()
        labels = [w.display_label() for w in self._windows]
        self.win_combo.configure(values=labels)
        if labels:
            self.win_var.set(labels[0])
        else:
            self.win_var.set("（未检测到可用窗口）")

    def _selected_window(self) -> Optional[WindowInfo]:
        idx = self.win_combo.current()
        if idx < 0 or idx >= len(self._windows):
            return None
        return self._windows[idx]

    def _on_capture_screen(self) -> None:
        win = self._selected_window()
        if win is None:
            self.capture_status_lbl.configure(text="请先在下拉框中选择游戏/模拟器窗口。", fg=ACCENT_GOLD)
            return
        self.capture_status_lbl.configure(text="正在识别当前游戏画面...", fg=ACCENT_CYAN)
        self.root.update_idletasks()
        reading = self.analyzer.analyze_window(
            win.hwnd,
            plan=self.advisor.state.config.plan,
            current_week=self.advisor.state.week,
            force=True,
        )
        self._apply_vision_reading(reading)

    def _on_toggle_watch(self) -> None:
        if self._watch_active:
            self._stop_watch()
            return
        win = self._selected_window()
        if win is None:
            self._refresh_windows()
            win = self._selected_window()
        if win is None:
            self.capture_status_lbl.configure(text="未找到可用游戏窗口，请先打开学マス或模拟器后点「刷新」。", fg=ACCENT_GOLD)
            return
        self._watch_active = True
        self._watch_stop.clear()
        self.analyzer.reset_debounce()
        self.watch_btn.configure(text="■ 停止自动盯屏（实时监控中）", bg="#54222C", fg=ACCENT_RED)
        self.capture_status_lbl.configure(
            text=_tcl_safe(f"已开启自动盯屏：{win.title}（画面变化时自动读数并刷新 AI 建议）"),
            fg=ACCENT_GREEN,
        )
        hwnd = win.hwnd
        self._watch_thread = threading.Thread(target=self._watch_loop, args=(hwnd,), daemon=True)
        self._watch_thread.start()

    def _stop_watch(self) -> None:
        self._watch_active = False
        self._watch_stop.set()
        try:
            self.watch_btn.configure(text="▶ 开启自动盯屏（实时读屏给建议）", bg="#15473A", fg=ACCENT_GREEN)
            self.capture_status_lbl.configure(text="已暂停自动盯屏。", fg=FG_MUTED)
        except tk.TclError:
            pass

    def _watch_loop(self, hwnd: int) -> None:
        first_frame = True
        while not self._watch_stop.is_set():
            try:
                plan = self.advisor.state.config.plan
                cur_week = self.advisor.state.week
                reading = self.analyzer.analyze_window(
                    hwnd,
                    plan=plan,
                    current_week=cur_week,
                    force=first_frame,
                )
                first_frame = False
                if not self._watch_stop.is_set():
                    self.root.after(0, self._apply_vision_reading, reading)
            except Exception as exc:
                err_r = VisionReading(ok=False, changed=False, summary=f"自动盯屏异常: {exc}")
                if not self._watch_stop.is_set():
                    self.root.after(0, self._apply_vision_reading, err_r)
            self._watch_stop.wait(0.95)

    def _apply_vision_reading(self, reading: VisionReading) -> None:
        if not reading.ok:
            self.capture_status_lbl.configure(text=_tcl_safe(reading.summary), fg=ACCENT_RED)
            return
        if not reading.changed:
            return
        color = ACCENT_GREEN if reading.scene not in ("UNKNOWN", "IN_BATTLE") else ACCENT_GOLD
        self.capture_status_lbl.configure(text=_tcl_safe(reading.summary), fg=color)
        if self.advisor.sync_from_vision(reading):
            self.refresh_all()

    def _on_close(self) -> None:
        self._watch_active = False
        self._watch_stop.set()
        self.root.destroy()

    def _on_sp_changed(self) -> None:
        self.advisor.sync_week_sp_flags(
            vo_sp=bool(self.vo_sp_var.get()),
            da_sp=bool(self.da_sp_var.get()),
            vi_sp=bool(self.vi_sp_var.get()),
        )
        self.refresh_all()

    def _on_pick_action(self, action_idx: int) -> None:
        self.advisor.apply_action(action_idx)
        self.refresh_all()

    def _on_undo(self) -> None:
        if self.advisor.undo():
            self.refresh_all()

    def _on_apply_calibration(self) -> None:
        def _parse_int(key: str) -> Optional[int]:
            raw = self.cal_vars[key].get().strip().replace(",", "")
            if not raw:
                return None
            return int(raw)

        try:
            week = _parse_int("week")
            vo = _parse_int("vo")
            da = _parse_int("da")
            vi = _parse_int("vi")
            stamina = _parse_int("stamina")
            max_stamina = _parse_int("max_stamina")
            p_points = _parse_int("p_points")
            votes = _parse_int("votes")
            rest = _parse_int("rest")
        except ValueError:
            messagebox.showwarning("输入格式错误", "请确保所有数值校准框填写的都是整数。")
            return

        params = (vo, da, vi) if (vo is not None and da is not None and vi is not None) else None
        self.advisor.sync_numbers(
            week=week,
            params=params,
            stamina=stamina,
            max_stamina=max_stamina,
            p_points=p_points,
            votes=votes,
            rest_remaining=rest,
        )
        self.refresh_all()

    def _refresh_card_catalog_choices(self) -> None:
        plan = self.advisor.state.config.plan
        pool_ids = self.advisor.catalog.draft_pool_for_plan(plan, max_plv=65)
        rarity_order = {"SSR": 0, "SR": 1, "R": 2, "N": 3}
        specs = [self.advisor.catalog.cards[cid] for cid in pool_ids if cid in self.advisor.catalog.cards]
        specs.sort(key=lambda c: (rarity_order.get(c.rarity, 9), c.id))
        self._card_label_to_id.clear()
        for sp in specs:
            lbl = f"[{sp.rarity}] {sp.name} (#{sp.id})"
            self._card_label_to_id[lbl] = sp.id
        self._apply_card_filter()

    def _apply_card_filter(self) -> None:
        kw = self.card_filter_var.get().strip().lower()
        all_labels = list(self._card_label_to_id.keys())
        if kw:
            filtered = [lbl for lbl in all_labels if kw in lbl.lower()]
        else:
            filtered = all_labels
        self._filtered_card_labels = filtered
        for cb in self.draft_combos:
            cb.configure(values=filtered)
        self.add_card_combo.configure(values=filtered)
        if filtered:
            if not self.add_card_var.get():
                self.add_card_var.set(filtered[0])
            for i, var in enumerate(self.draft_vars):
                if not var.get() and i < len(filtered):
                    var.set(filtered[i])

    def _on_sync_draft(self) -> None:
        cids: List[int] = []
        for var in self.draft_vars:
            cid = self._card_label_to_id.get(var.get())
            if cid is not None:
                cids.append(cid)
        if not cids:
            messagebox.showinfo("提示", "请先选择至少 1 张游戏内出现的候选技能卡。")
            return
        self.advisor.sync_draft_candidates(cids)
        self.refresh_all()

    def _on_add_card_manual(self) -> None:
        cid = self._card_label_to_id.get(self.add_card_var.get())
        if cid is not None:
            self.advisor.add_card_manual(cid)
            self.refresh_all()

    def _on_remove_card_manual(self) -> None:
        sel = self.deck_listbox.curselection()
        if not sel:
            return
        self.advisor.remove_card_manual(int(sel[0]))
        self.refresh_all()


def run_overlay(
    onnx_path: Optional[str] = None,
    p_idol_id: Optional[int] = None,
    alpha: float = 0.94,
) -> None:
    enable_windows_hidpi()
    root = tk.Tk()
    AdvisorOverlayApp(root, onnx_path=onnx_path, p_idol_id=p_idol_id, alpha=alpha)
    root.mainloop()

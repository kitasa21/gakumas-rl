"""MaaFramework / MFAAvalonia 纯只读 AI 军师 CustomAction 后端。

严格只读保证：
- 仅调用 `context.tasker.controller.post_screencap()` 读取画面，绝不调用任何 click / swipe / key 输入接口；
- 复用 E:\\gakumas-rl\\advisor 的 SmartScreenAnalyzer (YOLO + RapidOCR + 官方 935 卡池模糊匹配) 与
  LiveProduceAdvisor (本地 CPU ONNX 毫秒级推理)；
- 通过 MFAAvalonia 原生 `focus` 通道把带配色的实时建议、5 分位数预测与风险预警推送到 MFAAvalonia 右侧日志栏。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from advisor.inference import AdvisorOutput, LiveProduceAdvisor
from advisor.overlay_app import discover_default_onnx
from advisor.vision import SmartScreenAnalyzer, VisionReading, discover_yolo_producer_onnx
from gakumas_rl.nia_env import Phase

PHASE_CN: Dict[Phase, str] = {
    Phase.WEEK_ACTION: "周主行动",
    Phase.WORK_CHOICE: "营业 3 选 1",
    Phase.EVENT_CHOICE: "外出 / 事件",
    Phase.SHOP_MENU: "商谈货架",
    Phase.SPECIAL_GUIDANCE: "NIA 特别指导",
    Phase.AUDITION_TIER: "试镜舞台档位",
    Phase.CARD_DRAFT: "技能卡 3 选 1",
    Phase.CARD_EDIT: "牌库删改",
    Phase.DRINK_MANAGE: "饮料取舍",
    Phase.TERMINAL: "终局",
}


def resolve_project_root() -> str:
    env_root = os.environ.get("GAKUMAS_RL_ROOT", "").strip()
    if env_root and os.path.isdir(os.path.join(env_root, "advisor")):
        return env_root
    # 兼容 mfa/agent/ 或 mfa_dist/agent/ 两级目录
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (
        os.path.dirname(os.path.dirname(here)),
        os.path.dirname(os.path.dirname(os.path.dirname(here))),
        r"E:\gakumas-rl",
    ):
        if os.path.isdir(os.path.join(cand, "advisor")):
            return cand
    return os.path.dirname(os.path.dirname(here))


def _emit_mfa_log(context: Context, message: str) -> None:
    """使用 MaaFramework 原生 focus 通道向 MFAAvalonia 日志区推送富文本（零点击 DoNothing）。"""
    try:
        context.run_action(
            "AdvisorEmitLog",
            box=(0, 0, 0, 0),
            reco_detail="",
            pipeline_override={
                "AdvisorEmitLog": {
                    "action": "DoNothing",
                    "focus": {
                        "Node.Action.Succeeded": message,
                    },
                }
            },
        )
    except Exception:
        print(message, flush=True)


def _read_cfg_node_param(context: Context, node_name: str, key: str, default: Any) -> Any:
    """从 MaaFramework v5 节点的 attach 字段（优先）或 action.param.custom_action_param 读取配置。"""
    try:
        data = context.get_node_data(node_name)
        if isinstance(data, dict):
            attach = data.get("attach")
            if isinstance(attach, dict) and key in attach:
                return attach[key]
            act = data.get("action")
            if isinstance(act, dict):
                cap = (act.get("param") or {}).get("custom_action_param")
                if isinstance(cap, dict) and key in cap:
                    return cap[key]
            cap_top = data.get("custom_action_param")
            if isinstance(cap_top, dict) and key in cap_top:
                return cap_top[key]
    except Exception:
        pass
    return default


def _parse_bonus(val: Any, default: float) -> float:
    try:
        v = float(str(val).strip().rstrip("%"))
        return max(0.0, min(200.0, v))
    except (TypeError, ValueError):
        return default


def _pick_p_idol_for(advisor: LiveProduceAdvisor, idol_id: int, plan: str) -> int:
    """按选定角色 (idol_id 1..14) + 流派 (anomaly/sense/logic) 精确挑选官方 SSR P 偶像卡 ID。"""
    # 1) 精确匹配：同角色 + 同流派 + SSR
    for pid, spec in advisor.catalog.p_idols.items():
        if spec.idol_id == idol_id and spec.plan == plan and spec.rarity == "SSR":
            return pid
    # 2) 同角色 + 同流派（任意稀有度）
    for pid, spec in advisor.catalog.p_idols.items():
        if spec.idol_id == idol_id and spec.plan == plan:
            return pid
    # 3) 同角色任意 SSR（若该角色暂无对应流派卡）
    for pid, spec in advisor.catalog.p_idols.items():
        if spec.idol_id == idol_id and spec.rarity == "SSR":
            return pid
    # 4) 兜底：同流派首个 SSR
    for pid, spec in advisor.catalog.p_idols.items():
        if spec.plan == plan and spec.rarity == "SSR":
            return pid
    return advisor.state.config.p_idol_id


def _format_param_order_cn(order: Tuple[int, int, int], balance: str) -> str:
    """将 (Vo_rank, Da_rank, Vi_rank) 格式化为如 'Vo(主) > Da(次) > Vi(副) [偏科]'。"""
    names = ("Vo", "Da", "Vi")
    ranked = sorted(range(3), key=lambda i: order[i])
    tags = ("主", "次", "副")
    expr = " > ".join(f"{names[idx]}({tags[pos]})" for pos, idx in enumerate(ranked))
    bal_cn = "偏科" if balance == "skew" else "均衡"
    return f"{expr} [{bal_cn}]"


def format_advice_block(reading: VisionReading, adv: AdvisorOutput, week: int, phase: Phase) -> str:
    """将视觉读数 + ONNX 策略推荐合并为单条高可读建议块（一次 IPC 推送，消除逐行延迟）。"""
    lines: List[str] = []
    phase_txt = PHASE_CN.get(phase, str(phase))
    lines.append(f"━━ 第 {week}/26 周 · {phase_txt} ━━")
    lines.append(reading.summary)

    med = adv.score_quantiles.get("50%", 0)
    q10 = adv.score_quantiles.get("10%", 0)
    q90 = adv.score_quantiles.get("90%", 0)
    lines.append(f"终局预期中位 {med:,} ({adv.median_rank}) | 10%~90% {q10:,}~{q90:,} | 推理 {adv.latency_ms:.1f}ms")

    medals = ("①", "②", "③", "④", "⑤")
    for idx, act in enumerate(adv.ranked_actions[:5]):
        tag = medals[idx] if idx < len(medals) else f"{idx + 1}."
        pct = act.prob * 100.0
        if idx == 0:
            lines.append(f"★ {tag} 推荐 {act.label} ({pct:.1f}%)")
        else:
            lines.append(f"   {tag} {act.label} ({pct:.1f}%)")

    for w in adv.warnings:
        lines.append(w)
    return "\n".join(lines)


class _SharedAdvisorRuntime:
    """在单次 AgentServer 生命周期内复用 ONNX / YOLO / RapidOCR 模型，避免重复冷启动。"""

    def __init__(self) -> None:
        self.root = resolve_project_root()
        self.policy_onnx = discover_default_onnx(self.root)
        self.yolo_onnx = discover_yolo_producer_onnx(self.root)
        self.advisor = LiveProduceAdvisor(p_idol_id=-1, onnx_path=self.policy_onnx)
        self.analyzer = SmartScreenAnalyzer(catalog=self.advisor.catalog, yolo_onnx_path=self.yolo_onnx)
        self.current_idol_id: int = self.advisor.catalog.p_idols[self.advisor.state.config.p_idol_id].idol_id
        self.current_plan: str = self.advisor.state.config.plan

    def ensure_idol_and_plan(
        self,
        idol_id: int,
        plan: str,
        param_bonuses: Optional[Tuple[float, float, float]] = None,
    ) -> None:
        if idol_id != self.current_idol_id or (plan and plan != self.current_plan):
            pid = _pick_p_idol_for(self.advisor, idol_id, plan)
            self.advisor.new_run(p_idol_id=pid)
            self.current_idol_id = self.advisor.catalog.p_idols[pid].idol_id
            self.current_plan = self.advisor.state.config.plan
        if param_bonuses is not None:
            self.advisor.state.config.param_bonuses = param_bonuses
            self.advisor.env.config.param_bonuses = param_bonuses


_RUNTIME: Optional[_SharedAdvisorRuntime] = None


def get_runtime() -> _SharedAdvisorRuntime:
    global _RUNTIME
    if _RUNTIME is None:
        _RUNTIME = _SharedAdvisorRuntime()
    return _RUNTIME


@AgentServer.custom_action("gakumas_live_advisor")
class GakumasLiveAdvisorAction(CustomAction):
    """MFAAvalonia 纯只读盯屏军师任务：只抓屏、不点击、实时在日志区输出 AI 推荐。"""

    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> CustomAction.RunResult:
        raw_param = json.loads(argv.custom_action_param or "{}") or {}
        mode = str(raw_param.get("mode", "loop"))
        idol_id = int(_read_cfg_node_param(context, "AdvisorIdolCfg", "idol_id", 1))
        plan = str(_read_cfg_node_param(context, "AdvisorPlanCfg", "plan", raw_param.get("plan", "anomaly")))
        vo_b = _parse_bonus(_read_cfg_node_param(context, "AdvisorBonusCfg", "vo_bonus", "18.0"), 18.0)
        da_b = _parse_bonus(_read_cfg_node_param(context, "AdvisorBonusCfg", "da_bonus", "26.0"), 26.0)
        vi_b = _parse_bonus(_read_cfg_node_param(context, "AdvisorBonusCfg", "vi_bonus", "22.0"), 22.0)
        bonuses = (vo_b, da_b, vi_b)
        interval_sec = float(_read_cfg_node_param(context, "AdvisorIntervalCfg", "interval_sec", 1.0))
        only_on_change = bool(_read_cfg_node_param(context, "AdvisorRefreshCfg", "only_on_change", True))

        rt = get_runtime()
        rt.ensure_idol_and_plan(idol_id=idol_id, plan=plan, param_bonuses=bonuses)
        rt.analyzer.reset_debounce()

        cfg = rt.advisor.state.config
        order_str = _format_param_order_cn(cfg.param_order, cfg.balance)
        cap_flags = (
            f"偶像: {cfg.idol_name} | "
            f"三维需求: {order_str} | "
            f"三维加成: Vo+{vo_b:.1f}% Da+{da_b:.1f}% Vi+{vi_b:.1f}% | "
            f"策略: {rt.advisor.backend_status} | "
            f"YOLO: {'✓' if rt.analyzer.yolo_available else '✗'} | "
            f"OCR: {'✓' if rt.analyzer.ocr_available else '✗'}"
        )
        _emit_mfa_log(
            context,
            f"◆ 纯只读 AI 军师已启动（零模拟点击） | {cap_flags}",
        )

        last_digest: Optional[Tuple[Any, ...]] = None
        first_iter = True

        while not context.tasker.stopping:
            # 1) 通过 MaaFramework 控制器执行纯只读截屏（支持 ADB / Win32 后台抓帧）
            job = context.tasker.controller.post_screencap()
            job.wait()
            if context.tasker.stopping:
                break
            bgr_img = job.get()
            if bgr_img is None:
                _emit_mfa_log(context, "⚠ 截屏失败，请确认游戏窗口/模拟器已正确连接。")
                if mode == "once":
                    return CustomAction.RunResult(success=False)
                self._sleep_interruptible(context, max(1.0, interval_sec))
                continue

            # MaaFramework 返回 BGR uint8，转换为 RGB 供 YOLO + RapidOCR 分析
            rgb_img = bgr_img[:, :, ::-1].copy()
            reading = rt.analyzer.analyze_rgb(
                rgb_img,
                plan=rt.advisor.state.config.plan,
                current_week=rt.advisor.state.week,
                force=(first_iter or not only_on_change),
            )
            first_iter = False
            if context.tasker.stopping:
                break

            if reading.ok and reading.changed:
                if reading.scene == "IN_BATTLE":
                    digest = ("IN_BATTLE",)
                    if digest != last_digest:
                        last_digest = digest
                        _emit_mfa_log(context, "⏸ 检测到正在打牌/试镜中，已自动挂起外层推荐。")
                else:
                    changed_state = rt.advisor.sync_from_vision(reading)
                    adv = rt.advisor.advise()
                    top_label = adv.ranked_actions[0].label if adv.ranked_actions else ""
                    digest = (
                        reading.scene,
                        rt.advisor.state.week,
                        tuple(rt.advisor.state.params),
                        rt.advisor.state.stamina,
                        rt.advisor.state.p_points,
                        rt.advisor.state.votes,
                        tuple(reading.visible_options),
                        top_label,
                        tuple(reading.draft_card_ids),
                    )
                    if (not only_on_change) or changed_state or digest != last_digest or mode == "once":
                        last_digest = digest
                        _emit_mfa_log(
                            context,
                            format_advice_block(reading, adv, rt.advisor.state.week, rt.advisor.state.phase),
                        )

            if mode == "once":
                break
            self._sleep_interruptible(context, max(0.3, interval_sec))

        _emit_mfa_log(context, "■ 只读 AI 军师已停止。")
        return CustomAction.RunResult(success=True)

    @staticmethod
    def _sleep_interruptible(context: Context, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end and not context.tasker.stopping:
            time.sleep(min(0.1, max(0.0, end - time.monotonic())))


@AgentServer.custom_action("gakumas_launch_overlay")
class GakumasLaunchOverlayAction(CustomAction):
    """从 MFAAvalonia 一键唤起独立的置顶透明小窗模式。"""

    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> CustomAction.RunResult:
        root = resolve_project_root()
        script = os.path.join(root, "scripts", "launch_advisor.py")
        py_dir = os.path.dirname(sys.executable)
        pyw = os.path.join(py_dir, "pythonw.exe")
        exe = pyw if os.path.isfile(pyw) else sys.executable
        subprocess.Popen([exe, script], cwd=root)
        _emit_mfa_log(
            context,
            "[color:#34d399][b]✓ 已打开独立置顶透明悬浮窗（纯只读）。[/b][/color]",
        )
        return CustomAction.RunResult(success=True)

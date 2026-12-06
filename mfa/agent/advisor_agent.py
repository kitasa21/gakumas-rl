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
    try:
        data = context.get_node_data(node_name)
        if isinstance(data, dict):
            cap = data.get("custom_action_param")
            if isinstance(cap, dict) and key in cap:
                return cap[key]
    except Exception:
        pass
    return default


def _default_ssr_for_plan(advisor: LiveProduceAdvisor, plan: str) -> int:
    for pid, spec in advisor.catalog.p_idols.items():
        if spec.plan == plan and spec.rarity == "SSR":
            return pid
    return advisor.state.config.p_idol_id


def format_advice_lines(reading: VisionReading, adv: AdvisorOutput, week: int, phase: Phase) -> List[str]:
    """将视觉读数 + ONNX 策略推荐格式化为适合 MFAAvalonia 展示的多行富文本。"""
    lines: List[str] = []
    phase_txt = PHASE_CN.get(phase, str(phase))
    lines.append(f"[color:#38bdf8][b]━━ 第 {week}/26 周 · {phase_txt} ━━[/b][/color]")
    lines.append(f"[color:#94a3b8]{reading.summary}[/color]")

    med = adv.score_quantiles.get("50%", 0)
    q10 = adv.score_quantiles.get("10%", 0)
    q90 = adv.score_quantiles.get("90%", 0)
    lines.append(
        f"[color:#f5b942][b]预期终局中位: {med:,} ({adv.median_rank})[/b][/color]  "
        f"[color:#94a3b8]10%~90%: {q10:,} ~ {q90:,} | 推理 {adv.latency_ms:.1f}ms[/color]"
    )

    medals = ("①", "②", "③", "④", "⑤")
    for idx, act in enumerate(adv.ranked_actions[:5]):
        tag = medals[idx] if idx < len(medals) else f"{idx + 1}."
        pct = act.prob * 100.0
        if idx == 0:
            lines.append(f"[color:#34d399][b]  {tag} 推荐: {act.label}  ({pct:.1f}%)[/b][/color]")
        else:
            lines.append(f"  {tag} {act.label}  ({pct:.1f}%)")

    for w in adv.warnings:
        if w.startswith("✓"):
            lines.append(f"[color:#34d399]{w}[/color]")
        elif "低体力" in w or "足切り" in w:
            lines.append(f"[color:#f87171]{w}[/color]")
        else:
            lines.append(f"[color:#fbbf24]{w}[/color]")
    return lines


class _SharedAdvisorRuntime:
    """在单次 AgentServer 生命周期内复用 ONNX / YOLO / RapidOCR 模型，避免重复冷启动。"""

    def __init__(self) -> None:
        self.root = resolve_project_root()
        self.policy_onnx = discover_default_onnx(self.root)
        self.yolo_onnx = discover_yolo_producer_onnx(self.root)
        self.advisor = LiveProduceAdvisor(p_idol_id=-1, onnx_path=self.policy_onnx)
        self.analyzer = SmartScreenAnalyzer(catalog=self.advisor.catalog, yolo_onnx_path=self.yolo_onnx)
        self.current_plan = self.advisor.state.config.plan

    def ensure_plan(self, plan: str) -> None:
        if plan and plan != self.current_plan:
            pid = _default_ssr_for_plan(self.advisor, plan)
            self.advisor.new_run(p_idol_id=pid)
            self.current_plan = self.advisor.state.config.plan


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
        plan = str(_read_cfg_node_param(context, "AdvisorPlanCfg", "plan", raw_param.get("plan", "anomaly")))
        interval_sec = float(_read_cfg_node_param(context, "AdvisorIntervalCfg", "interval_sec", 1.0))
        only_on_change = bool(_read_cfg_node_param(context, "AdvisorRefreshCfg", "only_on_change", True))

        rt = get_runtime()
        rt.ensure_plan(plan)
        rt.analyzer.reset_debounce()

        cap_flags = (
            f"策略: {rt.advisor.backend_status} | "
            f"YOLO: {'✓' if rt.analyzer.yolo_available else '✗'} | "
            f"OCR: {'✓' if rt.analyzer.ocr_available else '✗'}"
        )
        _emit_mfa_log(
            context,
            f"[color:#34d399][b]◆ 纯只读 AI 军师已启动（零模拟点击）[/b][/color]  {cap_flags}",
        )

        last_digest: Optional[Tuple[Any, ...]] = None
        first_iter = True

        while not context.tasker.stopping:
            # 1) 通过 MaaFramework 控制器执行纯只读截屏（支持 ADB / Win32 后台抓帧）
            job = context.tasker.controller.post_screencap()
            job.wait()
            bgr_img = job.get()
            if bgr_img is None:
                _emit_mfa_log(context, "[color:#f87171]⚠ 截屏失败，请确认游戏窗口/模拟器已正确连接。[/color]")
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

            if reading.ok and reading.changed:
                if reading.scene == "IN_BATTLE":
                    digest = ("IN_BATTLE",)
                    if digest != last_digest:
                        last_digest = digest
                        _emit_mfa_log(context, "[color:#fbbf24]⏸ 检测到正在打牌/试镜中，已自动挂起外层推荐。[/color]")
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
                        top_label,
                        tuple(reading.draft_card_ids),
                    )
                    if (not only_on_change) or changed_state or digest != last_digest or mode == "once":
                        last_digest = digest
                        for line in format_advice_lines(
                            reading, adv, rt.advisor.state.week, rt.advisor.state.phase
                        ):
                            _emit_mfa_log(context, line)

            if mode == "once":
                break
            self._sleep_interruptible(context, max(0.3, interval_sec))

        _emit_mfa_log(context, "[color:#94a3b8]■ 只读 AI 军师已停止。[/color]")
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

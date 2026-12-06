"""毫秒级本地 ONNX 推理引擎与可撤销的实机状态追踪器（纯只读，无任何模拟输入）。

核心特性：
- 仅依赖 numpy + onnxruntime（CPU 推理 ~1~3ms，本地无需安装 PyTorch）；
- 自动优雅降级：未安装 onnxruntime 或尚未放置 .onnx 模型时，切换为内置启发式演示后端，确保悬浮窗随时可测；
- 维护完整历史快照栈（基于 NIAEnv.clone()），玩家在实机同步时点错可一键撤销（Undo）；
- 支持实机覆写：可直接同步游戏画面读出的真实周数、三维、体力、P点、粉丝投票数、当周 SP 标记与弹出的 3 选 1 候选卡。
"""

from __future__ import annotations

import copy
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from gakumas_rl.batching import collate_observations_np
from gakumas_rl.catalog import GameCatalog, get_catalog
from gakumas_rl.config import AUDITION_TIERS_BY_WEEK, RunConfig
from gakumas_rl.encoder import OuterEncoder
from gakumas_rl.formulas import rank_for_score
from gakumas_rl.nia_env import ActionChoice, CardInstance, NIAEnv, NIAState, Phase
from scripts.run_baseline import heuristic_policy

try:
    import onnxruntime as ort

    ORT_AVAILABLE = True
except ImportError:
    ort = None
    ORT_AVAILABLE = False

QUANTILE_LABELS: Tuple[str, ...] = ("10%", "25%", "50%", "75%", "90%")
ONNX_INPUT_NAMES: Tuple[str, ...] = (
    "g_num",
    "g_cat",
    "t_kind",
    "t_num",
    "t_ext",
    "t_rel",
    "t_mask",
    "a_tok",
    "a_mask",
)


@dataclass
class RankedAction:
    index: int
    kind: str
    label: str
    prob: float
    logit: float
    payload: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AdvisorOutput:
    backend_name: str
    latency_ms: float
    ranked_actions: List[RankedAction]
    score_quantiles: Dict[str, int]
    median_rank: str
    warnings: List[str]


class MacroONNXBackend:
    """加载 Colab 导出的 nia_macro_*.onnx，在本地 CPU 上做毫秒级推理。"""

    def __init__(self, onnx_path: str, threads: int = 2) -> None:
        if not ORT_AVAILABLE:
            raise ImportError("未安装 onnxruntime，请执行: pip install onnxruntime")
        if not os.path.isfile(onnx_path):
            raise FileNotFoundError(f"未找到 ONNX 模型文件: {onnx_path}")
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(threads))
        so.inter_op_num_threads = 1
        self.onnx_path = onnx_path
        self.session = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        self.input_names = [inp.name for inp in self.session.get_inputs()]

    def infer(self, obs: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, float]:
        """输入单个 OuterEncoder 观测，返回 (probs[A], quantiles_score[5], latency_ms)。"""
        t0 = time.perf_counter()
        batch = collate_observations_np([obs])
        feed = {name: batch[name] for name in self.input_names if name in batch}
        logits, quantiles = self.session.run(["logits", "quantiles"], feed)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        n_act = len(obs["a_tok"])
        z = logits[0, :n_act].astype(np.float64)
        z = z - np.max(z)
        exp_z = np.exp(z)
        probs = (exp_z / np.sum(exp_z)).astype(np.float32)
        q_scores = np.clip(quantiles[0].astype(np.float64) * 25000.0, 0.0, 40000.0)
        return probs, q_scores, dt_ms


class LiveProduceAdvisor:
    """面向实机悬浮窗的状态追踪 + AI 实时建议核心控制器。"""

    def __init__(
        self,
        p_idol_id: int = 66,
        onnx_path: Optional[str] = None,
        catalog: Optional[GameCatalog] = None,
    ) -> None:
        self.catalog = catalog or get_catalog()
        # 若默认 p_idol_id 不存在，回退到首个非凡 SSR 或 21
        if p_idol_id not in self.catalog.p_idols:
            p_idol_id = self._default_anomaly_ssr_id()
        self.encoder = OuterEncoder(catalog=self.catalog)
        self.backend: Optional[MacroONNXBackend] = None
        self.backend_status: str = "未加载 ONNX（启发式兜底模式）"

        self.env = NIAEnv(config=RunConfig(p_idol_id=p_idol_id), catalog=self.catalog)
        self.env.reset(seed=2026)
        self._history: List[NIAEnv] = []
        self._rng = random.Random(2026)

        if onnx_path:
            self.load_onnx(onnx_path)

    def _default_anomaly_ssr_id(self) -> int:
        for pid, spec in self.catalog.p_idols.items():
            if spec.plan == "anomaly" and spec.rarity == "SSR":
                return pid
        return 21

    def load_onnx(self, onnx_path: str) -> Tuple[bool, str]:
        try:
            self.backend = MacroONNXBackend(onnx_path)
            name = os.path.basename(onnx_path)
            self.backend_status = f"ONNX 已就绪: {name}"
            return True, self.backend_status
        except Exception as exc:
            self.backend = None
            self.backend_status = f"ONNX 加载失败（已切启发式）: {exc}"
            return False, self.backend_status

    def new_run(self, p_idol_id: int, init_params: Optional[Tuple[int, int, int]] = None) -> None:
        cfg = RunConfig(p_idol_id=p_idol_id)
        if init_params is not None:
            cfg.init_params = init_params
        self.env = NIAEnv(config=cfg, catalog=self.catalog)
        self.env.reset(seed=2026)
        self._history.clear()

    def _push_undo(self) -> None:
        self._history.append(self.env.clone())
        if len(self._history) > 40:
            self._history.pop(0)

    def can_undo(self) -> bool:
        return len(self._history) > 0

    def undo(self) -> bool:
        if not self._history:
            return False
        self.env = self._history.pop()
        return True

    @property
    def state(self) -> NIAState:
        assert self.env.state is not None
        return self.env.state

    # ------------------------------------------------------------------ 实机画面覆写接口
    def sync_numbers(
        self,
        *,
        week: Optional[int] = None,
        params: Optional[Sequence[int]] = None,
        stamina: Optional[int] = None,
        max_stamina: Optional[int] = None,
        p_points: Optional[int] = None,
        votes: Optional[int] = None,
        rest_remaining: Optional[int] = None,
    ) -> None:
        """把从游戏截图 OCR 或玩家手动校准的真实数值直接写入状态。"""
        self._push_undo()
        s = self.state
        if max_stamina is not None and max_stamina > 0:
            s.max_stamina = int(max_stamina)
        if stamina is not None:
            s.stamina = max(0, min(s.max_stamina, int(stamina)))
        if p_points is not None:
            s.p_points = max(0, int(p_points))
        if votes is not None:
            s.votes = max(0, int(votes))
        if rest_remaining is not None:
            s.rest_remaining = max(0, min(4, int(rest_remaining)))
        if params is not None and len(params) == 3:
            s.params = [max(0, min(s.config.max_param, int(v))) for v in params]
        if week is not None and 1 <= int(week) <= 26 and int(week) != s.week:
            s.week = int(week)
            s.reward_queue.clear()
            self.env._prepare_week(s)

    def sync_week_sp_flags(self, vo_sp: bool, da_sp: bool, vi_sp: bool) -> None:
        """同步游戏大地图上当前周哪几门自主课带 SP 标记。"""
        s = self.state
        if s.phase == Phase.WEEK_ACTION:
            self._push_undo()
            s.ctx["sp_flags"] = {"vo": bool(vo_sp), "da": bool(da_sp), "vi": bool(vi_sp)}

    def sync_draft_candidates(self, card_ids: Sequence[int]) -> None:
        """当游戏弹出 3 选 1 技能卡窗口时，填入真实的 3 张候选卡 ID，立即重算 AI 推荐。"""
        valid = [int(cid) for cid in card_ids if int(cid) in self.catalog.cards]
        if not valid:
            return
        self._push_undo()
        s = self.state
        s.phase = Phase.CARD_DRAFT
        s.ctx = {
            "candidates": [CardInstance(cid) for cid in valid],
            "can_reroll": s.reroll_remaining > 0,
            "upgraded_prob": 0.2,
            "ssr_boost": False,
        }

    def add_card_manual(self, card_id: int) -> None:
        if card_id not in self.catalog.cards:
            return
        self._push_undo()
        self.env._acquire_card(self.state, CardInstance(int(card_id)))

    def remove_card_manual(self, deck_idx: int) -> None:
        s = self.state
        if 0 <= deck_idx < len(s.deck):
            self._push_undo()
            s.deck.pop(deck_idx)

    def apply_action(self, action_idx: int) -> Dict[str, Any]:
        """玩家在实机里执行某个选项后，在悬浮窗同步推进状态机。"""
        self._push_undo()
        _, _, _, _, info = self.env.step(action_idx)
        return info

    def sync_from_vision(self, reading: Any) -> bool:
        """将自动盯屏视觉引擎识别到的画面状态安全同步到当前状态机（仅在有真实变化时写入）。"""
        if not getattr(reading, "ok", False) or not getattr(reading, "changed", False):
            return False
        scene = getattr(reading, "scene", "UNKNOWN")
        if scene == "IN_BATTLE":
            return False

        s = self.state
        need_num_change = False
        new_max_stam = getattr(reading, "max_stamina", None)
        new_stam = getattr(reading, "stamina", None)
        new_p = getattr(reading, "p_points", None)
        new_votes = getattr(reading, "votes", None)
        new_params = getattr(reading, "params", None)
        new_bonuses = getattr(reading, "param_bonuses", None)
        new_week = getattr(reading, "week", None)
        new_sp = getattr(reading, "sp_flags", None)
        new_opts = list(getattr(reading, "visible_options", []) or [])
        new_draft_ids = list(getattr(reading, "draft_card_ids", []) or [])

        if new_max_stam is not None and int(new_max_stam) > 0 and int(new_max_stam) != s.max_stamina:
            need_num_change = True
        if new_stam is not None and max(0, min(new_max_stam or s.max_stamina, int(new_stam))) != s.stamina:
            need_num_change = True
        if new_p is not None and max(0, int(new_p)) != s.p_points:
            need_num_change = True
        if new_votes is not None and max(0, int(new_votes)) != s.votes:
            need_num_change = True
        if new_params is not None and len(new_params) == 3:
            clamped = [max(0, min(s.config.max_param, int(v))) for v in new_params]
            if clamped != s.params:
                need_num_change = True
        if new_bonuses is not None and len(new_bonuses) == 3:
            b_tuple = tuple(round(max(0.0, min(200.0, float(v))), 1) for v in new_bonuses)
            if b_tuple != tuple(round(float(x), 1) for x in s.config.param_bonuses):
                need_num_change = True
        if new_week is not None and 1 <= int(new_week) <= 26 and int(new_week) != s.week:
            need_num_change = True

        # 检查是否需要切换为 3 选 1 抓牌阶段 / 营业 3 选 1 阶段
        valid_draft = [int(cid) for cid in new_draft_ids if int(cid) in self.catalog.cards]
        cur_draft_ids = [c.card_id for c in s.ctx.get("candidates", [])] if s.phase == Phase.CARD_DRAFT else []
        need_draft_change = (scene == "CARD_DRAFT" and len(valid_draft) >= 2 and valid_draft != cur_draft_ids)
        need_work_choice = (scene == "WORK_CHOICE" and s.phase != Phase.WORK_CHOICE)

        # 检查是否从子界面回到周主行动大地图
        need_return_week = (scene == "WEEK_ACTION" and s.phase not in (Phase.WEEK_ACTION, Phase.AUDITION_TIER))

        # 检查真实屏幕按钮列表（营业/外出/商谈/特指/自主课/休息）是否有变化
        valid_opts = [
            o
            for o in new_opts
            if o in ("lesson_vo", "lesson_da", "lesson_vi", "work", "outing", "activity", "shop", "guidance", "rest")
        ]
        cur_opts = list(s.ctx.get("options", [])) if s.phase == Phase.WEEK_ACTION else []
        need_opts_change = bool(valid_opts) and (scene == "WEEK_ACTION" or s.phase == Phase.WEEK_ACTION) and (valid_opts != cur_opts)

        # 检查当周 SP 标记是否有变化
        need_sp_change = False
        if new_sp is not None and len(new_sp) == 3 and (scene == "WEEK_ACTION" or s.phase == Phase.WEEK_ACTION):
            cur_sp = s.ctx.get("sp_flags", {})
            target_sp = {"vo": bool(new_sp[0]), "da": bool(new_sp[1]), "vi": bool(new_sp[2])}
            if cur_sp != target_sp:
                need_sp_change = True

        if not (
            need_num_change
            or need_draft_change
            or need_work_choice
            or need_return_week
            or need_opts_change
            or need_sp_change
        ):
            return False

        self._push_undo()
        if new_max_stam is not None and int(new_max_stam) > 0:
            s.max_stamina = int(new_max_stam)
        if new_stam is not None:
            s.stamina = max(0, min(s.max_stamina, int(new_stam)))
        if new_p is not None:
            s.p_points = max(0, int(new_p))
        if new_votes is not None:
            s.votes = max(0, int(new_votes))
        if new_params is not None and len(new_params) == 3:
            s.params = [max(0, min(s.config.max_param, int(v))) for v in new_params]
        if new_bonuses is not None and len(new_bonuses) == 3:
            b_tuple = (
                round(max(0.0, min(200.0, float(new_bonuses[0]))), 1),
                round(max(0.0, min(200.0, float(new_bonuses[1]))), 1),
                round(max(0.0, min(200.0, float(new_bonuses[2]))), 1),
            )
            s.config.param_bonuses = b_tuple
            self.env.config.param_bonuses = b_tuple

        if new_week is not None and 1 <= int(new_week) <= 26 and int(new_week) != s.week:
            s.week = int(new_week)
            s.reward_queue.clear()
            self.env._prepare_week(s)
        elif need_return_week:
            s.reward_queue.clear()
            self.env._prepare_week(s)

        if need_draft_change:
            s.phase = Phase.CARD_DRAFT
            s.ctx = {
                "candidates": [CardInstance(cid) for cid in valid_draft[:3]],
                "can_reroll": s.reroll_remaining > 0,
                "upgraded_prob": 0.2,
                "ssr_boost": False,
            }
        elif need_work_choice:
            s.phase = Phase.WORK_CHOICE
            s.ctx = {"jobs": self.env._sample_work_jobs(s)}
        else:
            if valid_opts and s.phase == Phase.WEEK_ACTION:
                s.ctx["options"] = valid_opts
                if "rest" in valid_opts and s.rest_remaining <= 0:
                    s.rest_remaining = 1
            if need_sp_change and s.phase == Phase.WEEK_ACTION and new_sp is not None:
                s.ctx["sp_flags"] = {"vo": bool(new_sp[0]), "da": bool(new_sp[1]), "vi": bool(new_sp[2])}

        return True

    # ------------------------------------------------------------------ AI 实时推理与风险预警
    def advise(self) -> AdvisorOutput:
        s = self.state
        actions = self.env.legal_actions()
        warnings = self._build_warnings(s)

        if not actions or s.phase == Phase.TERMINAL:
            return AdvisorOutput(
                backend_name=self.backend_status,
                latency_ms=0.0,
                ranked_actions=[],
                score_quantiles={k: 0 for k in QUANTILE_LABELS},
                median_rank="—",
                warnings=warnings,
            )

        obs = self.encoder.encode(self.env, s, actions)

        if self.backend is not None:
            probs, q_scores, dt_ms = self.backend.infer(obs)
            q_dict = {lbl: int(round(float(val))) for lbl, val in zip(QUANTILE_LABELS, q_scores)}
            ranked = [
                RankedAction(
                    index=i,
                    kind=a.kind,
                    label=a.label,
                    prob=float(probs[i]),
                    logit=float(np.log(max(1e-9, float(probs[i])))),
                    payload=a.payload,
                )
                for i, a in enumerate(actions)
            ]
            ranked.sort(key=lambda x: x.prob, reverse=True)
            return AdvisorOutput(
                backend_name=self.backend_status,
                latency_ms=dt_ms,
                ranked_actions=ranked,
                score_quantiles=q_dict,
                median_rank=rank_for_score(q_dict["50%"]),
                warnings=warnings,
            )

        # 未加载 ONNX 时回退启发式（便于无 onnxruntime 环境下调试 UI）
        t0 = time.perf_counter()
        best_idx = heuristic_policy(self.env, actions, self._rng)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        n = len(actions)
        probs = [0.70 if i == best_idx else (0.30 / max(1, n - 1)) for i in range(n)]
        if n == 1:
            probs = [1.0]
        ranked = [
            RankedAction(
                index=i,
                kind=a.kind,
                label=a.label,
                prob=probs[i],
                logit=0.0,
                payload=a.payload,
            )
            for i, a in enumerate(actions)
        ]
        ranked.sort(key=lambda x: x.prob, reverse=True)
        # 粗估当前评价分下限
        base_est = int(sum(s.params) * 2.3) + min(9500, s.votes // 15)
        q_dict = {
            "10%": max(0, base_est - 1500),
            "25%": max(0, base_est - 500),
            "50%": base_est + 1000,
            "75%": base_est + 2200,
            "90%": base_est + 3400,
        }
        return AdvisorOutput(
            backend_name=self.backend_status,
            latency_ms=dt_ms,
            ranked_actions=ranked,
            score_quantiles=q_dict,
            median_rank=rank_for_score(q_dict["50%"]),
            warnings=warnings,
        )

    def _build_warnings(self, s: NIAState) -> List[str]:
        warns: List[str] = []
        next_aud = self.env.next_audition_spec(s)
        attr_names = ("Vo", "Da", "Vi")
        rank_tag = {1: "主", 2: "次", 3: "副"}
        order = s.config.param_order
        gaps = [
            f"{attr_names[i]}({rank_tag.get(order[i], '')}) 差 {next_aud.criteria[i] - s.params[i]}"
            for i in range(3)
            if s.params[i] < next_aud.criteria[i]
        ]
        if gaps:
            warns.append(f"⚠ 下场试镜({next_aud.display_name})足切り缺口: " + " / ".join(gaps))
        else:
            warns.append(f"✓ 三维已全部达到 {next_aud.display_name} 审查基准(〇)")

        if s.votes < next_aud.min_votes:
            warns.append(f"● 距 {next_aud.display_name} 准入门槛还差 {next_aud.min_votes - s.votes:,} 票")

        if s.has_nia_keychain and s.cards_acquired_count % 2 == 1:
            warns.append(f"◆ NIA 钥匙扣就绪：再拿 1 张卡立刻 +{s.config.keychain_votes_per_2_cards:,} 票！")

        if s.stamina <= 9:
            warns.append(f"▲ 低体力警告({s.stamina}/{s.max_stamina})，建议优先外出或休息(剩{s.rest_remaining}次)")
        return warns

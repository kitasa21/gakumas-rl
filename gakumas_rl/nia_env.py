"""N.I.A MASTER 外层养成 10 状态原子决策无头模拟器。

设计特点：
- Step-per-Decision MDP：每次 step() 只处理一个原子决策（周行动/营业/商谈/特别指导/选卡/改卡/饮料/试镜选档）
- 纯内存确定性状态转移 + 支持 clone() 深拷贝（可直接驱动 MCTS 或大规模并行 PPO）
- 内置 reward_queue 队列，清晰串联复合奖励（如营业同时给卡+给饮料+触发NIA钥匙扣）
- 动态合法动作列表 legal_actions() 与外层 Relational Pointer Transformer 编码器无缝对齐
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import (
    AUDITION_TIERS_BY_WEEK,
    AuditionStageSpec,
    CardSpec,
    CustomizeOption,
    DrinkSpec,
    MVP_CARD_CATALOG,
    MVP_CUSTOMIZE_OPTIONS,
    MVP_DRINK_CATALOG,
    MVP_INITIAL_DECK_IDS,
    NIA_MASTER_WEEK_SCHEDULE,
    RunConfig,
    lesson_base_gain,
    lesson_stamina_cost,
)
from .evaluator import BattleEvaluator, HeuristicSurrogateEvaluator
from .formulas import nia_final_evaluation, resolve_nia_audition


class Phase(IntEnum):
    WEEK_ACTION = 0  # 周主行动选择
    WORK_CHOICE = 1  # 营业 3 选 1
    EVENT_CHOICE = 2  # 外出/活动/支援卡事件多选一
    SHOP_MENU = 3  # 商谈货架交互（可多次购买/强化1次/删卡1次）
    SPECIAL_GUIDANCE = 4  # NIA 特别指导（MASTER 最多定制 2 次）
    AUDITION_TIER = 5  # 第 9/17/26 周选择试镜舞台档位
    CARD_DRAFT = 6  # 技能卡 3 选 1（含重抽/跳过）
    CARD_EDIT = 7  # 对牌库卡执行：强化 / 删除 / 变换 / 复制
    DRINK_MANAGE = 8  # 饮料满 3 瓶时的取舍
    TERMINAL = 9  # 终局


@dataclass
class CardInstance:
    card_id: str
    upgrade: int = 0
    customizes: List[Tuple[str, int]] = field(default_factory=list)

    def key(self) -> Tuple[Any, ...]:
        return (self.card_id, self.upgrade, tuple(self.customizes))

    def customize_count(self) -> int:
        return sum(cnt for _, cnt in self.customizes)


@dataclass
class ActionChoice:
    """单个原子合法动作的结构化描述，供 Encoder 与 Rule Bot 共同消费。"""

    kind: str  # "week_action" | "work" | "event" | "shop_card" | "shop_drink" | "shop_upgrade" |
    #            "shop_delete" | "guidance_pick_card" | "guidance_apply_cust" | "audition_tier" |
    #            "draft_card" | "edit_card" | "drink_replace" | "ctrl_leave" | "ctrl_reroll" | "ctrl_skip"
    label: str
    payload: Dict[str, Any] = field(default_factory=dict)


@dataclass
class NIAState:
    config: RunConfig
    week: int
    phase: Phase
    params: List[int]
    stamina: int
    max_stamina: int
    p_points: int
    votes: int
    rest_remaining: int = 4
    reroll_remaining: int = 2
    deck: List[CardInstance] = field(default_factory=list)
    p_items: List[str] = field(default_factory=list)
    drinks: List[str] = field(default_factory=list)
    cards_acquired_count: int = 0
    guidance_used_total: int = 0
    audition_retries_left: int = 3
    audition_passed_count: int = 0
    failed: bool = False
    reward_queue: List[Dict[str, Any]] = field(default_factory=list)
    ctx: Dict[str, Any] = field(default_factory=dict)
    # 领域随机化采样出的本局隐藏环境参数
    runtime_sp_rate: float = 0.38
    runtime_great_success_rate: float = 0.30
    runtime_support_event_rate: float = 0.25
    runtime_price_scale: float = 1.0


class NIAEnv:
    """N.I.A MASTER 外层养成无头环境。"""

    MAX_DRINKS = 3
    MAX_GUIDANCE_SLOTS_MASTER = 2
    MAX_CARD_CUSTOMIZES = 2
    SHOP_UPGRADE_COST = 75
    SHOP_DELETE_BASE_COST = 60

    def __init__(
        self,
        config: Optional[RunConfig] = None,
        evaluator: Optional[BattleEvaluator] = None,
        catalog: Dict[str, CardSpec] = MVP_CARD_CATALOG,
        drinks: Dict[str, DrinkSpec] = MVP_DRINK_CATALOG,
        customize_options: Sequence[CustomizeOption] = MVP_CUSTOMIZE_OPTIONS,
        reward_shaping: bool = True,
    ) -> None:
        self.config = config or RunConfig()
        self.evaluator = evaluator or HeuristicSurrogateEvaluator(catalog=catalog, drinks=drinks)
        self.catalog = catalog
        self.drinks = drinks
        self.customize_options = tuple(customize_options)
        self.reward_shaping = reward_shaping
        self.rng = random.Random()
        self.state: Optional[NIAState] = None
        self._draft_pool = [
            cid for cid, spec in self.catalog.items()
            if spec.category != "trouble" and "basic" not in spec.tags and "intrinsic" not in spec.tags
        ]
        self._drink_pool = list(self.drinks.keys())
        self.step_count = 0

    def clone(self) -> "NIAEnv":
        """深拷贝整个环境（含状态与随机数生成器状态），用于 MCTS 前瞻搜索。"""
        copied = NIAEnv(
            config=copy.deepcopy(self.config),
            evaluator=self.evaluator,
            catalog=self.catalog,
            drinks=self.drinks,
            customize_options=self.customize_options,
            reward_shaping=self.reward_shaping,
        )
        copied.rng = random.Random()
        copied.rng.setstate(self.rng.getstate())
        copied.state = copy.deepcopy(self.state)
        copied.step_count = self.step_count
        return copied

    def reset(self, seed: Optional[int] = None) -> Tuple[NIAState, Dict[str, Any]]:
        if seed is not None:
            self.rng.seed(seed)
        cfg = self.config
        dr = cfg.domain_rand
        sp_rate = self.rng.uniform(*dr.sp_rate_range) if dr.enabled else sum(dr.sp_rate_range) / 2.0
        gs_rate = self.rng.uniform(*dr.work_great_success_range) if dr.enabled else sum(dr.work_great_success_range) / 2.0
        se_rate = self.rng.uniform(*dr.support_event_rate_range) if dr.enabled else sum(dr.support_event_rate_range) / 2.0
        price_scale = self.rng.uniform(1.0 - dr.shop_price_jitter, 1.0 + dr.shop_price_jitter) if dr.enabled else 1.0

        self.state = NIAState(
            config=cfg,
            week=1,
            phase=Phase.WEEK_ACTION,
            params=list(cfg.init_params),
            stamina=cfg.init_stamina,
            max_stamina=cfg.max_stamina,
            p_points=cfg.init_p_points,
            votes=0,
            rest_remaining=4,
            reroll_remaining=2,
            deck=[CardInstance(cid) for cid in MVP_INITIAL_DECK_IDS],
            p_items=["p_idol_sig", "nia_keychain", "chal_param_1", "chal_param_2", "chal_param_3"],
            drinks=[],
            runtime_sp_rate=sp_rate,
            runtime_great_success_rate=gs_rate,
            runtime_support_event_rate=se_rate,
            runtime_price_scale=price_scale,
        )
        self.step_count = 0
        self._prepare_week(self.state)
        return self.state, self._build_info()

    def next_audition_spec(self, state: Optional[NIAState] = None) -> AuditionStageSpec:
        s = state or self.state
        assert s is not None
        for aud_week in (9, 17, 26):
            if s.week <= aud_week:
                tiers = AUDITION_TIERS_BY_WEEK[aud_week]
                # 返回当前已解锁或最高档作为参考审查基准
                unlocked = [t for t in tiers if s.votes >= t.min_votes]
                return unlocked[-1] if unlocked else tiers[0]
        return AUDITION_TIERS_BY_WEEK[26][-1]

    def legal_actions(self) -> List[ActionChoice]:
        """返回当前状态下的所有合法原子动作列表（保证非终局态至少返回 1 项）。"""
        s = self.state
        assert s is not None
        if s.phase == Phase.TERMINAL:
            return []

        actions: List[ActionChoice] = []

        if s.phase == Phase.WEEK_ACTION:
            sp_flags = s.ctx.get("sp_flags", {})
            for opt in s.ctx.get("options", []):
                if opt == "rest" and s.rest_remaining <= 0:
                    continue
                if opt.startswith("lesson_"):
                    attr = opt.split("_")[1]
                    attr_idx = {"vo": 0, "da": 1, "vi": 2}[attr]
                    is_sp = bool(sp_flags.get(attr, False))
                    est_gain = math.floor(
                        lesson_base_gain(s.week, is_sp) * (1.0 + s.config.param_bonuses[attr_idx] / 100.0)
                    )
                    est_cost = lesson_stamina_cost(s.week, is_sp)
                    actions.append(
                        ActionChoice(
                            kind="week_action",
                            label=f"{attr.upper()}{'_SP' if is_sp else ''}自主课",
                            payload={
                                "action_type": opt,
                                "attr_idx": attr_idx,
                                "is_sp": is_sp,
                                "est_param_gain": est_gain,
                                "est_stamina_delta": -est_cost,
                            },
                        )
                    )
                elif opt == "work":
                    actions.append(
                        ActionChoice(
                            kind="week_action",
                            label="营业",
                            payload={"action_type": "work", "est_votes": self._work_base_votes(s.week)},
                        )
                    )
                elif opt == "shop":
                    actions.append(
                        ActionChoice(
                            kind="week_action",
                            label="商谈",
                            payload={"action_type": "shop"},
                        )
                    )
                elif opt == "guidance":
                    actions.append(
                        ActionChoice(
                            kind="week_action",
                            label="特别指导",
                            payload={"action_type": "guidance"},
                        )
                    )
                elif opt == "outing":
                    actions.append(
                        ActionChoice(
                            kind="week_action",
                            label="外出",
                            payload={"action_type": "outing", "est_stamina_delta": int(s.max_stamina * 0.4)},
                        )
                    )
                elif opt == "activity":
                    actions.append(
                        ActionChoice(
                            kind="week_action",
                            label="活动/差入れ",
                            payload={"action_type": "activity", "est_p_points": 65},
                        )
                    )
                elif opt == "rest":
                    heal = math.ceil(s.max_stamina * 0.7)
                    actions.append(
                        ActionChoice(
                            kind="week_action",
                            label="休息",
                            payload={"action_type": "rest", "est_stamina_delta": heal},
                        )
                    )

        elif s.phase == Phase.WORK_CHOICE:
            for idx, job in enumerate(s.ctx["jobs"]):
                actions.append(ActionChoice(kind="work", label=job["name"], payload={"idx": idx, **job}))

        elif s.phase == Phase.EVENT_CHOICE:
            for idx, branch in enumerate(s.ctx["branches"]):
                actions.append(ActionChoice(kind="event", label=branch["name"], payload={"idx": idx, **branch}))

        elif s.phase == Phase.SHOP_MENU:
            for idx, item in enumerate(s.ctx["cards"]):
                if not item["sold"] and s.p_points >= item["price"]:
                    actions.append(
                        ActionChoice(
                            kind="shop_card",
                            label=f"买卡:{item['card'].card_id}({item['price']}P)",
                            payload={"idx": idx, "card": item["card"], "price": item["price"]},
                        )
                    )
            for idx, item in enumerate(s.ctx["drinks"]):
                if not item["sold"] and s.p_points >= item["price"]:
                    actions.append(
                        ActionChoice(
                            kind="shop_drink",
                            label=f"买饮料:{item['drink_id']}({item['price']}P)",
                            payload={"idx": idx, "drink_id": item["drink_id"], "price": item["price"]},
                        )
                    )
            upg_cost = s.ctx["upgrade_price"]
            if s.ctx["can_upgrade"] and s.p_points >= upg_cost and self._eligible_edit_indices(s, "upgrade"):
                actions.append(
                    ActionChoice(
                        kind="shop_upgrade",
                        label=f"商店强化({upg_cost}P)",
                        payload={"price": upg_cost},
                    )
                )
            del_cost = s.ctx["delete_price"]
            if s.ctx["can_delete"] and s.p_points >= del_cost and self._eligible_edit_indices(s, "delete"):
                actions.append(
                    ActionChoice(
                        kind="shop_delete",
                        label=f"商店删卡({del_cost}P)",
                        payload={"price": del_cost},
                    )
                )
            actions.append(ActionChoice(kind="ctrl_leave", label="离开商店", payload={}))

        elif s.phase == Phase.SPECIAL_GUIDANCE:
            sel_idx = s.ctx.get("selected_card_idx")
            if sel_idx is None:
                if s.ctx["remaining_slots"] > 0:
                    min_cust_cost = min(o.p_cost for o in self.customize_options)
                    for idx, card in enumerate(s.deck):
                        spec = self.catalog[card.card_id]
                        if (
                            spec.customizable
                            and card.customize_count() < self.MAX_CARD_CUSTOMIZES
                            and s.p_points >= min_cust_cost
                        ):
                            actions.append(
                                ActionChoice(
                                    kind="guidance_pick_card",
                                    label=f"定制目标:{card.card_id}[{idx}]",
                                    payload={"deck_idx": idx},
                                )
                            )
                actions.append(ActionChoice(kind="ctrl_leave", label="结束特别指导", payload={}))
            else:
                card = s.deck[sel_idx]
                for opt_idx, opt in enumerate(s.ctx["cust_options"]):
                    if s.p_points >= opt.p_cost:
                        preview = copy.deepcopy(card)
                        self._append_customize(preview, opt.customize_id)
                        actions.append(
                            ActionChoice(
                                kind="guidance_apply_cust",
                                label=f"附加词条:{opt.name}({opt.p_cost}P)",
                                payload={
                                    "deck_idx": sel_idx,
                                    "opt_idx": opt_idx,
                                    "option": opt,
                                    "preview_card": preview,
                                    "price": opt.p_cost,
                                },
                            )
                        )
                actions.append(ActionChoice(kind="ctrl_leave", label="取消选卡", payload={"cancel_pick": True}))

        elif s.phase == Phase.AUDITION_TIER:
            tiers = s.ctx["tiers"]
            unlocked = [(i, t) for i, t in enumerate(tiers) if s.votes >= t.min_votes]
            if not unlocked:
                unlocked = [(0, tiers[0])]
            for idx, spec in unlocked:
                actions.append(
                    ActionChoice(
                        kind="audition_tier",
                        label=f"试镜:{spec.display_name}",
                        payload={"tier_idx": idx, "spec": spec},
                    )
                )

        elif s.phase == Phase.CARD_DRAFT:
            for idx, card in enumerate(s.ctx["candidates"]):
                actions.append(
                    ActionChoice(
                        kind="draft_card",
                        label=f"拿卡:{card.card_id}{'+' if card.upgrade else ''}",
                        payload={"idx": idx, "card": card},
                    )
                )
            if s.ctx.get("can_reroll", False) and s.reroll_remaining > 0:
                actions.append(ActionChoice(kind="ctrl_reroll", label="重抽选卡", payload={}))
            actions.append(ActionChoice(kind="ctrl_skip", label="跳过选卡", payload={}))

        elif s.phase == Phase.CARD_EDIT:
            op = s.ctx["op"]
            for idx in s.ctx["eligible_indices"]:
                actions.append(
                    ActionChoice(
                        kind="edit_card",
                        label=f"{op}:{s.deck[idx].card_id}[{idx}]",
                        payload={"deck_idx": idx, "op": op},
                    )
                )
            if s.ctx.get("optional", True) or not actions:
                actions.append(ActionChoice(kind="ctrl_leave", label="取消操作", payload={}))

        elif s.phase == Phase.DRINK_MANAGE:
            new_drink = s.ctx["new_drink_id"]
            for slot_idx, old_id in enumerate(s.drinks):
                actions.append(
                    ActionChoice(
                        kind="drink_replace",
                        label=f"替换槽{slot_idx}({old_id}->{new_drink})",
                        payload={"slot_idx": slot_idx, "new_drink_id": new_drink},
                    )
                )
            actions.append(
                ActionChoice(
                    kind="ctrl_skip",
                    label=f"放弃新饮料({new_drink})",
                    payload={"new_drink_id": new_drink},
                )
            )

        return actions

    def step(self, action_idx: int) -> Tuple[NIAState, float, bool, bool, Dict[str, Any]]:
        """执行一个原子决策，返回 (state, reward, terminated, truncated, info)。"""
        s = self.state
        assert s is not None and s.phase != Phase.TERMINAL, "环境已终局，请先 reset()"
        actions = self.legal_actions()
        if not (0 <= action_idx < len(actions)):
            raise IndexError(f"非法动作下标 {action_idx}，当前合法数 {len(actions)}")

        choice = actions[action_idx]
        self.step_count += 1
        reward = 0.0

        if s.phase == Phase.WEEK_ACTION:
            reward += self._handle_week_action(s, choice)
        elif s.phase == Phase.WORK_CHOICE:
            self._handle_work_choice(s, choice)
        elif s.phase == Phase.EVENT_CHOICE:
            self._handle_event_choice(s, choice)
        elif s.phase == Phase.SHOP_MENU:
            self._handle_shop_menu(s, choice)
        elif s.phase == Phase.SPECIAL_GUIDANCE:
            self._handle_special_guidance(s, choice)
        elif s.phase == Phase.AUDITION_TIER:
            reward += self._handle_audition_tier(s, choice)
        elif s.phase == Phase.CARD_DRAFT:
            self._handle_card_draft(s, choice)
        elif s.phase == Phase.CARD_EDIT:
            self._handle_card_edit(s, choice)
        elif s.phase == Phase.DRINK_MANAGE:
            self._handle_drink_manage(s, choice)

        terminated = s.phase == Phase.TERMINAL
        if terminated:
            if s.failed:
                reward -= 0.5
            else:
                eval_res = nia_final_evaluation(s.params, s.votes)
                # 终局主奖励：归一化到 ~0.5..1.5 区间，适合 PPO GAE(gamma=1.0)
                reward += float(eval_res["score"]) / 25000.0

        return s, float(reward), terminated, False, self._build_info()

    # ------------------------------------------------------------------ 各阶段状态转移
    def _handle_week_action(self, s: NIAState, choice: ActionChoice) -> float:
        act = choice.payload["action_type"]
        if act.startswith("lesson_"):
            attr_idx = choice.payload["attr_idx"]
            is_sp = choice.payload["is_sp"]
            res = self.evaluator.run_lesson(s, attr_idx, is_sp, self.rng)
            s.stamina = res.stamina_after
            base = lesson_base_gain(s.week, is_sp)
            gain = math.floor(base * (1.0 + s.config.param_bonuses[attr_idx] / 100.0))
            if not res.passed:
                gain = gain // 2
            s.params[attr_idx] = min(s.config.max_param, s.params[attr_idx] + gain)
            s.p_points += 25 if is_sp else 18
            s.reward_queue.append({"type": "card_draft", "upgraded_prob": 0.25 if is_sp else 0.10, "can_reroll": True})
            if is_sp and self.rng.random() < 0.35:
                s.reward_queue.append({"type": "drink", "drink_id": self.rng.choice(self._drink_pool)})
            self._dispatch_reward_queue(s)
        elif act == "work":
            s.phase = Phase.WORK_CHOICE
            s.ctx = {"jobs": self._sample_work_jobs(s)}
        elif act == "shop":
            s.phase = Phase.SHOP_MENU
            s.ctx = self._sample_shop(s)
        elif act == "guidance":
            s.guidance_used_total += 1
            s.phase = Phase.SPECIAL_GUIDANCE
            s.ctx = {
                "remaining_slots": self.MAX_GUIDANCE_SLOTS_MASTER,
                "selected_card_idx": None,
                "cust_options": [],
            }
        elif act == "outing":
            s.phase = Phase.EVENT_CHOICE
            s.ctx = {"branches": self._sample_outing_branches(s)}
        elif act == "activity":
            s.phase = Phase.EVENT_CHOICE
            s.ctx = {"branches": self._sample_activity_branches(s)}
        elif act == "rest":
            s.rest_remaining = max(0, s.rest_remaining - 1)
            heal = math.ceil(s.max_stamina * 0.7)
            s.stamina = min(s.max_stamina, s.stamina + heal)
            self._advance_week(s)
        return 0.0

    def _handle_work_choice(self, s: NIAState, choice: ActionChoice) -> None:
        job = choice.payload
        s.stamina = max(0, min(s.max_stamina, s.stamina + job["stamina_delta"]))
        attr_idx = job["attr_idx"]
        gain = math.floor(job["param_gain"] * (1.0 + s.config.param_bonuses[attr_idx] / 100.0))
        s.params[attr_idx] = min(s.config.max_param, s.params[attr_idx] + gain)
        great = self.rng.random() < (s.runtime_great_success_rate + (0.20 if s.week >= 18 else 0.0))
        votes_gain = int(round(job["votes"] * (1.30 if great else 1.0)))
        s.votes += votes_gain
        s.p_points += job["p_points"]
        if job.get("grant_card"):
            s.reward_queue.append({"type": "card_draft", "upgraded_prob": 0.65 if job["stamina_delta"] < 0 else 0.2, "can_reroll": True})
        if job.get("grant_drink"):
            s.reward_queue.append({"type": "drink", "drink_id": self.rng.choice(self._drink_pool)})
        self._dispatch_reward_queue(s)

    def _handle_event_choice(self, s: NIAState, choice: ActionChoice) -> None:
        b = choice.payload
        s.p_points = max(0, s.p_points - b.get("p_cost", 0) + b.get("p_gain", 0))
        s.stamina = max(0, min(s.max_stamina, s.stamina + b.get("stamina_delta", 0)))
        if b.get("param_gain", 0) > 0:
            attr_idx = b.get("attr_idx", 0)
            s.params[attr_idx] = min(s.config.max_param, s.params[attr_idx] + b["param_gain"])
        s.votes += b.get("votes_gain", 0)
        if b.get("edit_op"):
            s.reward_queue.append({"type": "card_edit", "op": b["edit_op"], "optional": True})
        if b.get("grant_card"):
            s.reward_queue.append({"type": "card_draft", "upgraded_prob": 0.25, "can_reroll": True})
        if b.get("grant_drink"):
            s.reward_queue.append({"type": "drink", "drink_id": self.rng.choice(self._drink_pool)})
        if b.get("add_trouble"):
            s.deck.append(CardInstance("trouble_sleepy"))
        self._dispatch_reward_queue(s)

    def _handle_shop_menu(self, s: NIAState, choice: ActionChoice) -> None:
        if choice.kind == "ctrl_leave":
            self._advance_week(s)
            return
        if choice.kind == "shop_card":
            item = s.ctx["cards"][choice.payload["idx"]]
            item["sold"] = True
            s.p_points -= item["price"]
            self._acquire_card(s, item["card"])
        elif choice.kind == "shop_drink":
            item = s.ctx["drinks"][choice.payload["idx"]]
            item["sold"] = True
            s.p_points -= item["price"]
            self._acquire_drink(s, item["drink_id"], return_to_shop=True)
        elif choice.kind == "shop_upgrade":
            s.p_points -= choice.payload["price"]
            s.ctx["can_upgrade"] = False
            shop_ctx = s.ctx
            s.phase = Phase.CARD_EDIT
            s.ctx = {
                "op": "upgrade",
                "eligible_indices": self._eligible_edit_indices(s, "upgrade"),
                "optional": False,
                "return_phase": Phase.SHOP_MENU,
                "saved_shop_ctx": shop_ctx,
            }
        elif choice.kind == "shop_delete":
            s.p_points -= choice.payload["price"]
            s.ctx["can_delete"] = False
            shop_ctx = s.ctx
            s.phase = Phase.CARD_EDIT
            s.ctx = {
                "op": "delete",
                "eligible_indices": self._eligible_edit_indices(s, "delete"),
                "optional": False,
                "return_phase": Phase.SHOP_MENU,
                "saved_shop_ctx": shop_ctx,
            }

    def _handle_special_guidance(self, s: NIAState, choice: ActionChoice) -> None:
        if choice.kind == "ctrl_leave":
            if choice.payload.get("cancel_pick"):
                s.ctx["selected_card_idx"] = None
                s.ctx["cust_options"] = []
                return
            self._advance_week(s)
            return

        if choice.kind == "guidance_pick_card":
            idx = choice.payload["deck_idx"]
            s.ctx["selected_card_idx"] = idx
            # 随机抽出 3 个定制词条候选
            k = min(3, len(self.customize_options))
            s.ctx["cust_options"] = self.rng.sample(self.customize_options, k)
            return

        if choice.kind == "guidance_apply_cust":
            idx = choice.payload["deck_idx"]
            opt: CustomizeOption = choice.payload["option"]
            s.p_points -= opt.p_cost
            self._append_customize(s.deck[idx], opt.customize_id)
            s.ctx["remaining_slots"] -= 1
            s.ctx["selected_card_idx"] = None
            s.ctx["cust_options"] = []
            if s.ctx["remaining_slots"] <= 0:
                self._advance_week(s)

    def _handle_audition_tier(self, s: NIAState, choice: ActionChoice) -> float:
        spec: AuditionStageSpec = choice.payload["spec"]
        res = self.evaluator.run_audition(s, spec, self.rng)

        # 失败重试机制（最多 3 次）
        while not res.passed and s.audition_retries_left > 0:
            s.audition_retries_left -= 1
            res = self.evaluator.run_audition(s, spec, self.rng)

        # 消耗掉试镜中使用的饮料
        for slot in sorted(set(res.used_drink_slots), reverse=True):
            if 0 <= slot < len(s.drinks):
                s.drinks.pop(slot)
        s.stamina = res.stamina_after

        if not res.passed:
            s.failed = True
            s.phase = Phase.TERMINAL
            s.ctx = {"last_audition": {"stage": spec.stage_key, "scores": res.scores, "passed": False}}
            return 0.0

        # 精确结算 NIA MASTER 三维增量与投票增量
        new_params, gained_votes = resolve_nia_audition(
            params=s.params,
            scores=res.scores,
            stage=spec.stage_key,
            param_order=s.config.param_order,
            balance=s.config.balance,
            param_bonuses=s.config.param_bonuses,
            challenge_bonus=s.config.challenge_param_bonus,
            affection=s.config.affection,
            max_param=s.config.max_param,
        )
        s.params = new_params
        s.votes += gained_votes
        s.audition_passed_count += 1
        s.p_points += 90 if s.week < 26 else 0

        if s.week >= 26:
            s.phase = Phase.TERMINAL
            s.ctx = {
                "last_audition": {
                    "stage": spec.stage_key,
                    "scores": res.scores,
                    "gained_votes": gained_votes,
                    "passed": True,
                }
            }
            return 0.0

        # 1/2 次试镜过关后回满一定体力 + 发放高稀有度选卡与饮料奖励
        s.stamina = min(s.max_stamina, s.stamina + math.ceil(s.max_stamina * 0.45))
        s.reward_queue.append({"type": "card_draft", "upgraded_prob": 0.45, "ssr_boost": True, "can_reroll": True})
        s.reward_queue.append({"type": "drink", "drink_id": self.rng.choice(self._drink_pool)})
        self._dispatch_reward_queue(s)
        return 0.05 if self.reward_shaping else 0.0

    def _handle_card_draft(self, s: NIAState, choice: ActionChoice) -> None:
        if choice.kind == "ctrl_reroll":
            s.reroll_remaining -= 1
            s.ctx["candidates"] = self._sample_draft_cards(
                s,
                upgraded_prob=s.ctx.get("upgraded_prob", 0.15),
                ssr_boost=s.ctx.get("ssr_boost", False),
            )
            return
        if choice.kind == "draft_card":
            self._acquire_card(s, choice.payload["card"])
        # ctrl_skip 或拿卡完成后继续分发队列
        self._dispatch_reward_queue(s)

    def _handle_card_edit(self, s: NIAState, choice: ActionChoice) -> None:
        ret_phase = s.ctx.get("return_phase")
        saved_shop = s.ctx.get("saved_shop_ctx")
        if choice.kind == "edit_card":
            idx = choice.payload["deck_idx"]
            op = choice.payload["op"]
            if op == "upgrade":
                s.deck[idx].upgrade = 1
            elif op == "delete":
                s.deck.pop(idx)
            elif op == "copy":
                self._acquire_card(s, copy.deepcopy(s.deck[idx]))
            elif op == "change":
                new_card = self._sample_draft_cards(s, upgraded_prob=0.25, count=1)[0]
                s.deck[idx] = new_card

        if ret_phase == Phase.SHOP_MENU and saved_shop is not None:
            s.phase = Phase.SHOP_MENU
            s.ctx = saved_shop
        else:
            self._dispatch_reward_queue(s)

    def _handle_drink_manage(self, s: NIAState, choice: ActionChoice) -> None:
        ret_phase = s.ctx.get("return_phase")
        saved_shop = s.ctx.get("saved_shop_ctx")
        if choice.kind == "drink_replace":
            s.drinks[choice.payload["slot_idx"]] = choice.payload["new_drink_id"]
        if ret_phase == Phase.SHOP_MENU and saved_shop is not None:
            s.phase = Phase.SHOP_MENU
            s.ctx = saved_shop
        else:
            self._dispatch_reward_queue(s)

    # ------------------------------------------------------------------ 队列与周推进辅助
    def _acquire_card(self, s: NIAState, card: CardInstance) -> None:
        s.deck.append(copy.deepcopy(card))
        s.cards_acquired_count += 1
        # NIA 钥匙扣效果：每获得 2 张技能卡 +3000 粉丝投票
        if "nia_keychain" in s.p_items and s.cards_acquired_count % 2 == 0:
            s.votes += s.config.keychain_votes_per_2_cards

    def _acquire_drink(self, s: NIAState, drink_id: str, return_to_shop: bool = False) -> None:
        if len(s.drinks) < self.MAX_DRINKS:
            s.drinks.append(drink_id)
            return
        saved = s.ctx if return_to_shop else None
        s.phase = Phase.DRINK_MANAGE
        s.ctx = {
            "new_drink_id": drink_id,
            "return_phase": Phase.SHOP_MENU if return_to_shop else None,
            "saved_shop_ctx": saved,
        }

    def _dispatch_reward_queue(self, s: NIAState) -> None:
        while s.reward_queue:
            item = s.reward_queue.pop(0)
            rtype = item["type"]
            if rtype == "card_draft":
                s.phase = Phase.CARD_DRAFT
                s.ctx = {
                    "candidates": self._sample_draft_cards(
                        s,
                        upgraded_prob=item.get("upgraded_prob", 0.15),
                        ssr_boost=item.get("ssr_boost", False),
                    ),
                    "can_reroll": item.get("can_reroll", True),
                    "upgraded_prob": item.get("upgraded_prob", 0.15),
                    "ssr_boost": item.get("ssr_boost", False),
                }
                return
            if rtype == "card_edit":
                op = item["op"]
                eligible = self._eligible_edit_indices(s, op)
                if not eligible:
                    continue
                s.phase = Phase.CARD_EDIT
                s.ctx = {"op": op, "eligible_indices": eligible, "optional": item.get("optional", True)}
                return
            if rtype == "drink":
                if len(s.drinks) < self.MAX_DRINKS:
                    s.drinks.append(item["drink_id"])
                    continue
                s.phase = Phase.DRINK_MANAGE
                s.ctx = {"new_drink_id": item["drink_id"], "return_phase": None, "saved_shop_ctx": None}
                return

        self._advance_week(s)

    def _advance_week(self, s: NIAState) -> None:
        # 模拟支援卡随机事件（轻度属性/P点/回体福利，受领域随机化控制）
        if s.week < 26 and self.rng.random() < s.runtime_support_event_rate:
            attr_idx = self.rng.randrange(3)
            s.params[attr_idx] = min(s.config.max_param, s.params[attr_idx] + self.rng.randint(15, 35))
            s.p_points += self.rng.randint(10, 25)

        s.week += 1
        if s.week > 26:
            s.phase = Phase.TERMINAL
            s.ctx = {}
            return
        self._prepare_week(s)

    def _prepare_week(self, s: NIAState) -> None:
        sched = NIA_MASTER_WEEK_SCHEDULE[s.week]
        if s.week in AUDITION_TIERS_BY_WEEK:
            s.phase = Phase.AUDITION_TIER
            s.ctx = {"tiers": AUDITION_TIERS_BY_WEEK[s.week]}
            return
        s.phase = Phase.WEEK_ACTION
        sp_flags = {
            "vo": self.rng.random() < s.runtime_sp_rate,
            "da": self.rng.random() < s.runtime_sp_rate,
            "vi": self.rng.random() < s.runtime_sp_rate,
        }
        s.ctx = {"options": list(sched), "sp_flags": sp_flags}

    # ------------------------------------------------------------------ 采样器辅助
    def _eligible_edit_indices(self, s: NIAState, op: str) -> List[int]:
        res: List[int] = []
        for idx, card in enumerate(s.deck):
            spec = self.catalog[card.card_id]
            if op == "upgrade" and spec.upgradable and card.upgrade == 0:
                res.append(idx)
            elif op == "delete" and spec.deletable:
                res.append(idx)
            elif op == "change" and spec.deletable:
                res.append(idx)
            elif op == "copy" and spec.category != "trouble" and "intrinsic" not in spec.tags:
                res.append(idx)
        return res

    @staticmethod
    def _append_customize(card: CardInstance, customize_id: str) -> None:
        for i, (cid, cnt) in enumerate(card.customizes):
            if cid == customize_id:
                card.customizes[i] = (cid, cnt + 1)
                return
        card.customizes.append((customize_id, 1))

    def _work_base_votes(self, week: int) -> int:
        if week <= 8:
            return 2800
        if week <= 16:
            return 5200
        return 8200

    def _sample_work_jobs(self, s: NIAState) -> List[Dict[str, Any]]:
        base_v = self._work_base_votes(s.week)
        base_p = 45 if s.week <= 8 else (70 if s.week <= 16 else 95)
        attrs = self.rng.sample([0, 1, 2], 3)
        return [
            {
                "name": f"稳健营业(回体+{['Vo','Da','Vi'][attrs[0]]})",
                "attr_idx": attrs[0],
                "param_gain": int(base_p * 0.75),
                "votes": int(base_v * 0.90),
                "stamina_delta": 3,
                "p_points": 55,
                "grant_card": False,
                "grant_drink": True,
            },
            {
                "name": f"高收益营业(扣体+{['Vo','Da','Vi'][attrs[1]]}+选卡)",
                "attr_idx": attrs[1],
                "param_gain": int(base_p * 1.25),
                "votes": int(base_v * 1.25),
                "stamina_delta": -5,
                "p_points": 35,
                "grant_card": True,
                "grant_drink": False,
            },
            {
                "name": f"人气营业(扣体+高票+{['Vo','Da','Vi'][attrs[2]]})",
                "attr_idx": attrs[2],
                "param_gain": int(base_p * 0.95),
                "votes": int(base_v * 1.55),
                "stamina_delta": -4,
                "p_points": 40,
                "grant_card": False,
                "grant_drink": False,
            },
        ]

    def _sample_shop(self, s: NIAState) -> Dict[str, Any]:
        cards = self._sample_draft_cards(s, upgraded_prob=0.25, count=4)
        card_items = [
            {
                "card": c,
                "price": max(30, int(round(self.catalog[c.card_id].shop_price * s.runtime_price_scale))),
                "sold": False,
            }
            for c in cards
        ]
        drink_ids = [self.rng.choice(self._drink_pool) for _ in range(3)]
        drink_items = [
            {
                "drink_id": d,
                "price": max(30, int(round(self.drinks[d].shop_price * s.runtime_price_scale))),
                "sold": False,
            }
            for d in drink_ids
        ]
        return {
            "cards": card_items,
            "drinks": drink_items,
            "can_upgrade": True,
            "can_delete": True,
            "upgrade_price": int(round(self.SHOP_UPGRADE_COST * s.runtime_price_scale)),
            "delete_price": int(round(self.SHOP_DELETE_BASE_COST * s.runtime_price_scale)),
        }

    def _sample_outing_branches(self, s: NIAState) -> List[Dict[str, Any]]:
        heal = math.ceil(s.max_stamina * 0.45)
        return [
            {"name": "免费散步(回体+少量P点)", "stamina_delta": heal, "p_gain": 25},
            {"name": "花50P删卡+回体", "p_cost": 50, "stamina_delta": heal // 2, "edit_op": "delete"},
            {"name": "花40P变换卡+少量票", "p_cost": 40, "stamina_delta": heal // 2, "votes_gain": 1800, "edit_op": "change"},
        ]

    def _sample_activity_branches(self, s: NIAState) -> List[Dict[str, Any]]:
        return [
            {"name": "拿P点+选卡", "p_gain": 65, "grant_card": True, "stamina_delta": 2},
            {"name": "拿饮料+属性", "p_gain": 35, "param_gain": 40, "attr_idx": self.rng.randrange(3), "grant_drink": True},
            {"name": "复制一张牌(带1张障碍风险)", "p_gain": 20, "edit_op": "copy", "add_trouble": self.rng.random() < 0.25},
        ]

    def _sample_draft_cards(
        self,
        s: NIAState,
        upgraded_prob: float = 0.15,
        ssr_boost: bool = False,
        count: int = 3,
    ) -> List[CardInstance]:
        # 稀有度权重随周数上升
        ssr_w = (4.5 if ssr_boost else 1.2) * (1.0 + s.week / 14.0)
        sr_w = 3.0 + s.week / 12.0
        r_w = 4.0
        rarity_weights = {"SSR": ssr_w, "SR": sr_w, "R": r_w, "N": 1.0}
        weights = [rarity_weights.get(self.catalog[cid].rarity, 1.0) for cid in self._draft_pool]

        chosen: List[str] = []
        pool = list(self._draft_pool)
        w = list(weights)
        for _ in range(min(count, len(pool))):
            pick_idx = self.rng.choices(range(len(pool)), weights=w, k=1)[0]
            chosen.append(pool.pop(pick_idx))
            w.pop(pick_idx)

        return [
            CardInstance(cid, upgrade=1 if self.rng.random() < upgraded_prob else 0)
            for cid in chosen
        ]

    def _build_info(self) -> Dict[str, Any]:
        s = self.state
        assert s is not None
        info: Dict[str, Any] = {
            "week": s.week,
            "phase": Phase(s.phase).name,
            "params": tuple(s.params),
            "votes": s.votes,
            "stamina": s.stamina,
            "p_points": s.p_points,
            "deck_size": len(s.deck),
            "step_count": self.step_count,
        }
        if s.phase == Phase.TERMINAL:
            info["failed"] = s.failed
            info["evaluation"] = nia_final_evaluation(s.params, s.votes)
        return info

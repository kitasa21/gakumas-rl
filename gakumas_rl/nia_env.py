"""N.I.A MASTER 外层养成 10 状态原子决策无头模拟器（官方全量 935 卡池版）。

核心升级：
- 全面接入官方 gakumas-data (935 技能卡 / 111 定制词条 / 28 饮料 / 537 P道具 / 168 P偶像)；
- 真实还原强化(+)解锁定制词条、重複不可 (unique=TRUE) 过滤、定制词条多级定价 (40P/70P)；
- 支持单偶像专精训练，或通过 RunConfig(random_plan="all") 跨全流派全偶像泛化训练。
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional, Tuple

from .catalog import GameCatalog, RealCustomizeSpec, get_catalog
from .config import (
    AUDITION_TIERS_BY_WEEK,
    AuditionStageSpec,
    NIA_MASTER_WEEK_SCHEDULE,
    RunConfig,
    lesson_base_gain,
    lesson_stamina_cost,
)
from .evaluator import BattleEvaluator, HeuristicSurrogateEvaluator
from .formulas import nia_final_evaluation, resolve_nia_audition

TROUBLE_SLEEPY_ID = 23  # 眠気


class Phase(IntEnum):
    WEEK_ACTION = 0  # 周主行动选择
    WORK_CHOICE = 1  # 营业 3 选 1
    EVENT_CHOICE = 2  # 外出/活动/支援卡事件多选一
    SHOP_MENU = 3  # 商谈货架交互（买卡/买饮料/强化1次/删卡1次）
    SPECIAL_GUIDANCE = 4  # NIA 特别指导（MASTER 最多 2 次：强化未强化卡或给 + 卡附加真实定制词条）
    AUDITION_TIER = 5  # 第 9/17/26 周选择试镜舞台档位
    CARD_DRAFT = 6  # 技能卡 3 选 1（含重抽/跳过）
    CARD_EDIT = 7  # 对牌库卡执行：强化 / 删除 / 变换 / 复制
    DRINK_MANAGE = 8  # 饮料满 3 瓶时的取舍
    TERMINAL = 9  # 终局


@dataclass
class CardInstance:
    """真实技能卡实例：card_id 为 skill_cards.csv 中的整数 ID（基础版与 + 强化版各有真实 ID）。"""

    card_id: int
    customizes: List[Tuple[int, int]] = field(default_factory=list)  # [(customize_id, level)]

    def key(self) -> Tuple[Any, ...]:
        return (self.card_id, tuple(self.customizes))

    def customize_count(self) -> int:
        return sum(lv for _, lv in self.customizes)

    def level_of(self, cust_id: int) -> int:
        for cid, lv in self.customizes:
            if cid == cust_id:
                return lv
        return 0


@dataclass
class ActionChoice:
    """单个原子合法动作的结构化描述，供 Encoder 与 Rule Bot 共同消费。"""

    kind: str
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
    p_items: List[int] = field(default_factory=list)  # 官方 p_items.csv 整数 ID（含偶像固有道具）
    has_nia_keychain: bool = True
    drinks: List[int] = field(default_factory=list)  # 官方 p_drinks.csv 整数 ID
    cards_acquired_count: int = 0
    guidance_used_total: int = 0
    audition_retries_left: int = 3
    audition_passed_count: int = 0
    failed: bool = False
    reward_queue: List[Dict[str, Any]] = field(default_factory=list)
    ctx: Dict[str, Any] = field(default_factory=dict)
    runtime_sp_rate: float = 0.38
    runtime_great_success_rate: float = 0.30
    runtime_support_event_rate: float = 0.25
    runtime_price_scale: float = 1.0


class NIAEnv:
    """N.I.A MASTER 外层养成无头环境（接入官方全量卡池）。"""

    MAX_DRINKS = 3
    MAX_GUIDANCE_SLOTS_MASTER = 2
    MAX_CARD_CUSTOMIZES = 2
    GUIDANCE_UPGRADE_COST = 70
    SHOP_UPGRADE_COST = 75
    SHOP_DELETE_BASE_COST = 60

    def __init__(
        self,
        config: Optional[RunConfig] = None,
        evaluator: Optional[BattleEvaluator] = None,
        catalog: Optional[GameCatalog] = None,
        reward_shaping: bool = True,
        fail_penalty: float = 0.5,
    ) -> None:
        self.catalog = catalog or get_catalog()
        self.config = config or RunConfig()
        self.evaluator = evaluator or HeuristicSurrogateEvaluator(catalog=self.catalog)
        self.reward_shaping = reward_shaping
        self.fail_penalty = float(fail_penalty)
        self.rng = random.Random()
        self.state: Optional[NIAState] = None
        self.step_count = 0

        # 预建按流派的 SSR P偶像列表（用于 random_plan 泛化训练）
        self._ssr_p_idols_by_plan: Dict[str, List[int]] = {"sense": [], "logic": [], "anomaly": [], "all": []}
        for pid, spec in self.catalog.p_idols.items():
            if spec.rarity == "SSR" and spec.plan in ("sense", "logic", "anomaly"):
                self._ssr_p_idols_by_plan[spec.plan].append(pid)
                self._ssr_p_idols_by_plan["all"].append(pid)

        self._draft_pool: List[int] = []
        self._drink_pool: List[int] = []
        self._refresh_pools(self.config)

    def _refresh_pools(self, cfg: RunConfig) -> None:
        self._draft_pool = self.catalog.draft_pool_for_plan(cfg.plan, max_plv=cfg.max_plv)
        self._drink_pool = self.catalog.drink_pool_for_plan(cfg.plan, max_plv=cfg.max_plv)

    def clone(self) -> "NIAEnv":
        copied = NIAEnv(
            config=copy.deepcopy(self.config),
            evaluator=self.evaluator,
            catalog=self.catalog,
            reward_shaping=self.reward_shaping,
            fail_penalty=self.fail_penalty,
        )
        copied.rng = random.Random()
        copied.rng.setstate(self.rng.getstate())
        copied.state = copy.deepcopy(self.state)
        copied.step_count = self.step_count
        if copied.state is not None:
            copied._refresh_pools(copied.state.config)
        return copied

    def reset(self, seed: Optional[int] = None) -> Tuple[NIAState, Dict[str, Any]]:
        if seed is not None:
            self.rng.seed(seed)

        cfg = copy.deepcopy(self.config)
        if cfg.random_plan in self._ssr_p_idols_by_plan:
            candidates = self._ssr_p_idols_by_plan[cfg.random_plan]
            if candidates:
                cfg.apply_p_idol(self.rng.choice(candidates))
        self._refresh_pools(cfg)

        dr = cfg.domain_rand
        sp_rate = self.rng.uniform(*dr.sp_rate_range) if dr.enabled else sum(dr.sp_rate_range) / 2.0
        gs_rate = self.rng.uniform(*dr.work_great_success_range) if dr.enabled else sum(dr.work_great_success_range) / 2.0
        se_rate = self.rng.uniform(*dr.support_event_rate_range) if dr.enabled else sum(dr.support_event_rate_range) / 2.0
        price_scale = self.rng.uniform(1.0 - dr.shop_price_jitter, 1.0 + dr.shop_price_jitter) if dr.enabled else 1.0

        starter_ids = self.catalog.starter_deck_for_p_idol(cfg.p_idol_id)
        sig_item = self.catalog.signature_p_item_for_p_idol(cfg.p_idol_id)
        p_items = [sig_item] if sig_item is not None else []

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
            deck=[CardInstance(cid) for cid in starter_ids],
            p_items=p_items,
            has_nia_keychain=True,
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
        order = s.config.param_order
        for aud_week in (9, 17, 26):
            if s.week <= aud_week:
                tiers = AUDITION_TIERS_BY_WEEK[aud_week]
                unlocked = [t for t in tiers if s.votes >= t.min_votes]
                chosen = unlocked[-1] if unlocked else tiers[0]
                return chosen.for_param_order(order)
        return AUDITION_TIERS_BY_WEEK[26][-1].for_param_order(order)

    def _card_guidance_options(self, s: NIAState, card: CardInstance) -> List[Dict[str, Any]]:
        """返回某张牌在特别指导中当前买得起的真实操作（未强化卡可强化，+ 卡可附加真实定制词条）。"""
        spec = self.catalog.cards[card.card_id]
        opts: List[Dict[str, Any]] = []
        if not spec.upgraded:
            if spec.upgradable and s.p_points >= self.GUIDANCE_UPGRADE_COST:
                preview = CardInstance(spec.upgraded_id, copy.deepcopy(card.customizes))
                opts.append(
                    {
                        "mode": "upgrade",
                        "name": f"强化->{self.catalog.cards[spec.upgraded_id].name}",
                        "price": self.GUIDANCE_UPGRADE_COST,
                        "preview_card": preview,
                    }
                )
            return opts

        if card.customize_count() >= self.MAX_CARD_CUSTOMIZES:
            return opts

        for cspec in self.catalog.available_customizations_for(card.card_id):
            cur_lv = card.level_of(cspec.id)
            price = cspec.price_for_next_level(cur_lv)
            if price is not None and s.p_points >= price:
                preview = copy.deepcopy(card)
                self._append_customize(preview, cspec.id)
                opts.append(
                    {
                        "mode": "customize",
                        "option": cspec,
                        "name": f"{cspec.name}(Lv{cur_lv + 1})",
                        "price": price,
                        "preview_card": preview,
                    }
                )
        return opts

    def legal_actions(self) -> List[ActionChoice]:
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
                    actions.append(ActionChoice(kind="week_action", label="商谈", payload={"action_type": "shop"}))
                elif opt == "guidance":
                    actions.append(ActionChoice(kind="week_action", label="特别指导", payload={"action_type": "guidance"}))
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
                        ActionChoice(kind="week_action", label="活动/差入れ", payload={"action_type": "activity", "est_p_points": 65})
                    )
                elif opt == "rest":
                    heal = math.ceil(s.max_stamina * 0.7)
                    actions.append(
                        ActionChoice(kind="week_action", label="休息", payload={"action_type": "rest", "est_stamina_delta": heal})
                    )

        elif s.phase == Phase.WORK_CHOICE:
            for idx, job in enumerate(s.ctx["jobs"]):
                actions.append(ActionChoice(kind="work", label=job["name"], payload={"idx": idx, **job}))

        elif s.phase == Phase.EVENT_CHOICE:
            for idx, branch in enumerate(s.ctx["branches"]):
                actions.append(ActionChoice(kind="event", label=branch["name"], payload={"idx": idx, **branch}))

        elif s.phase == Phase.SHOP_MENU:
            owned_unique_bases = self._owned_unique_base_ids(s)
            for idx, item in enumerate(s.ctx["cards"]):
                spec = self.catalog.cards[item["card"].card_id]
                if (
                    not item["sold"]
                    and s.p_points >= item["price"]
                    and not (spec.unique and spec.base_id in owned_unique_bases)
                ):
                    actions.append(
                        ActionChoice(
                            kind="shop_card",
                            label=f"买卡:{spec.name}({item['price']}P)",
                            payload={"idx": idx, "card": item["card"], "price": item["price"]},
                        )
                    )
            for idx, item in enumerate(s.ctx["drinks"]):
                if not item["sold"] and s.p_points >= item["price"]:
                    dname = self.catalog.drinks[item["drink_id"]].name
                    actions.append(
                        ActionChoice(
                            kind="shop_drink",
                            label=f"买饮料:{dname}({item['price']}P)",
                            payload={"idx": idx, "drink_id": item["drink_id"], "price": item["price"]},
                        )
                    )
            upg_cost = s.ctx["upgrade_price"]
            if s.ctx["can_upgrade"] and s.p_points >= upg_cost and self._eligible_edit_indices(s, "upgrade"):
                actions.append(ActionChoice(kind="shop_upgrade", label=f"商店强化({upg_cost}P)", payload={"price": upg_cost}))
            del_cost = s.ctx["delete_price"]
            if s.ctx["can_delete"] and s.p_points >= del_cost and self._eligible_edit_indices(s, "delete"):
                actions.append(ActionChoice(kind="shop_delete", label=f"商店删卡({del_cost}P)", payload={"price": del_cost}))
            actions.append(ActionChoice(kind="ctrl_leave", label="离开商店", payload={}))

        elif s.phase == Phase.SPECIAL_GUIDANCE:
            sel_idx = s.ctx.get("selected_card_idx")
            if sel_idx is None:
                if s.ctx["remaining_slots"] > 0:
                    excluded = s.ctx.get("excluded_card_indices", set())
                    for idx, card in enumerate(s.deck):
                        if idx not in excluded and self._card_guidance_options(s, card):
                            actions.append(
                                ActionChoice(
                                    kind="guidance_pick_card",
                                    label=f"指导:{self.catalog.cards[card.card_id].name}[{idx}]",
                                    payload={"deck_idx": idx},
                                )
                            )
                actions.append(ActionChoice(kind="ctrl_leave", label="结束特别指导", payload={}))
            else:
                for opt_idx, gopt in enumerate(s.ctx["guidance_options"]):
                    actions.append(
                        ActionChoice(
                            kind="guidance_apply_cust",
                            label=f"{gopt['name']}({gopt['price']}P)",
                            payload={
                                "deck_idx": sel_idx,
                                "opt_idx": opt_idx,
                                **gopt,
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
                actions.append(ActionChoice(kind="audition_tier", label=f"试镜:{spec.display_name}", payload={"tier_idx": idx, "spec": spec}))

        elif s.phase == Phase.CARD_DRAFT:
            for idx, card in enumerate(s.ctx["candidates"]):
                actions.append(
                    ActionChoice(
                        kind="draft_card",
                        label=f"拿卡:{self.catalog.cards[card.card_id].name}",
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
                        label=f"{op}:{self.catalog.cards[s.deck[idx].card_id].name}[{idx}]",
                        payload={"deck_idx": idx, "op": op},
                    )
                )
            if s.ctx.get("optional", True) or not actions:
                actions.append(ActionChoice(kind="ctrl_leave", label="取消操作", payload={}))

        elif s.phase == Phase.DRINK_MANAGE:
            new_drink = s.ctx["new_drink_id"]
            new_name = self.catalog.drinks[new_drink].name
            for slot_idx, old_id in enumerate(s.drinks):
                old_name = self.catalog.drinks[old_id].name
                actions.append(
                    ActionChoice(
                        kind="drink_replace",
                        label=f"替换槽{slot_idx}({old_name}->{new_name})",
                        payload={"slot_idx": slot_idx, "new_drink_id": new_drink},
                    )
                )
            actions.append(
                ActionChoice(
                    kind="ctrl_skip",
                    label=f"放弃新饮料({new_name})",
                    payload={"new_drink_id": new_drink},
                )
            )

        return actions

    def step(self, action_idx: int) -> Tuple[NIAState, float, bool, bool, Dict[str, Any]]:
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
                reward -= self.fail_penalty
            else:
                eval_res = nia_final_evaluation(s.params, s.votes)
                reward += float(eval_res["score"]) / 25000.0

        return s, float(reward), terminated, False, self._build_info()

    # ------------------------------------------------------------------ 各阶段转移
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
                "guidance_options": [],
                "excluded_card_indices": set(),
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
        s.votes += int(round(job["votes"] * (1.30 if great else 1.0)))
        s.p_points += job["p_points"]
        if job.get("grant_card"):
            s.reward_queue.append(
                {"type": "card_draft", "upgraded_prob": 0.65 if job["stamina_delta"] < 0 else 0.2, "can_reroll": True}
            )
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
            s.deck.append(CardInstance(TROUBLE_SLEEPY_ID))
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
        elif choice.kind in ("shop_upgrade", "shop_delete"):
            op = "upgrade" if choice.kind == "shop_upgrade" else "delete"
            s.p_points -= choice.payload["price"]
            s.ctx["can_" + op] = False
            shop_ctx = s.ctx
            s.phase = Phase.CARD_EDIT
            s.ctx = {
                "op": op,
                "eligible_indices": self._eligible_edit_indices(s, op),
                "optional": False,
                "return_phase": Phase.SHOP_MENU,
                "saved_shop_ctx": shop_ctx,
            }

    def _handle_special_guidance(self, s: NIAState, choice: ActionChoice) -> None:
        if choice.kind == "ctrl_leave":
            if choice.payload.get("cancel_pick"):
                # 取消选卡后排除该卡，防止贪婪策略在 选卡 <-> 取消 之间无限死循环
                sel = s.ctx.get("selected_card_idx")
                if sel is not None:
                    s.ctx.setdefault("excluded_card_indices", set()).add(sel)
                s.ctx["selected_card_idx"] = None
                s.ctx["guidance_options"] = []
                return
            self._advance_week(s)
            return

        if choice.kind == "guidance_pick_card":
            idx = choice.payload["deck_idx"]
            s.ctx["selected_card_idx"] = idx
            s.ctx["guidance_options"] = self._card_guidance_options(s, s.deck[idx])
            return

        if choice.kind == "guidance_apply_cust":
            idx = choice.payload["deck_idx"]
            s.p_points -= choice.payload["price"]
            s.deck[idx] = copy.deepcopy(choice.payload["preview_card"])
            s.ctx["remaining_slots"] -= 1
            s.ctx["selected_card_idx"] = None
            s.ctx["guidance_options"] = []
            if s.ctx["remaining_slots"] <= 0:
                self._advance_week(s)

    def _handle_audition_tier(self, s: NIAState, choice: ActionChoice) -> float:
        spec: AuditionStageSpec = choice.payload["spec"]
        res = self.evaluator.run_audition(s, spec, self.rng)

        while not res.passed and s.audition_retries_left > 0:
            s.audition_retries_left -= 1
            res = self.evaluator.run_audition(s, spec, self.rng)

        for slot in sorted(set(res.used_drink_slots), reverse=True):
            if 0 <= slot < len(s.drinks):
                s.drinks.pop(slot)
        s.stamina = res.stamina_after

        if not res.passed:
            s.failed = True
            s.phase = Phase.TERMINAL
            s.ctx = {"last_audition": {"stage": spec.stage_key, "scores": res.scores, "passed": False}}
            return 0.0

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
        self._dispatch_reward_queue(s)

    def _handle_card_edit(self, s: NIAState, choice: ActionChoice) -> None:
        ret_phase = s.ctx.get("return_phase")
        saved_shop = s.ctx.get("saved_shop_ctx")
        if choice.kind == "edit_card":
            idx = choice.payload["deck_idx"]
            op = choice.payload["op"]
            if op == "upgrade":
                upg_id = self.catalog.cards[s.deck[idx].card_id].upgraded_id
                if upg_id is not None:
                    s.deck[idx].card_id = upg_id
            elif op == "delete":
                s.deck.pop(idx)
            elif op == "copy":
                self._acquire_card(s, copy.deepcopy(s.deck[idx]))
            elif op == "change":
                new_cards = self._sample_draft_cards(s, upgraded_prob=0.25, count=1)
                if new_cards:
                    s.deck[idx] = new_cards[0]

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

    # ------------------------------------------------------------------ 内部辅助
    def _owned_unique_base_ids(self, s: NIAState) -> set:
        return {self.catalog.cards[c.card_id].base_id for c in s.deck if self.catalog.cards[c.card_id].unique}

    def _acquire_card(self, s: NIAState, card: CardInstance) -> None:
        s.deck.append(copy.deepcopy(card))
        s.cards_acquired_count += 1
        if s.has_nia_keychain and s.cards_acquired_count % 2 == 0:
            s.votes += s.config.keychain_votes_per_2_cards

    def _acquire_drink(self, s: NIAState, drink_id: int, return_to_shop: bool = False) -> None:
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
                cands = self._sample_draft_cards(
                    s,
                    upgraded_prob=item.get("upgraded_prob", 0.15),
                    ssr_boost=item.get("ssr_boost", False),
                )
                if not cands:
                    continue
                s.phase = Phase.CARD_DRAFT
                s.ctx = {
                    "candidates": cands,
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
            order = s.config.param_order
            s.ctx = {"tiers": tuple(t.for_param_order(order) for t in AUDITION_TIERS_BY_WEEK[s.week])}
            return
        s.phase = Phase.WEEK_ACTION
        sp_flags = {
            "vo": self.rng.random() < s.runtime_sp_rate,
            "da": self.rng.random() < s.runtime_sp_rate,
            "vi": self.rng.random() < s.runtime_sp_rate,
        }
        s.ctx = {"options": list(sched), "sp_flags": sp_flags}

    def _eligible_edit_indices(self, s: NIAState, op: str) -> List[int]:
        res: List[int] = []
        for idx, card in enumerate(s.deck):
            spec = self.catalog.cards[card.card_id]
            if op == "upgrade" and spec.upgradable:
                res.append(idx)
            elif op == "delete" and spec.deletable:
                res.append(idx)
            elif op == "change" and spec.deletable:
                res.append(idx)
            elif op == "copy" and spec.category != "trouble" and (not spec.unique) and spec.source_type != "pIdol":
                res.append(idx)
        return res

    @staticmethod
    def _append_customize(card: CardInstance, customize_id: int) -> None:
        for i, (cid, lv) in enumerate(card.customizes):
            if cid == customize_id:
                card.customizes[i] = (cid, lv + 1)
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
                "price": max(30, int(round(self.catalog.cards[c.card_id].shop_price * s.runtime_price_scale))),
                "sold": False,
            }
            for c in cards
        ]
        drink_ids = [self.rng.choice(self._drink_pool) for _ in range(3)]
        drink_items = [
            {
                "drink_id": d,
                "price": max(30, int(round(self.catalog.drinks[d].shop_price * s.runtime_price_scale))),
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
        owned_unique = self._owned_unique_base_ids(s)
        eligible = [
            cid
            for cid in self._draft_pool
            if not (self.catalog.cards[cid].unique and self.catalog.cards[cid].base_id in owned_unique)
        ]
        if not eligible:
            return []

        ssr_w = (4.5 if ssr_boost else 1.2) * (1.0 + s.week / 14.0)
        sr_w = 3.0 + s.week / 12.0
        r_w = 4.0
        rarity_weights = {"SSR": ssr_w, "SR": sr_w, "R": r_w, "N": 1.0}
        weights = [rarity_weights.get(self.catalog.cards[cid].rarity, 1.0) for cid in eligible]

        chosen: List[int] = []
        pool = list(eligible)
        w = list(weights)
        for _ in range(min(count, len(pool))):
            pick_idx = self.rng.choices(range(len(pool)), weights=w, k=1)[0]
            chosen.append(pool.pop(pick_idx))
            w.pop(pick_idx)

        out: List[CardInstance] = []
        for cid in chosen:
            spec = self.catalog.cards[cid]
            if spec.upgraded_id is not None and self.rng.random() < upgraded_prob:
                out.append(CardInstance(spec.upgraded_id))
            else:
                out.append(CardInstance(cid))
        return out

    def _build_info(self) -> Dict[str, Any]:
        s = self.state
        assert s is not None
        info: Dict[str, Any] = {
            "p_idol_id": s.config.p_idol_id,
            "plan": s.config.plan,
            "recommended_effect": s.config.recommended_effect,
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

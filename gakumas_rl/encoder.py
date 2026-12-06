"""外层 RL 特征编码器（全量官方 935 卡池 + 全 7 流派语义向量版）。

输出张量结构：
- g_num:  (42,) float32        全局战略连续特征（时间、三维缺口、足切り、票数、钥匙扣奇偶、战力雷达）
- g_cat:  (5,)  int64          全局离散特征（phase, plan, balance, next_aud_idx, stage）
- t_kind: (T,)  int64          Token 角色类别
- t_num:  (T, 32) float32      全 7 流派真实 DSL 语义特征向量（进程内缓存，零样本泛化新卡与新定制）
- t_ext:  (T, 18) float32      外层上下文扩展特征（价格、SP标记、预计属性/票数/体力增量等）
- t_rel:  (T, T) int64         8-bit 实体关系图掩码（bit0 道具触发、bit3 同流派联动、bit6 同基础卡重复、bit7 改造预览）
- a_tok:  (A,)  int64          合法动作指针
"""

from __future__ import annotations

import math
from enum import IntEnum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .catalog import GameCatalog, get_catalog
from .evaluator import BattleEvaluator
from .formulas import VOTE_RATING_TABLE
from .nia_env import ActionChoice, CardInstance, NIAEnv, NIAState, Phase

G_NUM_DIM = 42
G_CAT_DIM = 5
T_NUM_DIM = 32
T_EXT_DIM = 18
REL_BITS = 8


class TokenKind(IntEnum):
    GLOBAL_CLS = 0
    DECK_CARD = 1
    HELD_DRINK = 2
    HELD_P_ITEM = 3
    CAND_CARD = 4
    CAND_CUSTOMIZE = 5
    CAND_DRINK = 6
    ACTION_WEEK = 7
    ACTION_OPTION = 8
    ACTION_CTRL = 9


_PLAN_ID = {"free": 0, "sense": 1, "logic": 2, "anomaly": 3}
_BALANCE_ID = {"flat": 0, "skew": 1}
_STAGE_ID = {"melobang": 1, "galaxy": 2, "quartet": 3, "finale": 4}
_CAT_ID = {"active": 1.0, "mental": 2.0, "trouble": 3.0}
_RARITY_ID = {"N": 0.2, "R": 0.4, "SR": 0.7, "SSR": 1.0, "L": 1.0, "T": 0.0}
_WEEK_ACT_ID = {
    "lesson_vo": 0,
    "lesson_da": 1,
    "lesson_vi": 2,
    "work": 3,
    "shop": 4,
    "guidance": 5,
    "outing": 6,
    "activity": 7,
    "rest": 8,
}

# 跨卡联动对（用于 t_rel bit 3：同流派核心引擎 <-> 爆发/转分协同）
_SYNERGY_PAIRS = (
    ("good_cond", "direct_burst"),
    ("concentration", "direct_burst"),
    ("good_imp", "conv_imp"),
    ("motivation", "genki"),
    ("genki", "conv_genki"),
    ("strength", "preservation"),
    ("fp_charge", "fp_payoff"),
)


def slog(x: float) -> float:
    return math.copysign(math.log1p(abs(float(x))), float(x)) / 4.0


class OuterEncoder:
    """带进程内缓存的全卡池 Relational Token 编码器。"""

    def __init__(self, catalog: Optional[GameCatalog] = None) -> None:
        self.catalog = catalog or get_catalog()
        self._card_cache: Dict[Tuple[Any, ...], np.ndarray] = {}
        self._drink_cache: Dict[int, np.ndarray] = {}
        self._item_cache: Dict[int, np.ndarray] = {}

    def card_vec(self, card: CardInstance) -> np.ndarray:
        k = card.key()
        vec = self._card_cache.get(k)
        if vec is not None:
            return vec
        spec = self.catalog.cards[card.card_id]
        f = self.catalog.card_features(card.card_id, card.customizes)
        vec = np.array(
            [
                _CAT_ID.get(spec.category, 0.0) / 3.0,
                _RARITY_ID.get(spec.rarity, 0.0),
                _PLAN_ID.get(spec.plan, 0) / 3.0,
                1.0 if spec.upgraded else 0.0,
                card.customize_count() / 2.0,
                1.0 if spec.unique else 0.0,
                1.0 if spec.limit == 1 else 0.0,
                1.0 if spec.force_initial_hand else 0.0,
                1.0 if spec.source_type == "default" else 0.0,
                1.0 if spec.source_type == "pIdol" else 0.0,
                slog(f["stamina_cost"]),
                slog(f["buff_cost"]),
                slog(f["score"]),
                f["hits"] / 4.0,
                f["conv_imp"] / 4.0,
                f["conv_genki"] / 4.0,
                f["conv_charge"] / 4.0,
                slog(f["good_cond"]),
                slog(f["perfect_cond"]),
                slog(f["concentration"]),
                (f["conc_mult"] - 1.0) / 2.0,
                slog(f["good_imp"]),
                slog(f["motivation"]),
                slog(f["genki"]),
                slog(f["fp_charge"]),
                slog(f["enthusiasm"]),
                f["to_strength"],
                f["to_preserv"],
                f["hold_card"],
                f["full_power_payoff"],
                f["extra_action"],
                min(1.0, 0.35 * f["draw"] + 0.35 * f["cost_red"] + 0.5 * f["double_fx"] + f["score_buff"] + f["extend_turn"]),
            ],
            dtype=np.float32,
        )
        assert vec.shape == (T_NUM_DIM,)
        self._card_cache[k] = vec
        return vec

    def drink_vec(self, drink_id: int) -> np.ndarray:
        vec = self._drink_cache.get(drink_id)
        if vec is not None:
            return vec
        d = self.catalog.drinks[drink_id]
        f = self.catalog.drink_features(drink_id)
        vec = np.zeros(T_NUM_DIM, dtype=np.float32)
        vec[0] = 1.0
        vec[1] = _RARITY_ID.get(d.rarity, 0.0)
        vec[2] = _PLAN_ID.get(d.plan, 0) / 3.0
        vec[12] = slog(f["score"])
        vec[14] = f["conv_imp"] / 4.0
        vec[17] = slog(f["good_cond"])
        vec[18] = slog(f["perfect_cond"])
        vec[19] = slog(f["concentration"])
        vec[21] = slog(f["good_imp"])
        vec[22] = slog(f["motivation"])
        vec[23] = slog(f["genki"])
        vec[24] = slog(f["fp_charge"])
        vec[26] = f["to_strength"]
        vec[27] = f["to_preserv"]
        vec[30] = f["extra_action"]
        vec[31] = self.catalog.drink_score_boost(drink_id)
        self._drink_cache[drink_id] = vec
        return vec

    def p_item_vec(self, item_id: int) -> np.ndarray:
        vec = self._item_cache.get(item_id)
        if vec is not None:
            return vec
        vec = np.zeros(T_NUM_DIM, dtype=np.float32)
        if item_id == -1:  # 虚拟 NIA 钥匙扣
            vec[0] = 1.0
            vec[1] = 1.0
        elif item_id in self.catalog.p_items:
            item = self.catalog.p_items[item_id]
            trigs = set(self.catalog.p_item_triggers(item_id))
            vec[1] = _RARITY_ID.get(item.rarity, 0.5)
            vec[2] = _PLAN_ID.get(item.plan, 0) / 3.0
            vec[9] = 1.0 if item.source_type == "pIdol" else 0.0
            vec[17] = 1.0 if "good_cond" in trigs else 0.0
            vec[19] = 1.0 if "concentration" in trigs else 0.0
            vec[21] = 1.0 if "good_imp" in trigs else 0.0
            vec[22] = 1.0 if "motivation" in trigs else 0.0
            vec[23] = 1.0 if "genki" in trigs else 0.0
            vec[24] = 1.0 if "fp_charge" in trigs else 0.0
            vec[26] = 1.0 if "strength" in trigs else 0.0
            vec[27] = 1.0 if "preservation" in trigs else 0.0
        self._item_cache[item_id] = vec
        return vec

    def encode(
        self,
        env: NIAEnv,
        state: Optional[NIAState] = None,
        actions: Optional[List[ActionChoice]] = None,
        precomputed_radar: Optional[Any] = None,
    ) -> Dict[str, np.ndarray]:
        s = state or env.state
        assert s is not None
        if actions is None:
            actions = env.legal_actions()

        next_stage = env.next_audition_spec(s)
        g_num, g_cat = self._encode_global(s, next_stage, env.evaluator, precomputed_radar=precomputed_radar)

        t_kind: List[int] = [int(TokenKind.GLOBAL_CLS)]
        t_num: List[np.ndarray] = [np.zeros(T_NUM_DIM, dtype=np.float32)]
        t_ext: List[np.ndarray] = [np.zeros(T_EXT_DIM, dtype=np.float32)]

        card_tokens: List[Tuple[int, CardInstance, Optional[int]]] = []
        p_item_tokens: List[Tuple[int, int]] = []
        deck_to_tok: Dict[int, int] = {}
        drink_to_tok: Dict[int, int] = {}

        # 按 base_id 统计同名副本数（基础版与 + 强化版合并计数）
        base_counts: Dict[int, int] = {}
        for c in s.deck:
            bid = self.catalog.cards[c.card_id].base_id
            base_counts[bid] = base_counts.get(bid, 0) + 1

        # 1. 牌库现有卡
        for deck_idx, card in enumerate(s.deck):
            spec = self.catalog.cards[card.card_id]
            tok_idx = len(t_kind)
            ext = np.zeros(T_EXT_DIM, dtype=np.float32)
            ext[0] = min(4, base_counts[spec.base_id]) / 4.0
            ext[1] = 1.0 if spec.upgradable else 0.0
            ext[2] = 1.0 if (spec.upgraded and bool(spec.available_customizations) and card.customize_count() < env.MAX_CARD_CUSTOMIZES) else 0.0
            ext[3] = 1.0 if spec.deletable else 0.0
            ext[4] = card.customize_count() / float(env.MAX_CARD_CUSTOMIZES)
            t_kind.append(int(TokenKind.DECK_CARD))
            t_num.append(self.card_vec(card))
            t_ext.append(ext)
            deck_to_tok[deck_idx] = tok_idx
            card_tokens.append((tok_idx, card, deck_idx))

        # 2. 持有饮料
        for slot_idx, drink_id in enumerate(s.drinks):
            tok_idx = len(t_kind)
            ext = np.zeros(T_EXT_DIM, dtype=np.float32)
            ext[0] = slot_idx / 3.0
            t_kind.append(int(TokenKind.HELD_DRINK))
            t_num.append(self.drink_vec(drink_id))
            t_ext.append(ext)
            drink_to_tok[slot_idx] = tok_idx

        # 3. 持有 P 物品（含虚拟 NIA 钥匙扣 -1）
        item_ids = list(s.p_items) + ([-1] if s.has_nia_keychain else [])
        for item_id in item_ids:
            tok_idx = len(t_kind)
            t_kind.append(int(TokenKind.HELD_P_ITEM))
            t_num.append(self.p_item_vec(item_id))
            t_ext.append(np.zeros(T_EXT_DIM, dtype=np.float32))
            p_item_tokens.append((tok_idx, item_id))

        # 4. 为当前合法动作构造/绑定候选 Token
        a_tok: List[int] = []
        for choice in actions:
            kind = choice.kind
            p = choice.payload

            if kind in ("edit_card", "guidance_pick_card"):
                a_tok.append(deck_to_tok[p["deck_idx"]])
            elif kind == "drink_replace":
                a_tok.append(drink_to_tok[p["slot_idx"]])
            elif kind in ("draft_card", "shop_card"):
                card: CardInstance = p["card"]
                spec = self.catalog.cards[card.card_id]
                tok_idx = len(t_kind)
                ext = np.zeros(T_EXT_DIM, dtype=np.float32)
                price = float(p.get("price", 0))
                ext[0] = slog(price)
                ext[1] = 1.0 if price == 0 else 0.0
                ext[2] = price / max(1.0, float(s.p_points))
                ext[3] = min(4, base_counts.get(spec.base_id, 0)) / 4.0
                t_kind.append(int(TokenKind.CAND_CARD))
                t_num.append(self.card_vec(card))
                t_ext.append(ext)
                card_tokens.append((tok_idx, card, None))
                a_tok.append(tok_idx)
            elif kind == "guidance_apply_cust":
                preview: CardInstance = p["preview_card"]
                tok_idx = len(t_kind)
                ext = np.zeros(T_EXT_DIM, dtype=np.float32)
                price = float(p["price"])
                ext[0] = slog(price)
                ext[1] = 1.0 if p.get("mode") == "upgrade" else 0.0
                ext[2] = price / max(1.0, float(s.p_points))
                t_kind.append(int(TokenKind.CAND_CUSTOMIZE))
                t_num.append(self.card_vec(preview))
                t_ext.append(ext)
                card_tokens.append((tok_idx, preview, p["deck_idx"]))
                a_tok.append(tok_idx)
            elif kind == "shop_drink":
                tok_idx = len(t_kind)
                ext = np.zeros(T_EXT_DIM, dtype=np.float32)
                price = float(p["price"])
                ext[0] = slog(price)
                ext[2] = price / max(1.0, float(s.p_points))
                t_kind.append(int(TokenKind.CAND_DRINK))
                t_num.append(self.drink_vec(p["drink_id"]))
                t_ext.append(ext)
                a_tok.append(tok_idx)
            elif kind == "week_action":
                tok_idx = len(t_kind)
                ext = np.zeros(T_EXT_DIM, dtype=np.float32)
                wid = _WEEK_ACT_ID.get(p["action_type"], 0)
                if wid < 9:
                    ext[wid] = 1.0
                ext[9] = 1.0 if p.get("is_sp") else 0.0
                ext[10] = float(p.get("est_param_gain", 0)) / 200.0
                ext[11] = float(p.get("est_stamina_delta", 0)) / 30.0
                ext[12] = float(p.get("est_votes", 0)) / 10000.0
                ext[13] = float(p.get("est_p_points", 0)) / 100.0
                t_kind.append(int(TokenKind.ACTION_WEEK))
                t_num.append(np.zeros(T_NUM_DIM, dtype=np.float32))
                t_ext.append(ext)
                a_tok.append(tok_idx)
            elif kind in ("work", "event", "audition_tier", "shop_upgrade", "shop_delete"):
                tok_idx = len(t_kind)
                ext = np.zeros(T_EXT_DIM, dtype=np.float32)
                if kind == "work":
                    ext[0] = 1.0
                    ext[1 + p["attr_idx"]] = 1.0
                    ext[4] = float(p["param_gain"]) / 150.0
                    ext[5] = float(p["votes"]) / 10000.0
                    ext[6] = float(p["stamina_delta"]) / 20.0
                    ext[7] = float(p["p_points"]) / 100.0
                    ext[8] = 1.0 if p.get("grant_card") else 0.0
                    ext[9] = 1.0 if p.get("grant_drink") else 0.0
                elif kind == "event":
                    ext[0] = 2.0
                    ext[4] = float(p.get("param_gain", 0)) / 150.0
                    ext[5] = float(p.get("votes_gain", 0)) / 10000.0
                    ext[6] = float(p.get("stamina_delta", 0)) / 20.0
                    ext[7] = float(p.get("p_gain", 0) - p.get("p_cost", 0)) / 100.0
                    ext[8] = 1.0 if p.get("grant_card") else 0.0
                    ext[9] = 1.0 if p.get("grant_drink") else 0.0
                    ext[10] = 1.0 if p.get("edit_op") == "delete" else 0.0
                    ext[11] = 1.0 if p.get("edit_op") in ("change", "copy") else 0.0
                elif kind == "audition_tier":
                    spec = p["spec"]
                    ext[0] = 3.0
                    ext[4] = slog(spec.pass_score)
                    ext[5] = slog(spec.min_votes)
                    ext[6] = spec.turn_count / 12.0
                    for i in range(3):
                        ext[7 + i] = max(-2.0, min(2.0, (s.params[i] - spec.criteria[i]) / 500.0))
                elif kind == "shop_upgrade":
                    ext[0] = 4.0
                    ext[7] = -float(p["price"]) / 100.0
                elif kind == "shop_delete":
                    ext[0] = 5.0
                    ext[7] = -float(p["price"]) / 100.0
                t_kind.append(int(TokenKind.ACTION_OPTION))
                t_num.append(np.zeros(T_NUM_DIM, dtype=np.float32))
                t_ext.append(ext)
                a_tok.append(tok_idx)
            else:
                tok_idx = len(t_kind)
                ext = np.zeros(T_EXT_DIM, dtype=np.float32)
                ext[0] = 1.0 if kind == "ctrl_leave" else 0.0
                ext[1] = 1.0 if kind == "ctrl_skip" else 0.0
                ext[2] = 1.0 if kind == "ctrl_reroll" else 0.0
                num_v = self.drink_vec(p["new_drink_id"]) if "new_drink_id" in p else np.zeros(T_NUM_DIM, dtype=np.float32)
                t_kind.append(int(TokenKind.ACTION_CTRL))
                t_num.append(num_v)
                t_ext.append(ext)
                a_tok.append(tok_idx)

        T = len(t_kind)
        t_rel = np.zeros((T, T), dtype=np.int64)
        self._fill_relations(t_rel, t_kind, card_tokens, p_item_tokens, deck_to_tok)

        return {
            "g_num": g_num,
            "g_cat": g_cat,
            "t_kind": np.asarray(t_kind, dtype=np.int64),
            "t_num": np.stack(t_num, axis=0).astype(np.float32),
            "t_ext": np.stack(t_ext, axis=0).astype(np.float32),
            "t_rel": t_rel,
            "a_tok": np.asarray(a_tok, dtype=np.int64),
        }

    def _fill_relations(
        self,
        t_rel: np.ndarray,
        t_kind: List[int],
        card_tokens: List[Tuple[int, CardInstance, Optional[int]]],
        p_item_tokens: List[Tuple[int, int]],
        deck_to_tok: Dict[int, int],
    ) -> None:
        cat = self.catalog
        # bit 0: P 道具触发器监控卡牌
        for p_tok, item_id in p_item_tokens:
            trigs = set(cat.p_item_triggers(item_id)) if item_id > 0 else set()
            for c_tok, card, _ in card_tokens:
                if item_id == -1 and t_kind[c_tok] == int(TokenKind.CAND_CARD):
                    t_rel[p_tok, c_tok] |= 1 << 0
                elif trigs:
                    tags = set(cat.card_tags(card.card_id))
                    spec = cat.cards[card.card_id]
                    if (tags & trigs) or ("active" in trigs and spec.category == "active"):
                        t_rel[p_tok, c_tok] |= 1 << 0

        # 卡牌之间关系
        for i, (ti, ci, orig_i) in enumerate(card_tokens):
            tags_i = set(cat.card_tags(ci.card_id))
            base_i = cat.cards[ci.card_id].base_id
            # bit 7: 特别指导预览卡 <-> 原卡
            if t_kind[ti] == int(TokenKind.CAND_CUSTOMIZE) and orig_i is not None and orig_i in deck_to_tok:
                src_tok = deck_to_tok[orig_i]
                t_rel[ti, src_tok] |= 1 << 7
                t_rel[src_tok, ti] |= 1 << 7

            for j in range(i + 1, len(card_tokens)):
                tj, cj, _ = card_tokens[j]
                tags_j = set(cat.card_tags(cj.card_id))
                base_j = cat.cards[cj.card_id].base_id
                # bit 3: 跨流派引擎 <-> 爆发/转分协同
                for a_tag, b_tag in _SYNERGY_PAIRS:
                    if (a_tag in tags_i and b_tag in tags_j) or (b_tag in tags_i and a_tag in tags_j):
                        t_rel[ti, tj] |= 1 << 3
                        t_rel[tj, ti] |= 1 << 3
                        break
                # bit 6: 同基础卡 base_id 重复边（基础版与 + 强化版共享 base_id）
                if base_i == base_j:
                    t_rel[ti, tj] |= 1 << 6
                    t_rel[tj, ti] |= 1 << 6

    def encode_batch(
        self,
        envs: List[NIAEnv],
        states: List[NIAState],
    ) -> List[Dict[str, np.ndarray]]:
        """批量编码多环境状态：先合并执行 1 次 predict_radar_batch，彻底消除 batch=1 串行 GPU 开销。"""
        if not envs:
            return []
        next_stages = [e.next_audition_spec(s) for e, s in zip(envs, states)]
        radars = envs[0].evaluator.predict_radar_batch(states, next_stages)
        return [
            self.encode(e, s, precomputed_radar=r)
            for e, s, r in zip(envs, states, radars)
        ]

    def _encode_global(
        self,
        s: NIAState,
        next_stage: Any,
        evaluator: BattleEvaluator,
        precomputed_radar: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        cfg = s.config
        cat = self.catalog
        aud_weeks = (9, 17, 26)
        next_aud_idx = 0 if s.week <= 9 else (1 if s.week <= 17 else 2)
        weeks_to_aud = max(0, aud_weeks[next_aud_idx] - s.week)

        g_cat = np.array(
            [
                int(s.phase),
                _PLAN_ID.get(cfg.plan, 0),
                _BALANCE_ID.get(cfg.balance, 0),
                next_aud_idx,
                _STAGE_ID.get(next_stage.stage_key, 0),
            ],
            dtype=np.int64,
        )

        n_deck = max(1, len(s.deck))
        n_active = sum(1 for c in s.deck if cat.cards[c.card_id].category == "active")
        n_mental = sum(1 for c in s.deck if cat.cards[c.card_id].category == "mental")
        n_trouble = sum(1 for c in s.deck if cat.cards[c.card_id].category == "trouble")
        n_upg = sum(1 for c in s.deck if cat.cards[c.card_id].upgraded)
        n_cust = sum(1 for c in s.deck if c.customize_count() > 0)
        n_single = sum(1 for c in s.deck if cat.cards[c.card_id].limit == 1)

        next_vote_bound = 140_000
        for bound, _, _ in reversed(VOTE_RATING_TABLE):
            if s.votes < bound:
                next_vote_bound = bound
                break
        vote_tier_prog = min(1.0, s.votes / float(max(1, next_vote_bound)))
        radar = precomputed_radar if precomputed_radar is not None else evaluator.predict_radar(s, next_stage)

        g = [
            s.week / 26.0,
            weeks_to_aud / 10.0,
            s.rest_remaining / 4.0,
            s.reroll_remaining / 2.0,
            s.guidance_used_total / 4.0,
            float(s.ctx.get("remaining_slots", 0)) / 2.0 if s.phase == Phase.SPECIAL_GUIDANCE else 0.0,
            s.audition_retries_left / 3.0,
            s.params[0] / float(cfg.max_param),
            s.params[1] / float(cfg.max_param),
            s.params[2] / float(cfg.max_param),
            (cfg.max_param - s.params[0]) / float(cfg.max_param),
            (cfg.max_param - s.params[1]) / float(cfg.max_param),
            (cfg.max_param - s.params[2]) / float(cfg.max_param),
            max(-2.0, min(2.0, (s.params[0] - next_stage.criteria[0]) / 500.0)),
            max(-2.0, min(2.0, (s.params[1] - next_stage.criteria[1]) / 500.0)),
            max(-2.0, min(2.0, (s.params[2] - next_stage.criteria[2]) / 500.0)),
            1.0 if s.params[0] >= next_stage.criteria[0] else 0.0,
            1.0 if s.params[1] >= next_stage.criteria[1] else 0.0,
            1.0 if s.params[2] >= next_stage.criteria[2] else 0.0,
            cfg.param_bonuses[0] / 100.0,
            cfg.param_bonuses[1] / 100.0,
            cfg.param_bonuses[2] / 100.0,
            s.stamina / float(max(1, s.max_stamina)),
            s.stamina / 50.0,
            s.max_stamina / 60.0,
            slog(s.p_points),
            slog(s.votes),
            max(-2.0, min(2.0, (s.votes - next_stage.min_votes) / 20000.0)),
            vote_tier_prog,
            float(s.cards_acquired_count % 2),
            len(s.deck) / 25.0,
            n_active / float(n_deck),
            n_mental / float(n_deck),
            n_trouble / float(n_deck),
            n_upg / float(n_deck),
            n_cust / float(n_deck),
            n_single / float(n_deck),
            slog(radar.expected_scores[0]),
            slog(radar.expected_scores[1]),
            slog(radar.expected_scores[2]),
            radar.pass_probability,
            radar.expected_stamina_cost / 20.0,
        ]
        assert len(g) == G_NUM_DIM
        return np.asarray(g, dtype=np.float32), g_cat

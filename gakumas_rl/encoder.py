"""外层 RL 特征编码器：将 NIAState + 合法动作列表编码为 Relational Token 张量。

输出张量结构与 GKMSUINet (encode2.py) 保持同构：
- g_num:  (42,) float32        全局战略连续特征（时间、三维缺口、足切り、票数、钥匙扣奇偶、战力雷达）
- g_cat:  (5,)  int64          全局离散特征（phase, plan, balance, next_aud_idx, stage）
- t_kind: (T,)  int64          Token 角色类别（GLOBAL/DECK_CARD/HELD_DRINK/HELD_P_ITEM/CAND_*/ACTION_*）
- t_num:  (T, 20) float32      实体本体语义特征（内置缓存版；也可无缝接入 GKMSUINet Featurizer2）
- t_ext:  (T, 18) float32      外层上下文扩展特征（价格、SP标记、预计属性/票数/体力增量、定制槽等）
- t_rel:  (T, T) int64         8-bit 实体关系图掩码（bit0-5 联动/触发边，bit6 同名卡边，bit7 定制改前改后边）
- a_tok:  (A,)  int64          合法动作指针，逐项对应 env.legal_actions() 中的动作所指向的 Token 下标
"""

from __future__ import annotations

import math
from enum import IntEnum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import (
    CardSpec,
    DrinkSpec,
    MVP_CARD_CATALOG,
    MVP_CUSTOMIZE_OPTIONS,
    MVP_DRINK_CATALOG,
)
from .evaluator import BattleEvaluator, effective_card_stats
from .formulas import VOTE_RATING_TABLE
from .nia_env import ActionChoice, CardInstance, NIAEnv, NIAState, Phase

G_NUM_DIM = 42
G_CAT_DIM = 5
T_NUM_DIM = 20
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


_PLAN_ID = {"sense": 1, "logic": 2, "anomaly": 3, "free": 0}
_BALANCE_ID = {"flat": 0, "skew": 1}
_STAGE_ID = {"melobang": 1, "galaxy": 2, "quartet": 3, "finale": 4}
_CAT_ID = {"active": 1.0, "mental": 2.0, "trouble": 3.0}
_RARITY_ID = {"N": 0.2, "R": 0.4, "SR": 0.7, "SSR": 1.0, "T": 0.0}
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


def slog(x: float) -> float:
    """对齐 GKMSUINet feat.py 的带符号对数缩放。"""
    return math.copysign(math.log1p(abs(float(x))), float(x)) / 4.0


class OuterEncoder:
    """带进程内缓存的外层 Relational Token 编码器。"""

    def __init__(
        self,
        catalog: Dict[str, CardSpec] = MVP_CARD_CATALOG,
        drinks: Dict[str, DrinkSpec] = MVP_DRINK_CATALOG,
    ) -> None:
        self.catalog = catalog
        self.drinks = drinks
        self.cust_map = {c.customize_id: c for c in MVP_CUSTOMIZE_OPTIONS}
        self._card_cache: Dict[Tuple[Any, ...], np.ndarray] = {}
        self._drink_cache: Dict[str, np.ndarray] = {}

    def card_vec(self, card: CardInstance) -> np.ndarray:
        """按 card.key() 缓存编码卡牌本体 20 维语义向量。"""
        k = card.key()
        vec = self._card_cache.get(k)
        if vec is not None:
            return vec
        spec = self.catalog[card.card_id]
        st = effective_card_stats(card, self.catalog, self.cust_map)
        tags = set(spec.tags)
        vec = np.array(
            [
                _CAT_ID.get(spec.category, 0.0) / 3.0,
                _RARITY_ID.get(spec.rarity, 0.0),
                _PLAN_ID.get(spec.plan, 0) / 3.0,
                float(card.upgrade),
                card.customize_count() / 2.0,
                slog(st["cost"]),
                slog(st["score"]),
                slog(st["growth"]),
                st["conversion"] / 4.0,
                slog(st["guard"]),
                slog(st["heal"]),
                st["extra"],
                st["single_use"],
                st["is_trouble"],
                1.0 if "basic" in tags else 0.0,
                1.0 if "intrinsic" in tags else 0.0,
                1.0 if "impression" in tags else 0.0,
                1.0 if "conversion" in tags else 0.0,
                1.0 if "engine" in tags else 0.0,
                1.0 if "finisher" in tags else 0.0,
            ],
            dtype=np.float32,
        )
        self._card_cache[k] = vec
        return vec

    def drink_vec(self, drink_id: str) -> np.ndarray:
        vec = self._drink_cache.get(drink_id)
        if vec is not None:
            return vec
        d = self.drinks[drink_id]
        vec = np.zeros(T_NUM_DIM, dtype=np.float32)
        vec[0] = 1.0
        vec[1] = _RARITY_ID.get(d.rarity, 0.0)
        vec[2] = d.score_boost
        vec[3] = d.stamina_heal / 10.0
        vec[4] = slog(d.shop_price)
        self._drink_cache[drink_id] = vec
        return vec

    @staticmethod
    def p_item_vec(item_id: str) -> np.ndarray:
        vec = np.zeros(T_NUM_DIM, dtype=np.float32)
        vec[0] = 1.0 if item_id == "p_idol_sig" else 0.0
        vec[1] = 1.0 if item_id == "nia_keychain" else 0.0
        vec[2] = 1.0 if item_id.startswith("chal_") else 0.0
        return vec

    def encode(
        self,
        env: NIAEnv,
        state: Optional[NIAState] = None,
        actions: Optional[List[ActionChoice]] = None,
    ) -> Dict[str, np.ndarray]:
        s = state or env.state
        assert s is not None
        if actions is None:
            actions = env.legal_actions()

        next_stage = env.next_audition_spec(s)
        g_num, g_cat = self._encode_global(s, next_stage, env.evaluator)

        t_kind: List[int] = [int(TokenKind.GLOBAL_CLS)]
        t_num: List[np.ndarray] = [np.zeros(T_NUM_DIM, dtype=np.float32)]
        t_ext: List[np.ndarray] = [np.zeros(T_EXT_DIM, dtype=np.float32)]

        # 记录实体元信息，用于构造 t_rel 关系图边
        card_tokens: List[Tuple[int, CardInstance, Optional[int]]] = []  # (tok_idx, card, origin_deck_idx)
        p_item_tokens: List[Tuple[int, str]] = []
        deck_to_tok: Dict[int, int] = {}
        drink_to_tok: Dict[int, int] = {}

        # 统计同名副本数，写入 DECK_CARD / CAND_CARD 的 t_ext
        id_counts: Dict[str, int] = {}
        for c in s.deck:
            id_counts[c.card_id] = id_counts.get(c.card_id, 0) + 1

        # 1. 牌库现有卡
        for deck_idx, card in enumerate(s.deck):
            spec = self.catalog[card.card_id]
            tok_idx = len(t_kind)
            ext = np.zeros(T_EXT_DIM, dtype=np.float32)
            ext[0] = min(4, id_counts[card.card_id]) / 4.0
            ext[1] = 1.0 if (spec.upgradable and card.upgrade == 0) else 0.0
            ext[2] = 1.0 if (spec.customizable and card.customize_count() < env.MAX_CARD_CUSTOMIZES) else 0.0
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

        # 3. 持有 P 物品
        for item_id in s.p_items:
            tok_idx = len(t_kind)
            t_kind.append(int(TokenKind.HELD_P_ITEM))
            t_num.append(self.p_item_vec(item_id))
            t_ext.append(np.zeros(T_EXT_DIM, dtype=np.float32))
            p_item_tokens.append((tok_idx, item_id))

        # 4. 为当前合法动作构造/绑定候选 Token，填充 a_tok
        a_tok: List[int] = []
        for choice in actions:
            kind = choice.kind
            p = choice.payload

            if kind in ("edit_card", "guidance_pick_card"):
                # 直接指向牌库对应 Token
                a_tok.append(deck_to_tok[p["deck_idx"]])
            elif kind == "drink_replace":
                # 直接指向被替换的持有饮料槽 Token
                a_tok.append(drink_to_tok[p["slot_idx"]])
            elif kind in ("draft_card", "shop_card"):
                card: CardInstance = p["card"]
                tok_idx = len(t_kind)
                ext = np.zeros(T_EXT_DIM, dtype=np.float32)
                price = float(p.get("price", 0))
                ext[0] = slog(price)
                ext[1] = 1.0 if price == 0 else 0.0
                ext[2] = price / max(1.0, float(s.p_points))
                ext[3] = min(4, id_counts.get(card.card_id, 0)) / 4.0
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
                ext[2] = price / max(1.0, float(s.p_points))
                t_kind.append(int(TokenKind.CAND_CUSTOMIZE))
                t_num.append(self.card_vec(preview))
                t_ext.append(ext)
                # 关联原牌 deck_idx，供 t_rel bit 7 连接改前-改后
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
                wtype = p["action_type"]
                wid = _WEEK_ACT_ID.get(wtype, 0)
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
                # ctrl_leave / ctrl_skip / ctrl_reroll
                tok_idx = len(t_kind)
                ext = np.zeros(T_EXT_DIM, dtype=np.float32)
                ext[0] = 1.0 if kind == "ctrl_leave" else 0.0
                ext[1] = 1.0 if kind == "ctrl_skip" else 0.0
                ext[2] = 1.0 if kind == "ctrl_reroll" else 0.0
                if "new_drink_id" in p:
                    # 放弃新饮料时把新饮料特征塞进 t_num 便于和现有饮料对比
                    num_v = self.drink_vec(p["new_drink_id"])
                else:
                    num_v = np.zeros(T_NUM_DIM, dtype=np.float32)
                t_kind.append(int(TokenKind.ACTION_CTRL))
                t_num.append(num_v)
                t_ext.append(ext)
                a_tok.append(tok_idx)

        # 5. 构造 8-bit 关系图矩阵 t_rel (T, T)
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
        p_item_tokens: List[Tuple[int, str]],
        deck_to_tok: Dict[int, int],
    ) -> None:
        # bit 0: P 道具监控卡牌（如 NIA 钥匙扣关联候选卡、固有道具关联核心流派卡）
        for p_tok, item_id in p_item_tokens:
            for c_tok, card, _ in card_tokens:
                tags = set(self.catalog[card.card_id].tags)
                if item_id == "nia_keychain" and t_kind[c_tok] == int(TokenKind.CAND_CARD):
                    t_rel[p_tok, c_tok] |= 1 << 0
                elif item_id == "p_idol_sig" and ("impression" in tags or "conversion" in tags):
                    t_rel[p_tok, c_tok] |= 1 << 0

        # 卡牌之间关系
        for i, (ti, ci, orig_i) in enumerate(card_tokens):
            tags_i = set(self.catalog[ci.card_id].tags)
            # bit 7: 特别指导预览卡 -> 原卡（双向）
            if t_kind[ti] == int(TokenKind.CAND_CUSTOMIZE) and orig_i is not None and orig_i in deck_to_tok:
                src_tok = deck_to_tok[orig_i]
                t_rel[ti, src_tok] |= 1 << 7
                t_rel[src_tok, ti] |= 1 << 7

            for j in range(i + 1, len(card_tokens)):
                tj, cj, _ = card_tokens[j]
                tags_j = set(self.catalog[cj.card_id].tags)
                # bit 3: 成长引擎 <-> 转分爆发协同边
                if ("impression" in tags_i and "conversion" in tags_j) or (
                    "conversion" in tags_i and "impression" in tags_j
                ):
                    t_rel[ti, tj] |= 1 << 3
                    t_rel[tj, ti] |= 1 << 3
                # bit 6: 同基础 card_id 重复卡边
                if ci.card_id == cj.card_id:
                    t_rel[ti, tj] |= 1 << 6
                    t_rel[tj, ti] |= 1 << 6

    def _encode_global(
        self,
        s: NIAState,
        next_stage: Any,
        evaluator: BattleEvaluator,
    ) -> Tuple[np.ndarray, np.ndarray]:
        cfg = s.config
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

        # 卡组宏观统计
        n_deck = max(1, len(s.deck))
        n_active = sum(1 for c in s.deck if self.catalog[c.card_id].category == "active")
        n_mental = sum(1 for c in s.deck if self.catalog[c.card_id].category == "mental")
        n_trouble = sum(1 for c in s.deck if self.catalog[c.card_id].category == "trouble")
        n_upg = sum(1 for c in s.deck if c.upgrade > 0)
        n_cust = sum(1 for c in s.deck if c.customize_count() > 0)
        n_single = sum(1 for c in s.deck if self.catalog[c.card_id].single_use)

        # 投票数距下一大档进度
        next_vote_bound = 140_000
        for bound, _, _ in reversed(VOTE_RATING_TABLE):
            if s.votes < bound:
                next_vote_bound = bound
                break
        vote_tier_prog = min(1.0, s.votes / float(max(1, next_vote_bound)))

        # 战力雷达先验特征
        radar = evaluator.predict_radar(s, next_stage)

        g = [
            # 时间与配额 (7)
            s.week / 26.0,
            weeks_to_aud / 10.0,
            s.rest_remaining / 4.0,
            s.reroll_remaining / 2.0,
            s.guidance_used_total / 4.0,
            float(s.ctx.get("remaining_slots", 0)) / 2.0 if s.phase == Phase.SPECIAL_GUIDANCE else 0.0,
            s.audition_retries_left / 3.0,
            # 三维占比 (3) + 上限余量 (3)
            s.params[0] / float(cfg.max_param),
            s.params[1] / float(cfg.max_param),
            s.params[2] / float(cfg.max_param),
            (cfg.max_param - s.params[0]) / float(cfg.max_param),
            (cfg.max_param - s.params[1]) / float(cfg.max_param),
            (cfg.max_param - s.params[2]) / float(cfg.max_param),
            # 审查基准足切り缺口 (3) + 达标 0/1 标志 (3)
            max(-2.0, min(2.0, (s.params[0] - next_stage.criteria[0]) / 500.0)),
            max(-2.0, min(2.0, (s.params[1] - next_stage.criteria[1]) / 500.0)),
            max(-2.0, min(2.0, (s.params[2] - next_stage.criteria[2]) / 500.0)),
            1.0 if s.params[0] >= next_stage.criteria[0] else 0.0,
            1.0 if s.params[1] >= next_stage.criteria[1] else 0.0,
            1.0 if s.params[2] >= next_stage.criteria[2] else 0.0,
            # 偶像顺位与加成 (3)
            cfg.param_bonuses[0] / 100.0,
            cfg.param_bonuses[1] / 100.0,
            cfg.param_bonuses[2] / 100.0,
            # 体力与经济 (4)
            s.stamina / float(max(1, s.max_stamina)),
            s.stamina / 50.0,
            s.max_stamina / 60.0,
            slog(s.p_points),
            # 投票数与门槛 & NIA 钥匙扣奇偶信号 (4)
            slog(s.votes),
            max(-2.0, min(2.0, (s.votes - next_stage.min_votes) / 20000.0)),
            vote_tier_prog,
            float(s.cards_acquired_count % 2),
            # 卡组宏观统计 (7)
            len(s.deck) / 25.0,
            n_active / float(n_deck),
            n_mental / float(n_deck),
            n_trouble / float(n_deck),
            n_upg / float(n_deck),
            n_cust / float(n_deck),
            n_single / float(n_deck),
            # 内层战力雷达 (5)
            slog(radar.expected_scores[0]),
            slog(radar.expected_scores[1]),
            slog(radar.expected_scores[2]),
            radar.pass_probability,
            radar.expected_stamina_cost / 20.0,
        ]
        assert len(g) == G_NUM_DIM
        return np.asarray(g, dtype=np.float32), g_cat

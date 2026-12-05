"""内外层解耦的战斗评估接口 (BattleEvaluator) 与快速代理估值器 (Surrogate)。

支持无缝热插拔：
1. HeuristicSurrogateEvaluator: < 0.05 ms/次，用于早期外层状态机联调与高速 PPO 预训练；
2. 后续可替换为 GakumasEngineEvaluator (Node/Rust 跑 gakumas-engine) 或 GKMSUINetSurrogateEvaluator。
"""

from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple, TYPE_CHECKING

from .config import (
    AuditionStageSpec,
    CardSpec,
    CustomizeOption,
    DrinkSpec,
    MVP_CARD_CATALOG,
    MVP_CUSTOMIZE_OPTIONS,
    MVP_DRINK_CATALOG,
    lesson_stamina_cost,
)
from .formulas import shortfall_penalty_rate

if TYPE_CHECKING:
    from .nia_env import CardInstance, NIAState


@dataclass
class StageResult:
    """局内课程/试镜结算结果（试镜必须返回三维分项得分）。"""

    scores: Tuple[int, int, int]  # [s_Vo, s_Da, s_Vi]
    stamina_after: int
    passed: bool
    used_drink_slots: List[int]

    @property
    def total_score(self) -> int:
        return int(self.scores[0] + self.scores[1] + self.scores[2])


@dataclass
class RadarPrediction:
    """供外层神经网络 g_num 使用的战力雷达先验特征（不消耗环境状态）。"""

    expected_scores: Tuple[float, float, float]
    pass_probability: float
    expected_stamina_cost: float


class BattleEvaluator(ABC):
    """内层战斗评估器抽象基类。"""

    @abstractmethod
    def run_lesson(
        self,
        state: "NIAState",
        attr_idx: int,
        is_sp: bool,
        rng: random.Random,
    ) -> StageResult:
        raise NotImplementedError

    @abstractmethod
    def run_audition(
        self,
        state: "NIAState",
        stage_spec: AuditionStageSpec,
        rng: random.Random,
    ) -> StageResult:
        raise NotImplementedError

    @abstractmethod
    def predict_radar(
        self,
        state: "NIAState",
        next_stage: AuditionStageSpec,
    ) -> RadarPrediction:
        raise NotImplementedError


def effective_card_stats(
    card: "CardInstance",
    catalog: Dict[str, CardSpec] = MVP_CARD_CATALOG,
    cust_map: Dict[str, CustomizeOption] = None,
) -> Dict[str, float]:
    """计算单张卡牌叠加强化(+)与特别指导定制词条后的有效数值。"""
    if cust_map is None:
        cust_map = {c.customize_id: c for c in MVP_CUSTOMIZE_OPTIONS}
    spec = catalog[card.card_id]
    upg_mult = 1.32 if card.upgrade >= 1 else 1.0
    score = spec.base_score * upg_mult
    growth = spec.buff_growth * upg_mult
    conversion = spec.conversion_scale * (1.25 if card.upgrade >= 1 else 1.0)
    guard = spec.guard_gain * upg_mult
    heal = spec.heal_gain * (1.25 if card.upgrade >= 1 else 1.0)
    cost = max(0, spec.cost - (1 if card.upgrade >= 1 and spec.cost >= 3 else 0))
    extra = 1.0 if spec.extra_action else 0.0

    for cid, cnt in card.customizes:
        opt = cust_map.get(cid)
        if opt is None:
            continue
        score += opt.score_delta * cnt
        growth += opt.growth_delta * cnt
        conversion += opt.conversion_delta * cnt
        cost = max(0, cost + opt.cost_delta * cnt)
        if opt.add_extra_action:
            extra = 1.0

    return {
        "score": score,
        "growth": growth,
        "conversion": conversion,
        "guard": guard,
        "heal": heal,
        "cost": float(cost),
        "extra": extra,
        "single_use": 1.0 if spec.single_use else 0.0,
        "is_trouble": 1.0 if spec.category == "trouble" else 0.0,
    }


class HeuristicSurrogateEvaluator(BattleEvaluator):
    """高速解析式卡组战力代理评估器（用于外层状态机验证与高速 PPO 预训练）。

    模型刻画的关键卡牌构筑权衡：
    1. 牌库精简度（过厚或含障碍牌会稀释关键牌上手率）；
    2. 成长引擎 × 转分爆发的乘性联动（只拿成长或只拿转分都会低分）；
    3. 定制词条、强化、再动卡带来的高倍率爆发；
    4. 三维属性、审查基准（足切り △ 惩罚）与回合数对分项得分的影响；
    5. 饮料带来的爆发增益与体力续航。
    """

    def __init__(
        self,
        catalog: Dict[str, CardSpec] = MVP_CARD_CATALOG,
        drinks: Dict[str, DrinkSpec] = MVP_DRINK_CATALOG,
    ) -> None:
        self.catalog = catalog
        self.drinks = drinks
        self.cust_map = {c.customize_id: c for c in MVP_CUSTOMIZE_OPTIONS}

    def _deck_power(self, state: "NIAState") -> Tuple[float, float]:
        """返回 (综合打牌基础战力, 续航缓冲系数)。"""
        n = max(1, len(state.deck))
        total_score = 0.0
        total_growth = 0.0
        total_conv = 0.0
        total_guard = 0.0
        total_heal = 0.0
        extra_cnt = 0.0
        trouble_cnt = 0.0
        single_cnt = 0.0

        for card in state.deck:
            st = effective_card_stats(card, self.catalog, self.cust_map)
            total_score += st["score"]
            total_growth += st["growth"]
            total_conv += st["conversion"]
            total_guard += st["guard"]
            total_heal += st["heal"]
            extra_cnt += st["extra"]
            trouble_cnt += st["is_trouble"]
            single_cnt += st["single_use"]

        # 有效卡组密度：精简卡组（12~16张且多消耗卡压缩）上手率高，过厚或障碍卡受惩罚
        effective_size = max(8.0, n - 0.35 * single_cnt + 1.5 * trouble_cnt)
        density = 12.0 / effective_size

        # 成长引擎 * 转分爆发的非线性协同（好印象/集中随回合复利滚雪球）
        engine_term = (max(1.0, total_growth) ** 1.15) * (1.0 + 0.65 * total_conv)
        direct_term = 1.2 * total_score
        tempo_bonus = 1.0 + 0.11 * min(extra_cnt, 7.0)
        raw_power = (direct_term + 2.8 * engine_term) * density * tempo_bonus

        sustain = (total_guard * 0.15 + total_heal * 0.9) / max(1.0, n / 10.0)
        return raw_power, sustain

    def _estimate_audition_scores(
        self,
        state: "NIAState",
        stage_spec: AuditionStageSpec,
        use_drinks: bool,
    ) -> Tuple[Tuple[float, float, float], float, List[int]]:
        deck_power, sustain = self._deck_power(state)
        shortfall = shortfall_penalty_rate(state.params, stage_spec.criteria)

        drink_boost = 1.0
        drink_heal = 0
        used_drinks: List[int] = []
        if use_drinks and state.drinks:
            # 最终试镜全喝，前两次试镜在有富余或低体力时喝最适配的 1~2 瓶
            max_use = len(state.drinks) if stage_spec.stage_key == "finale" else min(1, len(state.drinks))
            scored_slots = sorted(
                range(len(state.drinks)),
                key=lambda idx: self.drinks[state.drinks[idx]].score_boost,
                reverse=True,
            )
            for idx in scored_slots[:max_use]:
                dspec = self.drinks[state.drinks[idx]]
                drink_boost += dspec.score_boost
                drink_heal += dspec.stamina_heal
                used_drinks.append(idx)

        # 回合数非线性放大（8 -> 10 -> 12 回合复利爆发）
        turn_scale = (stage_spec.turn_count / 8.0) ** 4.2
        # 体力不足会限制高费牌打出
        stamina_ratio = min(1.0, max(0.45, (state.stamina + drink_heal + sustain * 2.5) / 24.0))

        # 三维分项得分分配：由各维属性倍率与偶像属性顺位决定回合权重
        order_weights = {1: 0.48, 2: 0.31, 3: 0.21}
        attr_scores: List[float] = []
        for i in range(3):
            w = order_weights[state.config.param_order[i]]
            # 属性转倍率（反映 NIA 试镜高三维的倍率放大）
            param_mult = 1.0 + (state.params[i] / 95.0) ** 1.15
            s_i = deck_power * w * param_mult * turn_scale * shortfall * drink_boost * stamina_ratio * 2.4
            attr_scores.append(max(200.0, s_i))

        est_cost = max(2.0, stage_spec.stamina_cost - sustain * 0.6 - drink_heal)
        return (attr_scores[0], attr_scores[1], attr_scores[2]), est_cost, used_drinks

    def run_lesson(
        self,
        state: "NIAState",
        attr_idx: int,
        is_sp: bool,
        rng: random.Random,
    ) -> StageResult:
        _, sustain = self._deck_power(state)
        base_cost = lesson_stamina_cost(state.week, is_sp)
        actual_cost = max(1, int(round(base_cost - min(3.0, sustain * 0.35) + rng.uniform(-1.0, 1.0))))
        stamina_after = max(0, state.stamina - actual_cost)
        # 课程目标极低，只要不是 0 体力基本都能完美通过
        passed = state.stamina >= 2 or rng.random() < 0.85
        scores = [0, 0, 0]
        scores[attr_idx] = 200 if is_sp else 120
        return StageResult(
            scores=(scores[0], scores[1], scores[2]),
            stamina_after=stamina_after,
            passed=passed,
            used_drink_slots=[],
        )

    def run_audition(
        self,
        state: "NIAState",
        stage_spec: AuditionStageSpec,
        rng: random.Random,
    ) -> StageResult:
        (e0, e1, e2), est_cost, used_drinks = self._estimate_audition_scores(state, stage_spec, use_drinks=True)
        # 抽牌顺序随机波动 (±12%)
        noise = max(0.72, min(1.30, rng.gauss(1.0, 0.08)))
        scores = (
            int(round(e0 * noise * rng.uniform(0.94, 1.06))),
            int(round(e1 * noise * rng.uniform(0.94, 1.06))),
            int(round(e2 * noise * rng.uniform(0.94, 1.06))),
        )
        total = sum(scores)
        passed = total >= stage_spec.pass_score
        stamina_after = max(0, state.stamina - int(round(est_cost)))
        return StageResult(
            scores=scores,
            stamina_after=stamina_after,
            passed=passed,
            used_drink_slots=used_drinks,
        )

    def predict_radar(
        self,
        state: "NIAState",
        next_stage: AuditionStageSpec,
    ) -> RadarPrediction:
        scores, est_cost, _ = self._estimate_audition_scores(state, next_stage, use_drinks=True)
        total = sum(scores)
        sigma = max(1.0, total * 0.08)
        z = (total - next_stage.pass_score) / (sigma * math.sqrt(2.0))
        pass_prob = 0.5 * (1.0 + math.erf(z))
        return RadarPrediction(
            expected_scores=scores,
            pass_probability=float(pass_prob),
            expected_stamina_cost=float(est_cost),
        )

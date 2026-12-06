"""内外层解耦的战斗评估接口 (BattleEvaluator) 与全流派真实 DSL 代理评估器。

支持全部 3 大流派（sense / logic / anomaly）与 7 种推荐效果的真实卡池估值，
后续可直接无缝热插拔 gakumas-engine（Node/Rust 真实打牌）或 GKMSUINet 神经估值器。
"""

from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple, TYPE_CHECKING

from .catalog import GameCatalog, get_catalog
from .config import AuditionStageSpec, lesson_stamina_cost
from .formulas import shortfall_penalty_rate

if TYPE_CHECKING:
    from .nia_env import NIAState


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
    """供外层神经网络 g_num 使用的战力雷达先验特征。"""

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

    def predict_radar_batch(
        self,
        states: List["NIAState"],
        next_stages: List[AuditionStageSpec],
    ) -> List[RadarPrediction]:
        """批量预测多环境战力雷达；神经网络评估器可重写为单次批量 GPU 前向。"""
        return [self.predict_radar(s, st) for s, st in zip(states, next_stages)]


class HeuristicSurrogateEvaluator(BattleEvaluator):
    """基于官方 gakumas-data 真实 DSL 的全流派卡组战力代理评估器。

    按不同流派建模真实的打牌乘性协同：
    - sense (感性):   (好调 + 绝好调 + 集中) × 高段数直接输出 × 增分/双倍发动
    - logic (理性):   好印象引擎 × 好印象转分 + 干劲 × 元气 × 元气转分
    - anomaly (非凡): 全力充能 + 强气/温存双态切换 + 热意/保留 × 全力爆发
    """

    def __init__(self, catalog: Optional[GameCatalog] = None) -> None:
        self.catalog = catalog or get_catalog()

    def _deck_power(self, state: "NIAState") -> Tuple[float, float]:
        cat = self.catalog
        n = max(1, len(state.deck))
        plan = state.config.plan

        tot = {
            "score": 0.0,
            "hits": 0.0,
            "good_cond": 0.0,
            "perfect_cond": 0.0,
            "concentration": 0.0,
            "conc_mult_bonus": 0.0,
            "good_imp": 0.0,
            "conv_imp": 0.0,
            "motivation": 0.0,
            "genki": 0.0,
            "conv_genki": 0.0,
            "fp_charge": 0.0,
            "conv_charge": 0.0,
            "enthusiasm": 0.0,
            "strength": 0.0,
            "preserv": 0.0,
            "hold": 0.0,
            "fp_payoff": 0.0,
            "extra": 0.0,
            "draw": 0.0,
            "heal": 0.0,
            "cost_red": 0.0,
            "double_fx": 0.0,
            "score_buff": 0.0,
            "extend": 0.0,
            "single": 0.0,
            "trouble": 0.0,
            "engine": 0.0,
            "upgraded": 0.0,
            "cust_levels": 0.0,
        }

        for card in state.deck:
            spec = cat.cards[card.card_id]
            f = cat.card_features(card.card_id, card.customizes)
            tot["score"] += f["score"]
            tot["hits"] += f["hits"]
            tot["good_cond"] += f["good_cond"]
            tot["perfect_cond"] += f["perfect_cond"]
            tot["concentration"] += f["concentration"]
            tot["conc_mult_bonus"] += max(0.0, f["conc_mult"] - 1.0)
            tot["good_imp"] += f["good_imp"]
            tot["conv_imp"] += f["conv_imp"]
            tot["motivation"] += f["motivation"]
            tot["genki"] += f["genki"]
            tot["conv_genki"] += f["conv_genki"] + f["conv_mot"]
            tot["fp_charge"] += f["fp_charge"]
            tot["conv_charge"] += f["conv_charge"]
            tot["enthusiasm"] += f["enthusiasm"]
            tot["strength"] += f["to_strength"]
            tot["preserv"] += f["to_preserv"]
            tot["hold"] += f["hold_card"]
            tot["fp_payoff"] += f["full_power_payoff"]
            tot["extra"] += f["extra_action"]
            tot["draw"] += f["draw"]
            tot["heal"] += f["heal"]
            tot["cost_red"] += f["cost_red"]
            tot["double_fx"] += f["double_fx"]
            tot["score_buff"] += f["score_buff"]
            tot["extend"] += f["extend_turn"]
            tot["engine"] += f["is_growth_engine"]
            if spec.limit == 1:
                tot["single"] += 1.0
            if spec.category == "trouble":
                tot["trouble"] += 1.0
            if spec.upgraded:
                tot["upgraded"] += 1.0
            tot["cust_levels"] += float(card.customize_count())

        # 有效卡组精简度（消耗卡压缩牌库加分，卡组过厚/障碍卡减分）
        effective_size = max(8.5, n - 0.35 * tot["single"] + 1.6 * tot["trouble"])
        density = 12.0 / effective_size

        # 按流派计算核心协同战力
        if plan == "sense":
            good_mult = 1.0 + 0.08 * min(tot["good_cond"], 18.0) + 0.25 * min(tot["perfect_cond"], 6.0)
            conc_term = tot["concentration"] * (1.0 + 0.35 * tot["conc_mult_bonus"])
            burst_term = tot["score"] + 10.0 * tot["hits"] + 4.5 * conc_term
            plan_power = burst_term * good_mult * (1.0 + 0.15 * tot["engine"])
        elif plan == "logic":
            imp_branch = (max(1.0, tot["good_imp"]) ** 1.12) * (1.0 + 0.65 * tot["conv_imp"]) * 4.2
            drive_branch = (
                math.sqrt(max(1.0, tot["motivation"] * max(1.0, tot["genki"])))
                * (1.0 + 0.70 * tot["conv_genki"])
                * 6.5
            )
            plan_power = (1.1 * tot["score"] + imp_branch + drive_branch) * (1.0 + 0.18 * tot["engine"])
        else:  # anomaly
            switch_synergy = min(tot["strength"], tot["preserv"]) * 24.0 + (tot["strength"] + tot["preserv"]) * 7.0
            charge_synergy = (max(1.0, tot["fp_charge"]) ** 1.10) * (1.0 + 0.55 * (tot["fp_payoff"] + tot["conv_charge"])) * 5.0
            plan_power = (1.2 * tot["score"] + switch_synergy + charge_synergy + tot["enthusiasm"] * 5.0 + tot["hold"] * 12.0)

        # 通用节奏 / 增幅 / 定制成长乘数
        tempo = (
            1.0
            + 0.09 * min(tot["extra"], 7.0)
            + 0.05 * min(tot["draw"], 6.0)
            + 0.05 * min(tot["cost_red"], 5.0)
            + 0.14 * min(tot["double_fx"], 3.0)
            + 0.22 * min(tot["score_buff"], 2.0)
            + 0.16 * min(tot["extend"], 2.0)
            + 0.03 * min(tot["cust_levels"], 8.0)
        )
        raw_power = max(40.0, plan_power) * density * tempo
        sustain = (tot["genki"] * 0.14 + tot["heal"] * 0.9 + tot["cost_red"] * 1.2) / max(1.0, n / 10.0)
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
            max_use = len(state.drinks) if stage_spec.stage_key == "finale" else min(1, len(state.drinks))
            scored_slots = sorted(
                range(len(state.drinks)),
                key=lambda idx: self.catalog.drink_score_boost(state.drinks[idx]),
                reverse=True,
            )
            for idx in scored_slots[:max_use]:
                did = state.drinks[idx]
                drink_boost += self.catalog.drink_score_boost(did)
                drink_heal += self.catalog.drink_stamina_heal(did)
                used_drinks.append(idx)

        turn_scale = (stage_spec.turn_count / 8.0) ** 4.1
        stamina_ratio = min(1.0, max(0.45, (state.stamina + drink_heal + sustain * 2.5) / 24.0))

        order_weights = {1: 0.48, 2: 0.31, 3: 0.21}
        attr_scores: List[float] = []
        for i in range(3):
            w = order_weights[state.config.param_order[i]]
            param_mult = 1.0 + (state.params[i] / 95.0) ** 1.15
            s_i = deck_power * w * param_mult * turn_scale * shortfall * drink_boost * stamina_ratio * 2.1
            attr_scores.append(max(200.0, s_i))

        est_cost = max(2.0, stage_spec.stamina_cost - sustain * 0.55 - drink_heal)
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
        noise = max(0.72, min(1.30, rng.gauss(1.0, 0.08)))
        scores = (
            int(round(e0 * noise * rng.uniform(0.94, 1.06))),
            int(round(e1 * noise * rng.uniform(0.94, 1.06))),
            int(round(e2 * noise * rng.uniform(0.94, 1.06))),
        )
        passed = sum(scores) >= stage_spec.pass_score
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

"""N.I.A MASTER 精确数值结算公式模块。

公式系数对齐开源社区计算器 gakumas-tools/utils/nia.js 与 MaaGakumasu/agent/produce/settlement.py。
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

# Regime: (threshold, multiplier, constant)，按 threshold 降序排列
Regime = Tuple[int, float, float]

# NIA MASTER 当前单维属性上限（可由 RunConfig 覆盖）
NIA_MASTER_MAX_PARAM = 2600

# 评级门槛（降序）
RANK_THRESHOLDS: Tuple[Tuple[str, int], ...] = (
    ("S5", 35000),
    ("S4+", 30000),
    ("S4", 26000),
    ("SSS+", 23000),
    ("SSS", 20000),
    ("SS+", 18000),
    ("SS", 16000),
    ("S+", 14500),
    ("S", 13000),
    ("A+", 11500),
    ("A", 10000),
    ("B+", 8000),
    ("B", 6000),
    ("C+", 4500),
    ("C", 3000),
    ("F", 0),
)

# 粉丝投票数 -> 评价分分段表: (min_votes, base_rating, rate_permil)
VOTE_RATING_TABLE: Tuple[Tuple[int, int, int], ...] = (
    (140_000, 5200, 30),
    (120_000, 3800, 40),
    (100_000, 2600, 50),
    (80_001, 1600, 60),
    (60_001, 1200, 65),
    (40_001, 900, 70),
    (20_001, 300, 85),
)

# 各舞台准入最低粉丝投票数
MIN_VOTES_BY_STAGE: Dict[str, int] = {
    "first_low": 0,
    "first_mid": 4_000,
    "melobang": 9_000,
    "galaxy": 25_000,
    "quartet": 40_000,
    "finale": 57_000,
}

# NIA MASTER 试镜三维分项得分 -> 基础属性增量分段表
# quartet / finale 来自 gakumas-tools/utils/nia.js 精确数据；
# melobang (1次试镜) 为基于 pro 曲线与 master 合格分缩放的初始近似表，可通过实机日志校准。
NIA_MASTER_PARAM_REGIMES: Dict[str, Dict[str, Dict[int, Tuple[Regime, ...]]]] = {
    "melobang": {
        "flat": {
            1: (
                (5600, 0.0, 96.0),
                (2800, 0.0055, 65.2),
                (0, 0.0285, 0.5),
            ),
            2: (
                (3800, 0.0, 80.0),
                (1900, 0.0075, 51.5),
                (0, 0.0345, 0.5),
            ),
            3: (
                (2600, 0.0, 65.0),
                (1300, 0.0095, 40.3),
                (0, 0.0405, 0.5),
            ),
        },
        "skew": {
            1: (
                (5600, 0.0, 120.0),
                (2800, 0.0070, 80.8),
                (0, 0.0355, 0.5),
            ),
            2: (
                (3800, 0.0, 72.0),
                (1900, 0.0068, 46.2),
                (0, 0.0310, 0.5),
            ),
            3: (
                (2600, 0.0, 48.0),
                (1300, 0.0070, 29.8),
                (0, 0.0300, 0.0),
            ),
        },
    },
    "galaxy": {
        "flat": {
            1: (
                (45000, 0.0, 125.0),
                (22000, 0.00145, 59.7),
                (0, 0.00415, 0.5),
            ),
            2: (
                (22000, 0.0, 102.0),
                (10800, 0.00245, 48.1),
                (0, 0.00690, 0.5),
            ),
            3: (
                (13000, 0.0, 84.0),
                (6400, 0.00340, 39.8),
                (0, 0.00960, 0.5),
            ),
        },
        "skew": {
            1: (
                (45000, 0.0, 156.0),
                (22000, 0.00180, 75.0),
                (0, 0.00520, 0.5),
            ),
            2: (
                (22000, 0.0, 92.0),
                (10800, 0.00220, 43.6),
                (0, 0.00620, 0.5),
            ),
            3: (
                (13000, 0.0, 62.0),
                (6400, 0.00250, 29.5),
                (0, 0.00710, 0.0),
            ),
        },
    },
    "quartet": {
        "flat": {
            1: (
                (70300, 0.0, 145.0),
                (34210, 0.001194, 61.08),
                (0, 0.002965, 0.5),
            ),
            2: (
                (32870, 0.0, 120.0),
                (16050, 0.00213, 50.0),
                (0, 0.00512, 2.0),
            ),
            3: (
                (18670, 0.0, 98.0),
                (9120, 0.00308, 40.5),
                (0, 0.00741, 1.0),
            ),
        },
        "skew": {
            1: (
                (70750, 0.0, 182.0),
                (34133, 0.00148, 77.3),
                (0, 0.00373, 0.5),
            ),
            2: (
                (32900, 0.0, 109.0),
                (15970, 0.0019, 46.5),
                (0, 0.00475, 1.0),
            ),
            3: (
                (19570, 0.0, 73.0),
                (9000, 0.0023, 30.0),
                (0, 0.0056, 0.0),
            ),
        },
    },
    "finale": {
        "flat": {
            1: (
                (134210, 0.0, 172.0),
                (66600, 0.000756, 70.0),
                (0, 0.0018, 0.5),
            ),
            2: (
                (63750, 0.0, 142.0),
                (31350, 0.001276, 61.0),
                (0, 0.00325, 0.0),
            ),
            3: (
                (36500, 0.0, 116.0),
                (17600, 0.00182, 50.0),
                (0, 0.00465, 0.0),
            ),
        },
        "skew": {
            1: (
                (136070, 0.0, 215.0),
                (65350, 0.000915, 90.5),
                (0, 0.0023, 0.0),
            ),
            2: (
                (63250, 0.0, 129.0),
                (30900, 0.00117, 55.0),
                (0, 0.00295, 0.0),
            ),
            3: (
                (36100, 0.0, 86.0),
                (17800, 0.00136, 37.0),
                (0, 0.003465, 0.0),
            ),
        },
    },
}

# NIA MASTER 试镜总分 -> 粉丝投票数分段表
NIA_MASTER_VOTE_REGIMES: Dict[str, Tuple[Regime, ...]] = {
    "melobang": (
        (16000, 0.0, 9500.0),
        (8000, 0.125, 7500.0),
        (0, 0.850, 1700.0),
    ),
    "galaxy": (
        (150000, 0.0, 15000.0),
        (75000, 0.032, 10200.0),
        (0, 0.105, 4725.0),
    ),
    "quartet": (
        (239970, 0.0, 25334.0),
        (180000, 0.02800776858, 18612.6),
        (119982, 0.08399651702, 8534.93),
        (0, 0.1289162297, 3145.5),
    ),
    "finale": (
        (1200582, 0.0, 32668.0),
        (640882, 0.004126232489, 27714.07),
        (260417, 0.01821637749, 18683.95),
        (0, 0.07592333987, 3656.17),
    ),
}


def eval_piecewise(value: float, regimes: Sequence[Regime]) -> float:
    """按阈值降序匹配第一条分段线性规则。"""
    for threshold, mult, const in regimes:
        if value > threshold:
            return value * mult + const
    return 0.0


def shortfall_penalty_rate(
    params: Sequence[int],
    criteria: Sequence[int],
    fixed_step: float = 0.0979,
    slope: float = 0.1512,
    min_rate: float = 0.35,
) -> float:
    """计算未达审查基准（△ 足切り）时的得分倍率折减系数。"""
    rate = 1.0
    for p, threshold in zip(params, criteria):
        if threshold > 0 and p < threshold:
            rate -= fixed_step + slope * (1.0 - p / float(threshold))
    return max(min_rate, rate)


def resolve_nia_audition(
    params: Sequence[int],
    scores: Sequence[int],
    stage: str,
    param_order: Sequence[int],
    balance: str,
    param_bonuses: Sequence[float],
    challenge_bonus: float,
    affection: int = 10,
    max_param: int = NIA_MASTER_MAX_PARAM,
    param_regimes_override: Optional[Dict[int, Sequence[Regime]]] = None,
    vote_regimes_override: Optional[Sequence[Regime]] = None,
) -> Tuple[List[int], int]:
    """结算单次 NIA MASTER 试镜后的三维属性与粉丝投票增量。

    Args:
        params: 试镜前三维 [Vo, Da, Vi]
        scores: 试镜内打出的分项得分 [s_Vo, s_Da, s_Vi]
        stage: 舞台名 ("melobang" / "galaxy" / "quartet" / "finale")
        param_order: 偶像三维顺位 [o_Vo, o_Da, o_Vi]，值域 {1, 2, 3}
        balance: "flat" 或 "skew"
        param_bonuses: 偶像与支援卡三维育成加成百分比 [b_Vo, b_Da, b_Vi]
        challenge_bonus: 挑战 P 物品提供的试镜属性加成百分比
        affection: 亲爱度等级（10 级为 1.0x，每 +1 级 +5%）
        max_param: 单维属性上限

    Returns:
        (试镜后三维 [Vo, Da, Vi], 本场获得粉丝投票数)
    """
    param_regimes_by_order = (
        param_regimes_override
        if param_regimes_override is not None
        else NIA_MASTER_PARAM_REGIMES[stage][balance]
    )
    vote_regimes = (
        vote_regimes_override
        if vote_regimes_override is not None
        else NIA_MASTER_VOTE_REGIMES[stage]
    )

    new_params: List[int] = []
    for i in range(3):
        regimes = param_regimes_by_order[param_order[i]]
        gained = math.floor(eval_piecewise(scores[i], regimes))
        bonus = math.floor(gained * param_bonuses[i] / 100.0)
        chal = math.floor(gained * challenge_bonus / 100.0) + math.floor(
            bonus * challenge_bonus / 100.0
        )
        new_params.append(min(int(params[i] + gained + bonus + chal), max_param))

    total_score = int(sum(scores))
    raw_votes = math.ceil(eval_piecewise(total_score, vote_regimes))
    # 严格整数缩放：1 + 0.05 * (affection - 10) = (20 + affection - 10) / 20
    affection_num = max(1, 20 + (affection - 10))
    gained_votes = (raw_votes * affection_num) // 20
    return new_params, max(0, int(gained_votes))


def rank_for_score(score: int) -> str:
    """按终局培育评价分查对应评级。"""
    for rank, bound in RANK_THRESHOLDS:
        if score >= bound:
            return rank
    return "F"


def vote_rating(votes: int) -> int:
    """根据最终粉丝投票数计算投票部分评价分。"""
    for bound, base, rate_permil in VOTE_RATING_TABLE:
        if votes >= bound:
            return base + (votes * rate_permil) // 1000
    return 0


def nia_final_evaluation(params: Sequence[int], votes: int) -> Dict[str, object]:
    """严格整数版 NIA 终局评价分计算（对齐 settlement.py / nia.js）。"""
    p_rating = (int(params[0]) + int(params[1]) + int(params[2])) * 23 // 10
    v_rating = vote_rating(int(votes))
    total = p_rating + v_rating
    return {
        "score": total,
        "rank": rank_for_score(total),
        "parameter_rating": p_rating,
        "vote_rating": v_rating,
    }

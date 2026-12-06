"""NIA MASTER 26 周日程骨架、试镜档位、偶像编成配置与领域随机化参数。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from .catalog import BALANCE_BY_IDOL, PARAM_ORDER_BY_IDOL, get_catalog
from .formulas import NIA_MASTER_MAX_PARAM


@dataclass(frozen=True)
class AuditionStageSpec:
    stage_key: str  # 对应 formulas.py 中的分段表 key
    display_name: str
    min_votes: int  # 准入最低粉丝投票数
    pass_score: int  # 1 位/合格目标总分
    criteria: Tuple[int, int, int]  # 三维审查基准 [Vo, Da, Vi]
    turn_count: int
    stamina_cost: int

    def for_param_order(self, param_order: Tuple[int, int, int]) -> "AuditionStageSpec":
        """将试镜三维审查基准按角色流行顺位 (1=主属性/最高, 2=次属性, 3=副属性/最低) 映射到 [Vo, Da, Vi]。"""
        hi, mid, lo = sorted(self.criteria, reverse=True)
        rank_to_val = {1: hi, 2: mid, 3: lo}
        aligned = (
            rank_to_val.get(param_order[0], mid),
            rank_to_val.get(param_order[1], mid),
            rank_to_val.get(param_order[2], mid),
        )
        if aligned == self.criteria:
            return self
        return AuditionStageSpec(
            stage_key=self.stage_key,
            display_name=self.display_name,
            min_votes=self.min_votes,
            pass_score=self.pass_score,
            criteria=aligned,
            turn_count=self.turn_count,
            stamina_cost=self.stamina_cost,
        )


@dataclass
class DomainRandomizationConfig:
    """外层黑盒概率的领域随机化开关，用于增强 Sim-to-Real 策略鲁棒性。"""

    enabled: bool = True
    sp_rate_range: Tuple[float, float] = (0.28, 0.52)
    work_great_success_range: Tuple[float, float] = (0.20, 0.45)
    support_event_rate_range: Tuple[float, float] = (0.18, 0.35)
    shop_price_jitter: float = 0.10


@dataclass
class RunConfig:
    """单次 NIA MASTER 育成的静态编成配置（默认绑定官方全量 P 偶像卡库）。

    示例 p_idol_id:
      - 21: 藤田ことね [世界一可愛い私] (SSR / logic / goodImpressionTurns)
      - 19: 花海咲季 [Fighting My Way] (SSR / sense / goodConditionTurns)
      - 20: 月村手毬 [Luna say maybe] (SSR / sense / concentration)
      - 24: 倉本千奈 [Wonder Scale] (SSR / logic / motivation)
      - 可设 random_plan="all"|"sense"|"logic"|"anomaly" 每局随机抽 SSR 偶像做全流派泛化训练
    """

    p_idol_id: int = 21
    random_plan: Optional[str] = None  # None | "sense" | "logic" | "anomaly" | "all"
    max_plv: int = 65  # 制作人等级上限，用于过滤可抽卡池与饮料池
    init_params: Tuple[int, int, int] = (140, 210, 175)
    param_bonuses: Tuple[float, float, float] = (18.0, 26.0, 22.0)  # 支援+偶像三维加成(%)
    challenge_param_bonus: float = 40.0  # 3 挑战 P 物品属性加成(%)
    max_param: int = NIA_MASTER_MAX_PARAM
    init_stamina: int = 38
    max_stamina: int = 38
    init_p_points: int = 120
    affection: int = 15  # 亲爱度等级
    keychain_votes_per_2_cards: int = 3000  # NIA 钥匙扣每获得 2 张卡 +3000 票
    domain_rand: DomainRandomizationConfig = field(default_factory=DomainRandomizationConfig)

    # 运行时自动从 GameCatalog 补全的字段（可由 resolve_idol_meta 填充）
    idol_name: str = ""
    plan: str = ""
    recommended_effect: str = ""
    param_order: Tuple[int, int, int] = (3, 1, 2)
    balance: str = "skew"

    def __post_init__(self) -> None:
        self.apply_p_idol(self.p_idol_id)

    def apply_p_idol(self, p_idol_id: int) -> None:
        cat = get_catalog()
        p_idol = cat.p_idols[p_idol_id]
        self.p_idol_id = p_idol_id
        self.idol_name = f"{p_idol.idol_name} [{p_idol.title}]"
        self.plan = p_idol.plan
        self.recommended_effect = p_idol.recommended_effect
        self.param_order = PARAM_ORDER_BY_IDOL.get(p_idol.idol_id, (1, 2, 3))
        self.balance = BALANCE_BY_IDOL.get(p_idol.idol_id, "flat")


# NIA MASTER 26 周日程骨架
NIA_MASTER_WEEK_SCHEDULE: Dict[int, Tuple[str, ...]] = {
    1: ("lesson_vo", "lesson_da", "lesson_vi"),
    2: ("work", "outing", "activity"),
    3: ("lesson_vo", "lesson_da", "lesson_vi", "rest"),
    4: ("work", "shop", "outing", "rest"),
    5: ("lesson_vo", "lesson_da", "lesson_vi", "rest"),
    6: ("work", "activity", "shop", "rest"),
    7: ("lesson_vo", "lesson_da", "lesson_vi", "rest"),
    8: ("guidance", "shop", "outing", "rest"),
    9: ("audition_1",),
    10: ("work", "outing", "activity", "rest"),
    11: ("lesson_vo", "lesson_da", "lesson_vi", "rest"),
    12: ("work", "shop", "outing", "rest"),
    13: ("lesson_vo", "lesson_da", "lesson_vi", "rest"),
    14: ("work", "activity", "shop", "rest"),
    15: ("lesson_vo", "lesson_da", "lesson_vi", "rest"),
    16: ("guidance", "shop", "outing", "rest"),
    17: ("audition_2",),
    18: ("work", "outing", "activity", "rest"),
    19: ("lesson_vo", "lesson_da", "lesson_vi", "rest"),
    20: ("work", "shop", "outing", "rest"),
    21: ("guidance", "lesson_vo", "lesson_da", "lesson_vi", "rest"),
    22: ("work", "activity", "shop", "rest"),
    23: ("lesson_vo", "lesson_da", "lesson_vi", "rest"),
    24: ("work", "shop", "outing", "rest"),
    25: ("guidance", "shop", "outing", "rest"),
    26: ("audition_3",),
}

# 3 次试镜可选舞台档位（低 -> 高）
AUDITION_TIERS_BY_WEEK: Dict[int, Tuple[AuditionStageSpec, ...]] = {
    9: (
        AuditionStageSpec("melobang", "1次-基础", 0, 2600, (240, 320, 280), 8, 8),
        AuditionStageSpec("melobang", "1次-Melobang", 9000, 3800, (300, 420, 360), 8, 10),
    ),
    17: (
        AuditionStageSpec("galaxy", "2次-Galaxy", 25000, 24000, (520, 720, 620), 10, 12),
        AuditionStageSpec("quartet", "2次-Quartet", 40000, 42000, (680, 920, 780), 10, 14),
    ),
    26: (
        AuditionStageSpec("quartet", "最终-次高档", 40000, 95000, (900, 1250, 1050), 12, 16),
        AuditionStageSpec("finale", "最终-FINALE", 57000, 170000, (1150, 1650, 1350), 12, 18),
    ),
}


def lesson_base_gain(week: int, is_sp: bool) -> int:
    if week <= 8:
        return 105 if is_sp else 65
    if week <= 16:
        return 145 if is_sp else 95
    return 185 if is_sp else 120


def lesson_stamina_cost(week: int, is_sp: bool) -> int:
    if week <= 8:
        return 7 if is_sp else 5
    if week <= 16:
        return 9 if is_sp else 6
    return 10 if is_sp else 7

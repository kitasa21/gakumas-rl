"""NIA MASTER 26 周日程骨架、MVP 卡池/定制词条/道具配置及领域随机化参数。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .formulas import NIA_MASTER_MAX_PARAM


@dataclass(frozen=True)
class CardSpec:
    """卡牌元数据（无 Master 表时的内置语义特征，接入 GKMSUINet 时以 card_id 对齐）。"""

    card_id: str
    name: str
    category: str  # "active" | "mental" | "trouble"
    rarity: str  # "N" | "R" | "SR" | "SSR" | "T"
    plan: str  # "sense" | "logic" | "anomaly" | "free"
    cost: int  # 体力/元气消耗
    base_score: float  # 直接输出分强度
    buff_growth: float  # 核心流派资源成长（如好印象/干劲/好调/集中/全力值）
    conversion_scale: float  # 资源转分系数（如按好印象/元气转分）
    guard_gain: float  # 元气/护盾收益
    heal_gain: float  # 体力回复
    extra_action: bool = False  # 是否再动
    single_use: bool = False  # 是否一场限一次（消耗）
    deletable: bool = True
    upgradable: bool = True
    customizable: bool = True
    shop_price: int = 80
    # 角色标签用于构造实体联动边 (t_rel)
    tags: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CustomizeOption:
    """特别指导可附加的定制词条（对应 Master 表 ProduceCardCustomize）。"""

    customize_id: str
    name: str
    p_cost: int
    score_delta: float = 0.0
    growth_delta: float = 0.0
    conversion_delta: float = 0.0
    cost_delta: int = 0
    add_extra_action: bool = False


@dataclass(frozen=True)
class DrinkSpec:
    drink_id: str
    name: str
    rarity: str  # "R" | "SR" | "SSR"
    score_boost: float  # 试镜输出增益系数
    stamina_heal: int = 0
    shop_price: int = 60


@dataclass(frozen=True)
class AuditionStageSpec:
    stage_key: str  # 对应 formulas.py 中的分段表 key
    display_name: str
    min_votes: int  # 准入最低粉丝投票数
    pass_score: int  # 1 位/合格目标总分
    criteria: Tuple[int, int, int]  # 三维审查基准 [Vo, Da, Vi]
    turn_count: int
    stamina_cost: int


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
    """单次 NIA MASTER 育成的静态编成配置。"""

    idol_name: str = "藤田ことね(MVP-Logic)"
    plan: str = "logic"  # "sense" | "logic" | "anomaly"
    param_order: Tuple[int, int, int] = (3, 1, 2)  # [Vo顺位, Da顺位, Vi顺位]
    balance: str = "skew"  # "flat" | "skew"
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


# NIA MASTER 26 周日程骨架
# 1..26 周中，第 9 / 17 / 26 周固定为 1 次 / 2 次 / 最终试镜；
# 第 8 / 16 / 21 / 25 周开放特别指导（MASTER 单次最多可定制 2 张卡）；
# 其余周开放自主课 / 营业 / 商谈 / 外出 / 活动 / 休息（按 NIA 节奏排布）。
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

# 自主课程基础属性成长（随周数递增）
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


# 内置逻辑·好印象流派 MVP 卡池（后续可直接替换为 Master 表 ProduceCard.yaml/csv 全量导入）
MVP_CARD_CATALOG: Dict[str, CardSpec] = {
    # 初始基础卡
    "basic_appeal": CardSpec("basic_appeal", "基本アピール", "active", "N", "free", 2, 10, 0, 0, 0, 0, shop_price=40, tags=("basic",)),
    "basic_pose": CardSpec("basic_pose", "基本ポーズ", "mental", "N", "free", 1, 0, 1.5, 0, 4, 0, shop_price=40, tags=("basic", "guard")),
    "basic_smile": CardSpec("basic_smile", "基本スマイル", "mental", "N", "logic", 2, 0, 3.0, 0, 2, 0, shop_price=50, tags=("basic", "impression")),
    "trouble_sleepy": CardSpec("trouble_sleepy", "眠気", "trouble", "T", "free", 0, 0, 0, 0, 0, 0, upgradable=False, customizable=False, shop_price=0, tags=("trouble",)),
    # 固有卡
    "idol_sig": CardSpec("idol_sig", "固有スキル(好印象)", "active", "SSR", "logic", 3, 20, 6.0, 1.8, 4, 0, single_use=True, deletable=False, shop_price=0, tags=("intrinsic", "impression", "conversion")),
    # 好印象成长引擎卡
    "card_imp_r1": CardSpec("card_imp_r1", "ラブリーウインク", "mental", "R", "logic", 2, 0, 5.0, 0, 3, 0, shop_price=65, tags=("impression",)),
    "card_imp_sr1": CardSpec("card_imp_sr1", "ハートの合図", "mental", "SR", "logic", 3, 0, 8.5, 0, 4, 0, extra_action=True, single_use=True, shop_price=95, tags=("impression", "extra")),
    "card_imp_ssr1": CardSpec("card_imp_ssr1", "200%スマイル", "mental", "SSR", "logic", 4, 0, 13.0, 0, 6, 0, extra_action=True, single_use=True, shop_price=145, tags=("impression", "extra", "engine")),
    "card_imp_ssr2": CardSpec("card_imp_ssr2", "虹色ドリーマー", "mental", "SSR", "logic", 3, 0, 11.0, 0, 8, 0, single_use=True, shop_price=140, tags=("impression", "engine")),
    # 好印象转分爆发卡
    "card_conv_r1": CardSpec("card_conv_r1", "きらめきステップ", "active", "R", "logic", 3, 12, 1.0, 1.1, 0, 0, shop_price=70, tags=("conversion",)),
    "card_conv_sr1": CardSpec("card_conv_sr1", "トキメキの瞬間", "active", "SR", "logic", 4, 18, 2.0, 1.9, 0, 0, shop_price=105, tags=("conversion",)),
    "card_conv_ssr1": CardSpec("card_conv_ssr1", "輝くキミへ", "active", "SSR", "logic", 5, 28, 3.0, 3.1, 0, 0, single_use=True, shop_price=155, tags=("conversion", "finisher")),
    "card_conv_ssr2": CardSpec("card_conv_ssr2", "スターライトライブ", "active", "SSR", "logic", 4, 22, 0, 2.6, 0, 0, extra_action=True, shop_price=150, tags=("conversion", "extra")),
    # 续航 / 滤抽 / 元气辅助卡
    "card_guard_r1": CardSpec("card_guard_r1", "元気な挨拶", "mental", "R", "logic", 1, 0, 2.5, 0, 9, 0, shop_price=60, tags=("guard", "impression")),
    "card_heal_sr1": CardSpec("card_heal_sr1", "深呼吸", "mental", "SR", "free", 0, 0, 2.0, 0, 6, 4, extra_action=True, single_use=True, shop_price=90, tags=("heal", "extra")),
    "card_cycle_sr1": CardSpec("card_cycle_sr1", "手書きのメッセージ", "mental", "SR", "logic", 2, 0, 4.5, 0.8, 5, 0, extra_action=True, shop_price=100, tags=("cycle", "impression", "extra")),
}

# 初始牌组构成
MVP_INITIAL_DECK_IDS: Tuple[str, ...] = (
    "idol_sig",
    "basic_appeal",
    "basic_appeal",
    "basic_pose",
    "basic_pose",
    "basic_smile",
    "basic_smile",
    "card_imp_r1",
)

# 特别指导定制词条池（NIA MASTER 核心）
MVP_CUSTOMIZE_OPTIONS: Tuple[CustomizeOption, ...] = (
    CustomizeOption("cust_score_up", "打分数值强化", p_cost=70, score_delta=12.0, conversion_delta=0.45),
    CustomizeOption("cust_growth_up", "流派层数+3", p_cost=80, growth_delta=3.5),
    CustomizeOption("cust_cost_down", "消耗体力-2", p_cost=65, cost_delta=-2),
    CustomizeOption("cust_extra_act", "追加再动(限高费)", p_cost=120, add_extra_action=True, growth_delta=1.5),
)

# 饮料库
MVP_DRINK_CATALOG: Dict[str, DrinkSpec] = {
    "drink_tea_r": DrinkSpec("drink_tea_r", "ルイボスティー", "R", score_boost=0.10, shop_price=50),
    "drink_herb_sr": DrinkSpec("drink_herb_sr", "おしゃれハーブティー", "SR", score_boost=0.18, shop_price=80),
    "drink_soda_ssr": DrinkSpec("drink_soda_ssr", "プロテインソーダ", "SSR", score_boost=0.28, shop_price=110),
    "drink_heal_r": DrinkSpec("drink_heal_r", "リカバリードリンク", "R", score_boost=0.04, stamina_heal=6, shop_price=55),
}

"""官方 gakumas-data 全量图鉴加载与多流派 DSL 语义解析器。

数据来源: gakumas-tools/gakumas-tools (packages/gakumas-data/csv, BSD-3-Clause)
支持全部 935 张技能卡（含强化版）、111 条特别指导定制词条、28 瓶 P 饮料、537 件 P 道具与 168 张 P 偶像卡。
覆盖感性（好调/集中）、理性（好印象/干劲）、非凡（强气/温存/全力）全部 7 种推荐效果。
"""

from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "gakumas_data")

# 来自 gakumas-tools/utils/nia.js 的偶像三维顺位 [Vo, Da, Vi] 与成长均衡型
PARAM_ORDER_BY_IDOL: Dict[int, Tuple[int, int, int]] = {
    1: (3, 2, 1),  # 花海咲季
    2: (1, 2, 3),  # 月村手毬
    3: (3, 1, 2),  # 藤田ことね
    4: (1, 3, 2),  # 有村麻央
    5: (3, 2, 1),  # 葛城リーリヤ
    6: (3, 1, 2),  # 倉本千奈
    7: (3, 1, 2),  # 紫雲清夏
    8: (1, 2, 3),  # 篠澤広
    9: (3, 2, 1),  # 姫崎莉波
    10: (2, 1, 3),  # 花海佑芽
    11: (2, 3, 1),  # 十王星南
    12: (1, 3, 2),  # 秦谷美鈴
    13: (2, 1, 3),  # 雨夜燕
    14: (1, 2, 3),
}

BALANCE_BY_IDOL: Dict[int, str] = {
    1: "flat",
    2: "skew",
    3: "skew",
    4: "skew",
    5: "flat",
    6: "skew",
    7: "skew",
    8: "flat",
    9: "flat",
    10: "flat",
    11: "flat",
    12: "skew",
    13: "skew",
    14: "flat",
}

SHOP_PRICE_BY_RARITY: Dict[str, int] = {
    "N": 45,
    "R": 65,
    "SR": 100,
    "SSR": 145,
    "L": 160,
    "T": 0,
}

DRINK_PRICE_BY_RARITY: Dict[str, int] = {
    "R": 50,
    "SR": 80,
    "SSR": 115,
}


@dataclass(frozen=True)
class RealCardSpec:
    id: int
    name: str
    rarity: str  # N | R | SR | SSR | L | T
    category: str  # active | mental | trouble
    plan: str  # free | sense | logic | anomaly
    unlock_plv: int
    upgraded: bool
    unique: bool
    source_type: str  # default | produce | pIdol | support
    p_idol_id: Optional[int]
    force_initial_hand: bool
    conditions: str
    cost: str
    actions: str
    limit: int  # 0 表示不限次，1 表示一场限 1 次
    effects: str
    available_customizations: Tuple[int, ...]
    base_id: int
    upgraded_id: Optional[int]
    shop_price: int

    @property
    def deletable(self) -> bool:
        return self.source_type != "pIdol"

    @property
    def upgradable(self) -> bool:
        return (not self.upgraded) and (self.upgraded_id is not None)


@dataclass(frozen=True)
class RealCustomizeSpec:
    id: int
    alias: str
    name: str
    ctype: str  # score | buff | effect | cost | genki
    prices: Tuple[int, ...]  # 每级消耗 P 点，例如 (40, 70)
    max_level: int
    force_initial_hand: bool
    conditions: str
    cost: str
    actions: str
    limit: str
    effects: str

    def price_for_next_level(self, current_level: int) -> Optional[int]:
        if current_level >= self.max_level:
            return None
        if current_level < len(self.prices):
            return self.prices[current_level]
        return self.prices[-1] if self.prices else 70


@dataclass(frozen=True)
class RealDrinkSpec:
    id: int
    name: str
    rarity: str
    plan: str
    unlock_plv: int
    actions: str
    shop_price: int


@dataclass(frozen=True)
class RealPItemSpec:
    id: int
    name: str
    rarity: str
    upgraded: bool
    plan: str
    mode: str
    source_type: str
    p_idol_id: Optional[int]
    effects: str


@dataclass(frozen=True)
class RealPIdolSpec:
    id: int
    idol_id: int
    idol_name: str
    title: str
    rarity: str
    plan: str
    recommended_effect: str


# ---------------------------------------------------------------------- DSL 语义解析
def _sum_matches(pattern: str, text: str) -> float:
    return sum(float(m) for m in re.findall(pattern, text))


def _max_match(pattern: str, text: str, default: float = 0.0) -> float:
    vals = [float(m) for m in re.findall(pattern, text)]
    return max(vals) if vals else default


def _extract_level_block(text: str, level: int) -> str:
    """从 customization.effects 中提取指定 level:k { ... } 的文本；若无 level 块则返回全文。"""
    if "level:" not in text:
        return text
    out: List[str] = []
    # 按 level:N { 切分
    parts = re.split(r"level:(\d+)\s*\{", text)
    # parts = [prefix, lv1, body1, lv2, body2, ...]
    for i in range(1, len(parts) - 1, 2):
        lv = int(parts[i])
        if lv == level:
            # 去掉最外层末尾右花括号
            body = parts[i + 1].rstrip()
            if body.endswith("}"):
                body = body[:-1]
            out.append(body)
    return " ".join(out) if out else text


def parse_dsl_semantics(cost_str: str, actions_str: str, effects_str: str, conditions_str: str = "") -> Dict[str, float]:
    """将 gakumas-data 的 DSL 表达式解析为覆盖全 7 流派的结构化语义字典。"""
    body = f"{actions_str}; {effects_str}"

    # 费用拆解
    stamina_cost = _sum_matches(r"(?:cost|stamina|fixedStamina)-=(\d+(?:\.\d+)?)", cost_str)
    buff_cost = _sum_matches(
        r"(?:goodConditionTurns|concentration|goodImpressionTurns|motivation|fullPowerCharge)-=(\d+(?:\.\d+)?)",
        cost_str,
    )

    # 直接得分与段数
    direct_scores = [float(m) for m in re.findall(r"(?<![.\w])score\+=(\d+(?:\.\d+)?)", body)]
    score_val = sum(direct_scores)
    score_hits = float(len(direct_scores))
    # 支持 scoreTimes / repeat
    times_mult = _max_match(r"scoreTimes\+=(\d+)", body, 0.0)
    if times_mult > 0 and score_hits > 0:
        score_hits += times_mult

    # 各类资源转分系数
    conv_imp = sum(
        float(m or 1.0)
        for m in re.findall(r"score\+=goodImpressionTurns(?:\*(\d+(?:\.\d+)?))?", body)
    )
    conv_genki = sum(
        float(m or 1.0)
        for m in re.findall(r"score\+=genki(?:\*(\d+(?:\.\d+)?))?", body)
    )
    conv_mot = sum(
        float(m or 1.0)
        for m in re.findall(r"score\+=motivation(?:\*(\d+(?:\.\d+)?))?", body)
    )
    conv_charge = sum(
        float(m or 1.0)
        for m in re.findall(r"score\+=(?:cumulativeFullPowerCharge|fullPowerCharge)(?:\*(\d+(?:\.\d+)?))?", body)
    )
    if conv_imp > 0 or conv_genki > 0 or conv_mot > 0 or conv_charge > 0:
        score_hits = max(score_hits, 1.0)

    # 感性 (Sense)
    good_cond = _sum_matches(r"(?<![.\w])goodConditionTurns\+=(\d+(?:\.\d+)?)", body)
    perfect_cond = _sum_matches(r"(?<![.\w])perfectConditionTurns\+=(\d+(?:\.\d+)?)", body)
    concentration = _sum_matches(r"(?<![.\w])concentration\+=(\d+(?:\.\d+)?)", body)
    conc_mult = _max_match(r"concentrationMultiplier=(\d+(?:\.\d+)?)", body, 1.0)

    # 理性 (Logic)
    good_imp = _sum_matches(r"(?<![.\w])goodImpressionTurns\+=(\d+(?:\.\d+)?)", body)
    if re.search(r"goodImpressionTurns\*=([\d.]+)", body):
        good_imp += 6.0  # 翻倍好印象极强引擎
    motivation = _sum_matches(r"(?<![.\w])motivation\+=(\d+(?:\.\d+)?)", body)
    genki = _sum_matches(r"(?<![.\w])(?:fixedGenki|genki)\+=(\d+(?:\.\d+)?)", body)

    # 非凡 (Anomaly)
    fp_charge = _sum_matches(r"(?<![.\w])fullPowerCharge\+=(\d+(?:\.\d+)?)", body)
    enthusiasm = _sum_matches(r"(?<![.\w])enthusiasm\+=(\d+(?:\.\d+)?)", body)
    to_strength = 1.0 if re.search(r"setStance\(strength2?\)", body) else 0.0
    to_preserv = 1.0 if re.search(r"setStance\((?:preservation2?|leisure)\)", body) else 0.0
    hold_card = 1.0 if re.search(r"\bhold(?:ThisCard|Selected|Card)\b", body) else 0.0
    full_power_payoff = 1.0 if ("isFullPower" in conditions_str or "isFullPower" in body) else 0.0

    # 通用节奏 / 续航 / 增幅
    extra_action = 1.0 if "cardUsesRemaining+=" in body else 0.0
    draw_cnt = float(len(re.findall(r"\b(?:drawCard|moveRandomToHand|moveSelectedToHand|addCardToHand|exchangeHand)\b", body)))
    heal = _sum_matches(r"(?:fixedStamina|stamina)\+=(\d+(?:\.\d+)?)", body)
    cost_red = 1.0 if re.search(r"\b(?:halfCostTurns|costReduction|nullifyCostCards|nullifyCostActiveCards)\+=", body) else 0.0
    double_fx = 1.0 if "doubleCardEffectCards+=" in body else 0.0
    score_buff = _sum_matches(r"setScoreBuff\((\d+(?:\.\d+)?)", body)
    extend_turn = _sum_matches(r"turnsRemaining\+=(\d+)", body)
    has_persistent = 1.0 if "at:" in body else 0.0
    is_growth_engine = 1.0 if re.search(r"set(?:GoodImpression|Concentration|Motivation|FullPowerCharge|GoodCondition)Turns?(?:Buff|EffectBuff|TimesBuff)", body) else 0.0

    return {
        "stamina_cost": stamina_cost,
        "buff_cost": buff_cost,
        "score": score_val,
        "hits": score_hits,
        "conv_imp": conv_imp,
        "conv_genki": conv_genki,
        "conv_mot": conv_mot,
        "conv_charge": conv_charge,
        "good_cond": good_cond,
        "perfect_cond": perfect_cond,
        "concentration": concentration,
        "conc_mult": conc_mult,
        "good_imp": good_imp,
        "motivation": motivation,
        "genki": genki,
        "fp_charge": fp_charge,
        "enthusiasm": enthusiasm,
        "to_strength": to_strength,
        "to_preserv": to_preserv,
        "hold_card": hold_card,
        "full_power_payoff": full_power_payoff,
        "extra_action": extra_action,
        "draw": draw_cnt,
        "heal": heal,
        "cost_red": cost_red,
        "double_fx": double_fx,
        "score_buff": score_buff,
        "extend_turn": extend_turn,
        "has_persistent": has_persistent,
        "is_growth_engine": is_growth_engine,
    }


def apply_customization_deltas(
    base_feats: Dict[str, float],
    cust: RealCustomizeSpec,
    level: int,
) -> Dict[str, float]:
    """将特别指导定制词条（精确到 level 1/2/3）的增量叠加到卡牌语义特征上。"""
    feats = dict(base_feats)
    if level <= 0:
        return feats
    eff_text = _extract_level_block(cust.effects, level)
    text = f"{cust.cost}; {cust.actions}; {eff_text}"

    feats["score"] += _sum_matches(r"(?:g\.)?score\+=(\d+(?:\.\d+)?)", text)
    feats["hits"] += _sum_matches(r"(?:g\.)?scoreTimes\+=(\d+)", text)
    feats["good_cond"] += _sum_matches(r"(?:g\.)?goodConditionTurns\+=(\d+(?:\.\d+)?)", text)
    feats["perfect_cond"] += _sum_matches(r"(?:g\.)?perfectConditionTurns\+=(\d+(?:\.\d+)?)", text)
    feats["concentration"] += _sum_matches(r"(?:g\.)?concentration\+=(\d+(?:\.\d+)?)", text)
    feats["good_imp"] += _sum_matches(r"(?:g\.)?goodImpressionTurns\+=(\d+(?:\.\d+)?)", text)
    feats["motivation"] += _sum_matches(r"(?:g\.)?motivation\+=(\d+(?:\.\d+)?)", text)
    feats["genki"] += _sum_matches(r"(?:g\.)?(?:fixedGenki|genki)\+=(\d+(?:\.\d+)?)", text)
    feats["fp_charge"] += _sum_matches(r"(?:g\.)?fullPowerCharge\+=(\d+(?:\.\d+)?)", text)
    feats["enthusiasm"] += _sum_matches(r"(?:g\.)?enthusiasm\+=(\d+(?:\.\d+)?)", text)
    # 减费定制（例如 g.cost-=2 或 g.cost+=2 注意符号）
    feats["stamina_cost"] = max(0.0, feats["stamina_cost"] - _sum_matches(r"g\.cost\+=(\d+(?:\.\d+)?)", text))
    feats["stamina_cost"] = max(0.0, feats["stamina_cost"] - _sum_matches(r"cost-=(\d+(?:\.\d+)?)", cust.cost))
    if "cardUsesRemaining+=" in text:
        feats["extra_action"] = 1.0
    if "drawCard" in text:
        feats["draw"] += 1.0
    if "halfCostTurns+=" in text:
        feats["cost_red"] = 1.0
    if "setStance(strength" in text:
        feats["to_strength"] = 1.0
    if "setStance(preservation" in text:
        feats["to_preserv"] = 1.0
    return feats


class GameCatalog:
    """全量官方图鉴管理器（单例缓存，进程内只加载一次 CSV）。"""

    def __init__(self, data_dir: str = DATA_DIR) -> None:
        self.data_dir = data_dir
        self.idols: Dict[int, str] = {}
        self.p_idols: Dict[int, RealPIdolSpec] = {}
        self.cards: Dict[int, RealCardSpec] = {}
        self.customizations: Dict[int, RealCustomizeSpec] = {}
        self.drinks: Dict[int, RealDrinkSpec] = {}
        self.p_items: Dict[int, RealPItemSpec] = {}

        self._base_card_feats: Dict[int, Dict[str, float]] = {}
        self._card_tags: Dict[int, Tuple[str, ...]] = {}
        self._drink_feats: Dict[int, Dict[str, float]] = {}
        self._p_item_triggers: Dict[int, Tuple[str, ...]] = {}

        self._load_all()

    def _load_all(self) -> None:
        # 1. idols.csv
        with open(os.path.join(self.data_dir, "idols.csv"), "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                self.idols[int(row["id"])] = row["name"]

        # 2. p_idols.csv
        with open(os.path.join(self.data_dir, "p_idols.csv"), "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                iid = int(row["idolId"])
                self.p_idols[int(row["id"])] = RealPIdolSpec(
                    id=int(row["id"]),
                    idol_id=iid,
                    idol_name=self.idols.get(iid, f"Idol#{iid}"),
                    title=row["title"],
                    rarity=row["rarity"],
                    plan=row["plan"],
                    recommended_effect=row["recommendedEffect"],
                )

        # 3. customizations.csv
        with open(os.path.join(self.data_dir, "customizations.csv"), "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                prices = tuple(int(x) for x in row["price"].split(",") if x.strip())
                self.customizations[int(row["id"])] = RealCustomizeSpec(
                    id=int(row["id"]),
                    alias=row["alias"],
                    name=row["name"],
                    ctype=row["type"],
                    prices=prices or (70,),
                    max_level=int(row["max"] or 1),
                    force_initial_hand=(row["forceInitialHand"] == "TRUE"),
                    conditions=row["conditions"],
                    cost=row["cost"],
                    actions=row["actions"],
                    limit=row["limit"],
                    effects=row["effects"],
                )

        # 4. skill_cards.csv（两遍扫描以精确配对 base <-> upgraded+）
        raw_cards: List[Dict[str, str]] = []
        with open(os.path.join(self.data_dir, "skill_cards.csv"), "r", encoding="utf-8") as fh:
            raw_cards = list(csv.DictReader(fh))

        by_name_key: Dict[Tuple[str, str, str, str], int] = {}
        for row in raw_cards:
            if row["upgraded"] == "TRUE":
                key = (row["name"].rstrip("+"), row["plan"], row["sourceType"], row["pIdolId"])
                by_name_key[key] = int(row["id"])

        base_by_name_key: Dict[Tuple[str, str, str, str], int] = {}
        for row in raw_cards:
            if row["upgraded"] == "FALSE":
                key = (row["name"], row["plan"], row["sourceType"], row["pIdolId"])
                base_by_name_key[key] = int(row["id"])

        for row in raw_cards:
            cid = int(row["id"])
            upgraded = row["upgraded"] == "TRUE"
            key = (row["name"].rstrip("+"), row["plan"], row["sourceType"], row["pIdolId"])
            base_id = cid if not upgraded else base_by_name_key.get(key, cid)
            upg_id = cid if upgraded else by_name_key.get(key)
            cust_ids = tuple(int(x) for x in row["availableCustomizations"].split(",") if x.strip())
            p_idol_id = int(row["pIdolId"]) if row["pIdolId"].strip() else None
            limit = int(row["limit"]) if row["limit"].strip().isdigit() else 0

            spec = RealCardSpec(
                id=cid,
                name=row["name"],
                rarity=row["rarity"],
                category=row["type"],
                plan=row["plan"],
                unlock_plv=int(row["unlockPlv"] or 1),
                upgraded=upgraded,
                unique=(row["unique"] == "TRUE"),
                source_type=row["sourceType"],
                p_idol_id=p_idol_id,
                force_initial_hand=(row["forceInitialHand"] == "TRUE"),
                conditions=row["conditions"],
                cost=row["cost"],
                actions=row["actions"],
                limit=limit,
                effects=row["effects"],
                available_customizations=cust_ids,
                base_id=base_id,
                upgraded_id=upg_id,
                shop_price=SHOP_PRICE_BY_RARITY.get(row["rarity"], 80),
            )
            self.cards[cid] = spec
            feats = parse_dsl_semantics(spec.cost, spec.actions, spec.effects, spec.conditions)
            self._base_card_feats[cid] = feats
            self._card_tags[cid] = self._derive_tags(spec, feats)

        # 5. p_drinks.csv
        with open(os.path.join(self.data_dir, "p_drinks.csv"), "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                did = int(row["id"])
                spec = RealDrinkSpec(
                    id=did,
                    name=row["name"],
                    rarity=row["rarity"],
                    plan=row["plan"],
                    unlock_plv=int(row["unlockPlv"] or 1),
                    actions=row["actions"],
                    shop_price=DRINK_PRICE_BY_RARITY.get(row["rarity"], 65),
                )
                self.drinks[did] = spec
                self._drink_feats[did] = parse_dsl_semantics("", spec.actions, "")

        # 6. p_items.csv
        with open(os.path.join(self.data_dir, "p_items.csv"), "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                pid = int(row["id"])
                p_idol_id = int(row["pIdolId"]) if row["pIdolId"].strip() else None
                spec = RealPItemSpec(
                    id=pid,
                    name=row["name"],
                    rarity=row["rarity"],
                    upgraded=(row["upgraded"] == "TRUE"),
                    plan=row["plan"],
                    mode=row["mode"],
                    source_type=row["sourceType"],
                    p_idol_id=p_idol_id,
                    effects=row["effects"],
                )
                self.p_items[pid] = spec
                self._p_item_triggers[pid] = self._derive_item_triggers(spec.effects)

    @staticmethod
    def _derive_tags(spec: RealCardSpec, f: Dict[str, float]) -> Tuple[str, ...]:
        tags: List[str] = []
        if spec.source_type == "default":
            tags.append("basic")
        if spec.source_type == "pIdol":
            tags.append("intrinsic")
        if spec.category == "trouble":
            tags.append("trouble")
        if f["good_cond"] > 0 or f["perfect_cond"] > 0:
            tags.append("good_cond")
        if f["concentration"] > 0:
            tags.append("concentration")
        if f["good_imp"] > 0:
            tags.append("good_imp")
        if f["conv_imp"] > 0:
            tags.append("conv_imp")
        if f["motivation"] > 0:
            tags.append("motivation")
        if f["genki"] >= 4:
            tags.append("genki")
        if f["conv_genki"] > 0 or f["conv_mot"] > 0:
            tags.append("conv_genki")
        if f["to_strength"] > 0:
            tags.append("strength")
        if f["to_preserv"] > 0:
            tags.append("preservation")
        if f["fp_charge"] > 0:
            tags.append("fp_charge")
        if f["full_power_payoff"] > 0 or f["conv_charge"] > 0:
            tags.append("fp_payoff")
        if f["extra_action"] > 0:
            tags.append("extra")
        if f["score"] >= 14 or f["hits"] >= 2:
            tags.append("direct_burst")
        return tuple(tags)

    @staticmethod
    def _derive_item_triggers(effects: str) -> Tuple[str, ...]:
        trigs: List[str] = []
        if "goodImpressionTurns" in effects:
            trigs.append("good_imp")
        if "motivation" in effects:
            trigs.append("motivation")
        if "genki" in effects:
            trigs.append("genki")
        if "goodConditionTurns" in effects or "perfectConditionTurns" in effects:
            trigs.append("good_cond")
        if "concentration" in effects:
            trigs.append("concentration")
        if "stance" in effects or "Strength" in effects or "Preservation" in effects:
            trigs.append("strength")
            trigs.append("preservation")
        if "fullPower" in effects or "FullPower" in effects:
            trigs.append("fp_charge")
            trigs.append("fp_payoff")
        if "activeCardUsed" in effects or "cardUsed[active]" in effects:
            trigs.append("active")
        return tuple(trigs)

    # ------------------------------------------------------------------ 对外查询 API
    def card_features(self, card_id: int, customizes: Sequence[Tuple[int, int]] = ()) -> Dict[str, float]:
        feats = self._base_card_feats[card_id]
        if not customizes:
            return feats
        out = dict(feats)
        for cust_id, lv in customizes:
            cspec = self.customizations.get(cust_id)
            if cspec is not None and lv > 0:
                out = apply_customization_deltas(out, cspec, lv)
        return out

    def card_tags(self, card_id: int) -> Tuple[str, ...]:
        return self._card_tags[card_id]

    def drink_features(self, drink_id: int) -> Dict[str, float]:
        return self._drink_feats[drink_id]

    def p_item_triggers(self, item_id: int) -> Tuple[str, ...]:
        return self._p_item_triggers.get(item_id, ())

    def drink_score_boost(self, drink_id: int) -> float:
        """评估单瓶真实饮料在试镜中的输出增益系数（用于 Surrogate 与启发式基线）。"""
        d = self.drinks[drink_id]
        f = self._drink_feats[drink_id]
        boost = 0.04
        boost += f["score_buff"] * 0.75
        boost += 0.16 if f["extra_action"] > 0 else 0.0
        boost += 0.18 if f["double_fx"] > 0 else 0.0
        boost += 0.15 if f["extend_turn"] > 0 else 0.0
        boost += 0.03 * (f["good_cond"] + f["concentration"] + f["good_imp"] + f["motivation"] + f["fp_charge"])
        boost += 0.10 * f["perfect_cond"]
        boost += 0.12 * f["conv_imp"]
        boost += 0.06 * f["draw"]
        boost += 0.08 if (f["to_strength"] > 0 or f["to_preserv"] > 0) else 0.0
        boost += 0.08 if "addRandomUpgradedSSR" in d.actions or "upgradeHand" in d.actions else 0.0
        return min(0.45, boost)

    def drink_stamina_heal(self, drink_id: int) -> int:
        return int(round(self._drink_feats[drink_id]["heal"]))

    def available_customizations_for(self, card_id: int) -> Tuple[RealCustomizeSpec, ...]:
        spec = self.cards[card_id]
        return tuple(self.customizations[cid] for cid in spec.available_customizations if cid in self.customizations)

    def draft_pool_for_plan(self, plan: str, max_plv: int = 65) -> List[int]:
        """返回指定流派（含通用 free）在培育中可抽到的全部官方基础技能卡 ID 列表。"""
        return [
            cid
            for cid, spec in self.cards.items()
            if spec.source_type == "produce"
            and (not spec.upgraded)
            and spec.category != "trouble"
            and spec.rarity in ("R", "SR", "SSR")
            and spec.plan in ("free", plan)
            and spec.unlock_plv <= max_plv
        ]

    def drink_pool_for_plan(self, plan: str, max_plv: int = 65) -> List[int]:
        """返回指定流派（含通用 free）可获取的全部官方饮料 ID 列表。"""
        return [
            did
            for did, spec in self.drinks.items()
            if spec.plan in ("free", plan) and spec.unlock_plv <= max_plv
        ]

    def signature_card_for_p_idol(self, p_idol_id: int) -> Optional[int]:
        for cid, spec in self.cards.items():
            if spec.source_type == "pIdol" and spec.p_idol_id == p_idol_id and not spec.upgraded:
                return cid
        return None

    def signature_p_item_for_p_idol(self, p_idol_id: int) -> Optional[int]:
        for pid, spec in self.p_items.items():
            if spec.source_type == "pIdol" and spec.p_idol_id == p_idol_id and not spec.upgraded:
                return pid
        return None

    def starter_deck_for_p_idol(self, p_idol_id: int) -> List[int]:
        """根据 P 偶像卡流派与推荐效果构造真实初始牌组（8 张基础卡 + 固有卡）。"""
        p_idol = self.p_idols[p_idol_id]
        rec = p_idol.recommended_effect
        sig = self.signature_card_for_p_idol(p_idol_id)
        if p_idol.plan == "sense":
            if rec == "goodConditionTurns":
                deck = [1, 1, 3, 3, 13, 15, 15, 5]
            else:
                deck = [1, 1, 3, 3, 13, 17, 17, 7]
        elif p_idol.plan == "logic":
            if rec == "goodImpressionTurns":
                deck = [1, 1, 3, 3, 13, 19, 19, 9]
            else:
                deck = [1, 1, 3, 3, 13, 21, 21, 11]
        else:  # anomaly
            if rec == "strength":
                deck = [1, 3, 13, 368, 368, 370, 376, 374]
            elif rec == "preservation":
                deck = [1, 3, 13, 376, 376, 368, 374, 372]
            else:  # fullPower
                deck = [1, 3, 13, 374, 374, 372, 376, 368]
        if sig is not None:
            deck = [sig] + deck[:7]
        return deck


_DEFAULT_CATALOG: Optional[GameCatalog] = None


def get_catalog() -> GameCatalog:
    global _DEFAULT_CATALOG
    if _DEFAULT_CATALOG is None:
        _DEFAULT_CATALOG = GameCatalog()
    return _DEFAULT_CATALOG

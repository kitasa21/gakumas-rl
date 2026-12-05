"""随机策略 vs 启发式规则策略在 NIA MASTER 官方全卡池上的对照基准脚本。"""

from __future__ import annotations

import argparse
import os
import random
import statistics
import sys
import time
from collections import Counter
from typing import List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gakumas_rl.catalog import get_catalog
from gakumas_rl.config import RunConfig
from gakumas_rl.encoder import OuterEncoder
from gakumas_rl.nia_env import ActionChoice, NIAEnv, Phase, TROUBLE_SLEEPY_ID


def random_policy(env: NIAEnv, actions: List[ActionChoice], rng: random.Random) -> int:
    return rng.randrange(len(actions))


def heuristic_policy(env: NIAEnv, actions: List[ActionChoice], rng: random.Random) -> int:
    """支持全 3 大流派 (sense / logic / anomaly) 的官方全卡池启发式基线。"""
    s = env.state
    assert s is not None
    cat = env.catalog
    next_aud = env.next_audition_spec(s)

    if s.phase == Phase.WEEK_ACTION:
        if s.stamina <= 9:
            for prefer in ("outing", "rest"):
                for i, a in enumerate(actions):
                    if a.payload.get("action_type") == prefer:
                        return i
        if s.p_points >= 110:
            for i, a in enumerate(actions):
                if a.payload.get("action_type") == "guidance":
                    return i
        if s.votes < next_aud.min_votes:
            for i, a in enumerate(actions):
                if a.payload.get("action_type") == "work":
                    return i
        best_i, best_val = 0, -1e9
        for i, a in enumerate(actions):
            wt = a.payload.get("action_type")
            val = 0.0
            if wt.startswith("lesson_"):
                idx = a.payload["attr_idx"]
                shortfall = max(0, next_aud.criteria[idx] - s.params[idx])
                headroom = s.config.max_param - s.params[idx]
                val = a.payload["est_param_gain"] * (1.4 if a.payload["is_sp"] else 0.9) + shortfall * 0.45
                if headroom < 150:
                    val -= 200.0
            elif wt == "work":
                val = 115.0 + (45.0 if s.votes < 120_000 else 0.0)
            elif wt == "shop":
                val = 95.0 if s.p_points >= 160 else 10.0
            elif wt == "activity":
                val = 75.0
            elif wt == "outing":
                val = 50.0 + (60.0 if s.stamina < 16 else 0.0)
            elif wt == "rest":
                val = 20.0
            if val > best_val:
                best_val, best_i = val, i
        return best_i

    if s.phase == Phase.WORK_CHOICE:
        if s.stamina <= 10:
            return max(range(len(actions)), key=lambda i: actions[i].payload["stamina_delta"])
        return max(
            range(len(actions)),
            key=lambda i: actions[i].payload["votes"] / 100.0
            + actions[i].payload["param_gain"] * 0.8
            + (35.0 if actions[i].payload.get("grant_card") else 0.0),
        )

    if s.phase == Phase.AUDITION_TIER:
        return len(actions) - 1

    if s.phase == Phase.CARD_DRAFT:
        best_i, best_val = len(actions) - 1, -1e9
        rarity_score = {"SSR": 50.0, "SR": 28.0, "R": 12.0, "N": 0.0}
        rec = s.config.recommended_effect
        for i, a in enumerate(actions):
            if a.kind == "draft_card":
                card = a.payload["card"]
                spec = cat.cards[card.card_id]
                f = cat.card_features(card.card_id)
                val = rarity_score.get(spec.rarity, 0.0) + (14.0 if spec.upgraded else 0.0)
                val += 14.0 * f["extra_action"] + 8.0 * f["double_fx"] + 6.0 * f["is_growth_engine"]
                if rec == "goodImpressionTurns" and (f["good_imp"] > 0 or f["conv_imp"] > 0):
                    val += 20.0
                elif rec == "motivation" and (f["motivation"] > 0 or f["conv_genki"] > 0):
                    val += 20.0
                elif rec == "goodConditionTurns" and (f["good_cond"] > 0 or f["perfect_cond"] > 0):
                    val += 20.0
                elif rec == "concentration" and (f["concentration"] > 0 or f["hits"] >= 2):
                    val += 20.0
                elif rec in ("strength", "preservation") and (f["to_strength"] > 0 or f["to_preserv"] > 0):
                    val += 20.0
                elif rec == "fullPower" and (f["fp_charge"] > 0 or f["full_power_payoff"] > 0):
                    val += 20.0
                if len(s.deck) >= 18 and spec.rarity == "R" and (s.cards_acquired_count % 2 == 0):
                    val -= 25.0
                if val > best_val:
                    best_val, best_i = val, i
            elif a.kind == "ctrl_skip":
                val = 14.0 if len(s.deck) >= 18 else -10.0
                if val > best_val:
                    best_val, best_i = val, i
        return best_i

    if s.phase == Phase.SHOP_MENU:
        for i, a in enumerate(actions):
            if a.kind == "shop_delete" and any(
                c.card_id == TROUBLE_SLEEPY_ID or cat.cards[c.card_id].source_type == "default" for c in s.deck
            ):
                return i
        for i, a in enumerate(actions):
            if a.kind == "shop_upgrade":
                return i
        for i, a in enumerate(actions):
            if a.kind == "shop_card" and cat.cards[a.payload["card"].card_id].rarity == "SSR":
                return i
        for i, a in enumerate(actions):
            if a.kind == "shop_drink" and len(s.drinks) < 3 and cat.drink_score_boost(a.payload["drink_id"]) >= 0.16:
                return i
        for i, a in enumerate(actions):
            if a.kind == "ctrl_leave":
                return i

    if s.phase == Phase.SPECIAL_GUIDANCE:
        if s.ctx.get("selected_card_idx") is None:
            best_i, best_val = len(actions) - 1, -1.0
            rarity_rank = {"SSR": 3, "SR": 2, "R": 1, "N": 0}
            for i, a in enumerate(actions):
                if a.kind == "guidance_pick_card":
                    c = s.deck[a.payload["deck_idx"]]
                    spec = cat.cards[c.card_id]
                    # 优先给已强化的 SSR/SR 附加定制词条，其次强化核心 SSR
                    val = rarity_rank.get(spec.rarity, 0) * 10.0 + (8.0 if spec.upgraded else 0.0)
                    if val > best_val:
                        best_val, best_i = val, i
            return best_i
        # 已选卡：选增益最高的词条或强化
        best_i, best_val = len(actions) - 1, -1.0
        for i, a in enumerate(actions):
            if a.kind == "guidance_apply_cust":
                pcard = a.payload["preview_card"]
                f = cat.card_features(pcard.card_id, pcard.customizes)
                val = f["score"] + 4.0 * (f["good_imp"] + f["concentration"] + f["good_cond"] + f["motivation"] + f["fp_charge"])
                val += 15.0 * f["extra_action"]
                if val > best_val:
                    best_val, best_i = val, i
        return best_i

    if s.phase == Phase.CARD_EDIT:
        op = s.ctx["op"]
        if op == "delete":
            return min(
                range(len(actions)),
                key=lambda i: 999
                if actions[i].kind != "edit_card"
                else (
                    0
                    if s.deck[actions[i].payload["deck_idx"]].card_id == TROUBLE_SLEEPY_ID
                    else (1 if cat.cards[s.deck[actions[i].payload["deck_idx"]].card_id].source_type == "default" else 10)
                ),
            )
        if op in ("upgrade", "copy"):
            rarity_rank = {"SSR": 3, "SR": 2, "R": 1, "N": 0, "T": -1}
            return max(
                range(len(actions)),
                key=lambda i: -999
                if actions[i].kind != "edit_card"
                else rarity_rank.get(cat.cards[s.deck[actions[i].payload["deck_idx"]].card_id].rarity, 0),
            )

    if s.phase == Phase.DRINK_MANAGE:
        new_boost = cat.drink_score_boost(s.ctx["new_drink_id"])
        worst_slot = min(range(len(s.drinks)), key=lambda i: cat.drink_score_boost(s.drinks[i]))
        if new_boost > cat.drink_score_boost(s.drinks[worst_slot]):
            return worst_slot
        return len(actions) - 1

    return 0


def evaluate_policy(
    name: str,
    policy_fn,
    episodes: int,
    config: Optional[RunConfig] = None,
    with_encoder: bool = False,
) -> None:
    env = NIAEnv(config=config)
    enc = OuterEncoder() if with_encoder else None
    rng = random.Random(12345)

    t0 = time.perf_counter()
    total_steps = 0
    scores: List[int] = []
    passed = 0
    ranks = Counter()

    for ep in range(episodes):
        state, _ = env.reset(seed=ep)
        done = False
        while not done:
            actions = env.legal_actions()
            if enc is not None:
                enc.encode(env, state, actions)
            act_idx = policy_fn(env, actions, rng)
            state, _, done, _, info = env.step(act_idx)
            total_steps += 1
        if not info.get("failed", False):
            passed += 1
            ev = info["evaluation"]
            scores.append(int(ev["score"]))
            ranks[ev["rank"]] += 1
        else:
            ranks["FAIL"] += 1

    dt = max(1e-6, time.perf_counter() - t0)
    pass_rate = 100.0 * passed / episodes
    mean_s = statistics.mean(scores) if scores else 0.0
    med_s = statistics.median(scores) if scores else 0.0
    max_s = max(scores) if scores else 0
    print(f"=== {name} ({episodes} episodes, encode={with_encoder}) ===")
    print(f"  Throughput : {episodes / dt:,.1f} ep/s | {total_steps / dt:,.0f} steps/s (avg {total_steps / episodes:.1f} steps/ep)")
    print(f"  Pass rate  : {pass_rate:.1f}% ({passed}/{episodes})")
    print(f"  Eval score : mean={mean_s:,.0f} | median={med_s:,.0f} | max={max_s:,.0f}")
    print(f"  Ranks      : {dict(ranks.most_common())}")


def main() -> None:
    parser = argparse.ArgumentParser(description="NIA MASTER 全卡池外层模拟器基准测试")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--p-idol-id", type=int, default=21, help="指定 P 偶像 ID (21=藤田ことねSSR, 19=花海咲季SSR)")
    parser.add_argument("--random-plan", type=str, default="", help="可选: sense | logic | anomaly | all")
    parser.add_argument("--with-encoder", action="store_true")
    args = parser.parse_args()

    cfg = RunConfig(p_idol_id=args.p_idol_id, random_plan=args.random_plan or None)
    print(f"Config: {cfg.idol_name} | plan={cfg.plan} | rec={cfg.recommended_effect} | random_plan={cfg.random_plan}")
    evaluate_policy("Random Policy", random_policy, args.episodes, config=cfg, with_encoder=args.with_encoder)
    evaluate_policy("Heuristic Policy", heuristic_policy, args.episodes, config=cfg, with_encoder=args.with_encoder)


if __name__ == "__main__":
    main()

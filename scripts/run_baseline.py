"""随机策略 vs 启发式规则策略在 NIA MASTER 外层无头模拟器上的对照基准脚本。

用途：
1. 验证 26 周全流程采样速度（episodes/s & steps/s）；
2. 验证模拟器对“好策略 vs 差策略”具备清晰的评价分与过关率区分度（RL 可学习信号）。
"""

from __future__ import annotations

import argparse
import os
import random
import statistics
import sys
import time
from collections import Counter
from typing import List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gakumas_rl.config import MVP_CARD_CATALOG, MVP_DRINK_CATALOG
from gakumas_rl.encoder import OuterEncoder
from gakumas_rl.nia_env import ActionChoice, NIAEnv, NIAState, Phase


def random_policy(env: NIAEnv, actions: List[ActionChoice], rng: random.Random) -> int:
    return rng.randrange(len(actions))


def heuristic_policy(env: NIAEnv, actions: List[ActionChoice], rng: random.Random) -> int:
    """参考 MaaGakumasu 思路的轻量启发式基线，用于对照与 BC 冷启动数据生成。"""
    s = env.state
    assert s is not None
    next_aud = env.next_audition_spec(s)

    if s.phase == Phase.WEEK_ACTION:
        # 低体力优先外出/休息
        if s.stamina <= 9:
            for prefer in ("outing", "rest"):
                for i, a in enumerate(actions):
                    if a.payload.get("action_type") == prefer:
                        return i
        # 有特别指导且 P 点充足时优先定制（NIA MASTER 核心提分点）
        if s.p_points >= 120:
            for i, a in enumerate(actions):
                if a.payload.get("action_type") == "guidance":
                    return i
        # 缺粉丝投票解锁最高档试镜时优先营业
        if s.votes < next_aud.min_votes:
            for i, a in enumerate(actions):
                if a.payload.get("action_type") == "work":
                    return i
        # 优先 SP 课（优先补未达审查基准或高顺位且未接近上限的属性）
        best_i, best_val = 0, -1e9
        for i, a in enumerate(actions):
            wt = a.payload.get("action_type")
            val = 0.0
            if wt.startswith("lesson_"):
                idx = a.payload["attr_idx"]
                shortfall = max(0, next_aud.criteria[idx] - s.params[idx])
                headroom = s.config.max_param - s.params[idx]
                val = a.payload["est_param_gain"] * (1.4 if a.payload["is_sp"] else 0.9)
                val += shortfall * 0.45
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
        # 体力足选扣体高收益/高票，低体力选稳健回体
        if s.stamina <= 10:
            return max(range(len(actions)), key=lambda i: actions[i].payload["stamina_delta"])
        return max(
            range(len(actions)),
            key=lambda i: actions[i].payload["votes"] / 100.0
            + actions[i].payload["param_gain"] * 0.8
            + (35.0 if actions[i].payload.get("grant_card") else 0.0),
        )

    if s.phase == Phase.AUDITION_TIER:
        # 尽量挑战已解锁的最高舞台（除非明显打不过）
        return len(actions) - 1

    if s.phase == Phase.CARD_DRAFT:
        # 统计现有成长卡与转分卡数量，保持引擎与爆发平衡
        imp_cnt = sum(1 for c in s.deck if "impression" in MVP_CARD_CATALOG[c.card_id].tags)
        conv_cnt = sum(1 for c in s.deck if "conversion" in MVP_CARD_CATALOG[c.card_id].tags)
        best_i, best_val = len(actions) - 1, -1e9
        rarity_score = {"SSR": 50.0, "SR": 28.0, "R": 12.0, "N": 0.0}
        for i, a in enumerate(actions):
            if a.kind == "draft_card":
                card = a.payload["card"]
                spec = MVP_CARD_CATALOG[card.card_id]
                val = rarity_score.get(spec.rarity, 0.0) + card.upgrade * 14.0
                if "impression" in spec.tags and imp_cnt <= conv_cnt + 2:
                    val += 18.0
                if "conversion" in spec.tags and conv_cnt < imp_cnt:
                    val += 22.0
                if spec.extra_action:
                    val += 16.0
                # 卡组过厚时适当控卡（除非差1张触发 NIA 钥匙扣）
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
        # 优先强化核心卡 / 删基础障碍卡 / 买 SSR 卡或高增益饮料
        for i, a in enumerate(actions):
            if a.kind == "shop_delete" and any(
                c.card_id == "trouble_sleepy" or "basic" in MVP_CARD_CATALOG[c.card_id].tags for c in s.deck
            ):
                return i
        for i, a in enumerate(actions):
            if a.kind == "shop_upgrade":
                return i
        for i, a in enumerate(actions):
            if a.kind == "shop_card" and MVP_CARD_CATALOG[a.payload["card"].card_id].rarity == "SSR":
                return i
        for i, a in enumerate(actions):
            if a.kind == "shop_drink" and len(s.drinks) < 3 and MVP_DRINK_CATALOG[a.payload["drink_id"]].score_boost >= 0.18:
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
                    spec = MVP_CARD_CATALOG[c.card_id]
                    val = rarity_rank.get(spec.rarity, 0) * 10.0 + (5.0 if "conversion" in spec.tags else 0.0)
                    if val > best_val:
                        best_val, best_i = val, i
            return best_i
        # 选最高增益词条
        best_i, best_val = len(actions) - 1, -1.0
        for i, a in enumerate(actions):
            if a.kind == "guidance_apply_cust":
                opt = a.payload["option"]
                val = opt.score_delta + opt.growth_delta * 3.0 + opt.conversion_delta * 25.0 + (20.0 if opt.add_extra_action else 0.0)
                if val > best_val:
                    best_val, best_i = val, i
        return best_i

    if s.phase == Phase.CARD_EDIT:
        op = s.ctx["op"]
        if op == "delete":
            # 优先删障碍卡、其次基础卡
            return min(
                range(len(actions)),
                key=lambda i: 999
                if actions[i].kind != "edit_card"
                else (
                    0
                    if s.deck[actions[i].payload["deck_idx"]].card_id == "trouble_sleepy"
                    else (1 if "basic" in MVP_CARD_CATALOG[s.deck[actions[i].payload["deck_idx"]].card_id].tags else 10)
                ),
            )
        if op in ("upgrade", "copy"):
            rarity_rank = {"SSR": 3, "SR": 2, "R": 1, "N": 0, "T": -1}
            return max(
                range(len(actions)),
                key=lambda i: -999
                if actions[i].kind != "edit_card"
                else rarity_rank.get(MVP_CARD_CATALOG[s.deck[actions[i].payload["deck_idx"]].card_id].rarity, 0),
            )

    if s.phase == Phase.DRINK_MANAGE:
        new_boost = MVP_DRINK_CATALOG[s.ctx["new_drink_id"]].score_boost
        worst_slot = min(range(len(s.drinks)), key=lambda i: MVP_DRINK_CATALOG[s.drinks[i]].score_boost)
        if new_boost > MVP_DRINK_CATALOG[s.drinks[worst_slot]].score_boost:
            return worst_slot
        return len(actions) - 1

    return 0


def evaluate_policy(name: str, policy_fn, episodes: int, with_encoder: bool = False) -> None:
    env = NIAEnv()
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
    parser = argparse.ArgumentParser(description="NIA MASTER 外层无头模拟器基准测试")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--with-encoder", action="store_true", help="同时测算 OuterEncoder 编码开销")
    args = parser.parse_args()

    evaluate_policy("Random Policy", random_policy, args.episodes, with_encoder=args.with_encoder)
    evaluate_policy("Heuristic Policy", heuristic_policy, args.episodes, with_encoder=args.with_encoder)


if __name__ == "__main__":
    main()

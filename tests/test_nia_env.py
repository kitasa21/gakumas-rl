"""NIA MASTER 官方全量 935 卡池无头模拟器、公式与编码器单元测试。"""

from __future__ import annotations

import json
import os
import py_compile
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gakumas_rl.batching import collate_observations_np
from gakumas_rl.catalog import get_catalog
from gakumas_rl.config import RunConfig
from gakumas_rl.encoder import G_CAT_DIM, G_NUM_DIM, OuterEncoder, T_EXT_DIM, T_NUM_DIM
from gakumas_rl.formulas import nia_final_evaluation, rank_for_score, resolve_nia_audition
from gakumas_rl.nia_env import CardInstance, NIAEnv, Phase
from scripts.train_bc_ppo import collect_bc_dataset


class TestNIAFormulas(unittest.TestCase):
    def test_nia_final_evaluation_exact(self) -> None:
        res = nia_final_evaluation([1800, 2200, 1600], 145_000)
        self.assertEqual(res["parameter_rating"], 12880)
        self.assertEqual(res["vote_rating"], 9550)
        self.assertEqual(res["score"], 22430)
        self.assertEqual(res["rank"], "SSS")
        self.assertEqual(rank_for_score(23000), "SSS+")

    def test_resolve_nia_audition_finale_saturation(self) -> None:
        new_params, gained_votes = resolve_nia_audition(
            params=[1000, 1500, 1200],
            scores=[40000, 150000, 70000],
            stage="finale",
            param_order=(3, 1, 2),
            balance="skew",
            param_bonuses=(20.0, 25.0, 15.0),
            challenge_bonus=40.0,
            affection=10,
            max_param=2600,
        )
        self.assertEqual(new_params[0], 1000 + 86 + 17 + 40)
        self.assertEqual(new_params[1], 1500 + 215 + 53 + 107)
        self.assertEqual(new_params[2], 1200 + 129 + 19 + 58)
        self.assertGreater(gained_votes, 15000)


class TestOfficialCatalogAndEnv(unittest.TestCase):
    def test_catalog_loaded_all_plans(self) -> None:
        cat = get_catalog()
        self.assertGreaterEqual(len(cat.cards), 900)
        self.assertGreaterEqual(len(cat.customizations), 100)
        self.assertGreaterEqual(len(cat.drinks), 25)
        self.assertGreaterEqual(len(cat.p_items), 500)
        self.assertGreaterEqual(len(cat.p_idols), 150)
        for plan in ("sense", "logic", "anomaly"):
            self.assertGreaterEqual(len(cat.draft_pool_for_plan(plan)), 45)
            self.assertGreaterEqual(len(cat.drink_pool_for_plan(plan)), 12)

    def test_multi_plan_random_episodes_no_deadlock(self) -> None:
        env = NIAEnv(config=RunConfig(random_plan="all"))
        enc = OuterEncoder()
        rng = random.Random(2026)
        plans_seen = set()

        for ep in range(45):
            state, _ = env.reset(seed=2000 + ep)
            plans_seen.add(state.config.plan)
            terminated = False
            steps = 0
            while not terminated:
                actions = env.legal_actions()
                self.assertGreater(len(actions), 0, f"死锁于 plan={state.config.plan} week={state.week} phase={state.phase}")
                obs = enc.encode(env, state, actions)
                T = len(obs["t_kind"])
                self.assertEqual(obs["g_num"].shape, (G_NUM_DIM,))
                self.assertEqual(obs["g_cat"].shape, (G_CAT_DIM,))
                self.assertEqual(obs["t_num"].shape, (T, T_NUM_DIM))
                self.assertEqual(obs["t_ext"].shape, (T, T_EXT_DIM))
                self.assertEqual(obs["t_rel"].shape, (T, T))
                self.assertEqual(obs["a_tok"].shape, (len(actions),))
                self.assertTrue(all(0 <= int(idx) < T for idx in obs["a_tok"]))

                state, _, terminated, truncated, info = env.step(rng.randrange(len(actions)))
                self.assertFalse(truncated)
                self.assertGreaterEqual(state.stamina, 0)
                self.assertLessEqual(state.stamina, state.max_stamina)
                self.assertLessEqual(len(state.drinks), env.MAX_DRINKS)
                self.assertGreaterEqual(state.rest_remaining, 0)
                self.assertTrue(all(0 <= p <= state.config.max_param for p in state.params))
                steps += 1
                self.assertLess(steps, 350)

            self.assertEqual(state.phase, Phase.TERMINAL)
            self.assertIn("evaluation", info)

        # 确认 3 大流派全部覆盖
        self.assertEqual(plans_seen, {"sense", "logic", "anomaly"})

    def test_clone_determinism(self) -> None:
        env = NIAEnv()
        env.reset(seed=42)
        for _ in range(15):
            if env.state.phase == Phase.TERMINAL:
                break
            env.step(0)

        branch_a = env.clone()
        branch_b = env.clone()
        for desired in (0, 0, 1, 0, 0, 1, 0):
            if branch_a.state.phase == Phase.TERMINAL:
                break
            la = branch_a.legal_actions()
            lb = branch_b.legal_actions()
            self.assertEqual(len(la), len(lb))
            idx = desired % len(la)
            sa, ra, ta, _, _ = branch_a.step(idx)
            sb, rb, tb, _, _ = branch_b.step(idx)
            self.assertEqual(ra, rb)
            self.assertEqual(ta, tb)
            self.assertEqual(sa.params, sb.params)
            self.assertEqual(sa.votes, sb.votes)
            self.assertEqual([c.key() for c in sa.deck], [c.key() for c in sb.deck])

    def test_real_special_guidance_customize_and_relations(self) -> None:
        cat = get_catalog()
        env = NIAEnv()
        enc = OuterEncoder()
        state, _ = env.reset(seed=7)

        # 校验 NIA 钥匙扣每拿 2 张卡 +3000 票
        v0 = state.votes
        env._acquire_card(state, CardInstance(24))
        self.assertEqual(state.votes, v0)
        env._acquire_card(state, CardInstance(25))  # 軽い足取り+，带真实 availableCustomizations="65,68,18"
        self.assertEqual(state.votes, v0 + 3000)

        # 触发特别指导并选中 軽い足取り+ (deck 末尾)
        state.p_points = 300
        target_idx = len(state.deck) - 1
        state.phase = Phase.SPECIAL_GUIDANCE
        state.ctx = {
            "remaining_slots": 2,
            "selected_card_idx": target_idx,
            "guidance_options": env._card_guidance_options(state, state.deck[target_idx]),
        }
        self.assertGreaterEqual(len(state.ctx["guidance_options"]), 1)
        actions = env.legal_actions()
        obs = enc.encode(env, state, actions)
        # bit 7: 改造预览 <-> 原卡；bit 6: 24(基礎) 与 25(+) 共享同一 base_id
        self.assertTrue(bool((obs["t_rel"] & (1 << 7)).any()))
        self.assertTrue(bool((obs["t_rel"] & (1 << 6)).any()))

        # 回归测试：在特别指导中选中卡再取消，必须将该卡移出本轮候选，杜绝贪婪死循环
        cancel_idx = next(i for i, a in enumerate(actions) if a.kind == "ctrl_leave" and a.payload.get("cancel_pick"))
        env.step(cancel_idx)
        next_actions = env.legal_actions()
        remaining_pick_indices = [a.payload["deck_idx"] for a in next_actions if a.kind == "guidance_pick_card"]
        self.assertNotIn(target_idx, remaining_pick_indices)

    def test_batching_bc_and_colab_notebook(self) -> None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        py_compile.compile(os.path.join(root, "gakumas_rl", "model.py"), doraise=True)
        py_compile.compile(os.path.join(root, "scripts", "train_bc_ppo.py"), doraise=True)

        all_obs, all_act, all_ret = collect_bc_dataset(episodes=3, seed=77, config=RunConfig(random_plan="all"))
        self.assertGreater(len(all_obs), 100)
        batch = collate_observations_np(all_obs[:16])
        self.assertEqual(batch["t_num"].shape[2], T_NUM_DIM)
        self.assertEqual(batch["g_num"].shape, (16, G_NUM_DIM))

        nb_path = os.path.join(root, "notebooks", "train_colab.ipynb")
        with open(nb_path, "r", encoding="utf-8") as fh:
            nb = json.load(fh)
        self.assertGreaterEqual(len(nb["cells"]), 5)

    def test_direction_a_engine_bridge_and_surrogate_encoding(self) -> None:
        from gakumas_rl.config import AUDITION_TIERS_BY_WEEK
        from gakumas_rl.engine_bridge import GakumasEngineEvaluator, state_to_engine_request
        from gakumas_rl.surrogate import S_CAT_DIM, S_EXT_DIM, S_NUM_DIM, collate_snapshots_np, encode_audition_snapshot

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for rel in (
            ("gakumas_rl", "surrogate.py"),
            ("gakumas_rl", "engine_bridge.py"),
            ("scripts", "collect_surrogate_data.py"),
            ("scripts", "train_surrogate.py"),
            ("scripts", "eval_real_engine.py"),
        ):
            py_compile.compile(os.path.join(root, *rel), doraise=True)

        nb_a = os.path.join(root, "notebooks", "train_colab_direction_a.ipynb")
        with open(nb_a, "r", encoding="utf-8") as fh:
            nb = json.load(fh)
        self.assertGreaterEqual(len(nb["cells"]), 6)

        env = NIAEnv(config=RunConfig(random_plan="anomaly"))
        enc = OuterEncoder()
        st, _ = env.reset(seed=99)
        # 校验 encode_batch 与逐个 encode 完全一致
        env2 = NIAEnv(config=RunConfig(random_plan="anomaly"))
        st2, _ = env2.reset(seed=100)
        batch_obs = enc.encode_batch([env, env2], [st, st2])
        single_0 = enc.encode(env, st)
        single_1 = enc.encode(env2, st2)
        self.assertEqual(batch_obs[0]["g_num"].tolist(), single_0["g_num"].tolist())
        self.assertEqual(batch_obs[1]["g_num"].tolist(), single_1["g_num"].tolist())

        spec = AUDITION_TIERS_BY_WEEK[9][1]
        snap = encode_audition_snapshot(st, spec, enc)
        b = collate_snapshots_np([snap, snap])
        self.assertEqual(b["s_num"].shape, (2, S_NUM_DIM))
        self.assertEqual(b["s_cat"].shape, (2, S_CAT_DIM))
        self.assertEqual(b["t_ext"].shape[2], S_EXT_DIM)

        # 真实调用 Node.js gakumas-engine 跑 2 场真打牌
        req = state_to_engine_request(st, spec, num_rollouts=2, seed=99)
        with GakumasEngineEvaluator(num_workers=1, num_rollouts=2) as eng:
            res = eng.evaluate_request(req)
        self.assertTrue(res["ok"])
        self.assertEqual(len(res["scores_mean"]), 3)
        self.assertGreaterEqual(res["total_mean"], 0.0)
        self.assertGreaterEqual(res["stamina_after_mean"], 0.0)

    def test_direction_b_advisor_and_capture(self) -> None:
        from advisor.capture import (
            list_candidate_windows,
            parse_int_in_range,
            parse_stamina_text,
        )
        from advisor.inference import LiveProduceAdvisor

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for rel in (
            ("advisor", "__init__.py"),
            ("advisor", "inference.py"),
            ("advisor", "capture.py"),
            ("advisor", "overlay_app.py"),
            ("scripts", "launch_advisor.py"),
        ):
            py_compile.compile(os.path.join(root, *rel), doraise=True)

        # OCR 文本解析器单元测试
        self.assertEqual(parse_stamina_text("34 / 46"), (34, 46))
        self.assertEqual(parse_stamina_text("12｜38"), (12, 38))
        self.assertEqual(parse_stamina_text("999 / 50"), (None, None))
        self.assertEqual(parse_int_in_range("1,480 +65", 0, 2600), 1480)
        self.assertEqual(parse_int_in_range("45,200 票", 0, 500000), 45200)

        # 窗口枚举纯只读接口不应抛异常
        wins = list_candidate_windows()
        self.assertIsInstance(wins, list)

        # 状态追踪 + 实机同步 + 撤销 + 预警全链路测试（无 ONNX 时优雅降级启发式）
        adv = LiveProduceAdvisor(p_idol_id=-1)
        out1 = adv.advise()
        self.assertGreater(len(out1.ranked_actions), 0)
        self.assertAlmostEqual(sum(a.prob for a in out1.ranked_actions), 1.0, places=4)
        self.assertIn("50%", out1.score_quantiles)
        self.assertGreater(len(out1.warnings), 0)

        # 同步真实数值与周 SP 标记
        orig_week = adv.state.week
        adv.sync_numbers(week=5, params=(420, 510, 480), stamina=8, max_stamina=40, p_points=190, votes=6500)
        self.assertEqual(adv.state.week, 5)
        self.assertEqual(adv.state.params, [420, 510, 480])
        self.assertTrue(adv.can_undo())

        adv.sync_week_sp_flags(True, False, True)
        self.assertEqual(adv.state.ctx.get("sp_flags"), {"vo": True, "da": False, "vi": True})

        out_low_stam = adv.advise()
        self.assertTrue(any("低体力" in w for w in out_low_stam.warnings))

        # 同步 3 选 1 候选卡
        pool = adv.catalog.draft_pool_for_plan(adv.state.config.plan, max_plv=65)
        adv.sync_draft_candidates(pool[:3])
        self.assertEqual(adv.state.phase, Phase.CARD_DRAFT)
        out_draft = adv.advise()
        self.assertGreaterEqual(len(out_draft.ranked_actions), 3)

        # 执行推荐首项 + 连续撤销回到初始周
        adv.apply_action(out_draft.ranked_actions[0].index)
        while adv.can_undo():
            adv.undo()
        self.assertEqual(adv.state.week, orig_week)

    def test_direction_b_smart_vision_and_autosync(self) -> None:
        from advisor.inference import LiveProduceAdvisor
        from advisor.overlay_app import discover_default_onnx
        from advisor.vision import (
            CardNameMatcher,
            VisionReading,
            classify_week_action_text,
            parse_votes_from_text,
            parse_week_from_text,
        )

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        py_compile.compile(os.path.join(root, "advisor", "vision.py"), doraise=True)

        # 确认默认策略模型扫描不会误选外部 YOLO 模型 producer.onnx
        default_policy = discover_default_onnx(root)
        if default_policy is not None:
            self.assertNotEqual(os.path.basename(default_policy).lower(), "producer.onnx")

        # 进度周数、票数与屏幕行动按钮分类解析
        self.assertEqual(parse_week_from_text("一次オーディションまで あと3週", current_week=1), (6, 3))
        self.assertEqual(parse_week_from_text("7", current_week=1, allow_bare_int=True), (2, 7))
        self.assertEqual(parse_week_from_text("二次オーディションまで あと2週", current_week=10), (15, 2))
        self.assertEqual(parse_week_from_text("FINALEまで あと4週", current_week=18), (22, 4))
        self.assertEqual(parse_votes_from_text("18,450 / 25,000"), 18450)
        self.assertEqual(classify_week_action_text("営業"), "work")
        self.assertEqual(classify_week_action_text("おでかけ"), "outing")
        self.assertEqual(classify_week_action_text("特別指導"), "guidance")
        self.assertEqual(classify_week_action_text("相談"), "shop")
        self.assertEqual(classify_week_action_text("休む"), "rest")

        # 官方 935 卡池模糊匹配测试（含强化 + 与轻微 OCR 噪声）
        adv = LiveProduceAdvisor(p_idol_id=-1)
        matcher = CardNameMatcher(adv.catalog)
        pool = adv.catalog.draft_pool_for_plan(adv.state.config.plan, max_plv=65)
        sample_cards = [adv.catalog.cards[cid] for cid in pool[:3]]
        for sc in sample_cards:
            hit = matcher.match_text(f" {sc.name} ", plan=adv.state.config.plan)
            self.assertIsNotNone(hit)
            self.assertEqual(hit[0], sc.id)

        # 即使在第 1 周未识别到周数，只要屏幕检测到「营业」按钮，模型也必须把营业纳入推荐！
        r_work_visible = VisionReading(
            ok=True,
            changed=True,
            scene="WEEK_ACTION",
            visible_options=["work", "outing", "activity", "rest"],
        )
        self.assertTrue(adv.sync_from_vision(r_work_visible))
        out_with_work = adv.advise()
        self.assertIn("营业", [a.label for a in out_with_work.ranked_actions])

        # 测试自动盯屏视觉结果同步（周行动 -> 3选1 -> 战斗跳过 -> 回周行动）
        r_week = VisionReading(
            ok=True,
            changed=True,
            scene="WEEK_ACTION",
            week=12,
            stamina=29,
            max_stamina=40,
            p_points=165,
            params=(640, 880, 710),
            votes=18450,
            sp_flags=(False, True, False),
        )
        self.assertTrue(adv.sync_from_vision(r_week))
        self.assertEqual(adv.state.week, 12)
        self.assertEqual(adv.state.params, [640, 880, 710])
        self.assertEqual(adv.state.ctx.get("sp_flags"), {"vo": False, "da": True, "vi": False})
        # 相同画面再次传入不应重复入栈
        self.assertFalse(adv.sync_from_vision(r_week))

        # 打牌中必须跳过，不得破坏外层状态
        r_battle = VisionReading(ok=True, changed=True, scene="IN_BATTLE", week=1, stamina=5)
        self.assertFalse(adv.sync_from_vision(r_battle))
        self.assertEqual(adv.state.week, 12)

        # 3选1抓牌画面自动切入 CARD_DRAFT
        r_draft = VisionReading(
            ok=True,
            changed=True,
            scene="CARD_DRAFT",
            draft_card_ids=[c.id for c in sample_cards],
            draft_card_names=[c.name for c in sample_cards],
        )
        self.assertTrue(adv.sync_from_vision(r_draft))
        self.assertEqual(adv.state.phase, Phase.CARD_DRAFT)
        self.assertEqual(len(adv.state.ctx["candidates"]), 3)

    def test_mfa_avalonia_interface_and_agent_files(self) -> None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for rel in (
            ("mfa", "agent", "main.py"),
            ("mfa", "agent", "advisor_agent.py"),
            ("scripts", "build_mfa_dist.py"),
        ):
            py_compile.compile(os.path.join(root, *rel), doraise=True)

        with open(os.path.join(root, "mfa", "interface.json"), "r", encoding="utf-8") as fh:
            iface = json.load(fh)
        self.assertEqual(iface["interface_version"], 2)
        self.assertGreaterEqual(len(iface["controller"]), 2)
        self.assertGreaterEqual(len(iface["task"]), 3)
        self.assertIn("培育偶像", iface["option"])
        self.assertEqual(len(iface["option"]["培育偶像"]["cases"]), 14)
        self.assertIn("三维属性加成(%)", iface["option"])
        self.assertEqual(iface["option"]["三维属性加成(%)"]["type"], "input")

        with open(
            os.path.join(root, "mfa", "resource", "pipeline", "advisor_tasks.json"),
            "r",
            encoding="utf-8",
        ) as fh:
            pipe = json.load(fh)
        self.assertIn("AdvisorIdolCfg", pipe)
        self.assertIn("AdvisorBonusCfg", pipe)
        for task in iface["task"]:
            self.assertIn(task["entry"], pipe)

        # 验证不同偶像的试镜三维足切り基准自动按其官方流行顺位重排
        env_temari = NIAEnv(config=RunConfig(p_idol_id=20))  # 月村手毬: Vo > Da > Vi (1,2,3)
        env_temari.reset(seed=1)
        c_temari = env_temari.next_audition_spec().criteria
        self.assertGreater(c_temari[0], c_temari[1])
        self.assertGreater(c_temari[1], c_temari[2])

        env_saki = NIAEnv(config=RunConfig(p_idol_id=19))  # 花海咲季: Vi > Da > Vo (3,2,1)
        env_saki.reset(seed=1)
        c_saki = env_saki.next_audition_spec().criteria
        self.assertGreater(c_saki[2], c_saki[1])
        self.assertGreater(c_saki[1], c_saki[0])

        env_kotone = NIAEnv(config=RunConfig(p_idol_id=21))  # 藤田ことね: Da > Vi > Vo (3,1,2)
        env_kotone.reset(seed=1)
        c_kotone = env_kotone.next_audition_spec().criteria
        self.assertGreater(c_kotone[1], c_kotone[2])
        self.assertGreater(c_kotone[2], c_kotone[0])


if __name__ == "__main__":
    unittest.main()

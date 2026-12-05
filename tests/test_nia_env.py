"""NIA MASTER 无头模拟器、精确公式与特征编码器单元测试。"""

from __future__ import annotations

import os
import py_compile
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gakumas_rl.config import MVP_CARD_CATALOG
from gakumas_rl.encoder import G_CAT_DIM, G_NUM_DIM, OuterEncoder, T_EXT_DIM, T_NUM_DIM
from gakumas_rl.formulas import nia_final_evaluation, rank_for_score, resolve_nia_audition
from gakumas_rl.nia_env import CardInstance, NIAEnv, Phase


class TestNIAFormulas(unittest.TestCase):
    def test_nia_final_evaluation_exact(self) -> None:
        # 对齐 settlement.py / nia.js 整数计算
        res = nia_final_evaluation([1800, 2200, 1600], 145_000)
        # param_rating = 5600 * 23 // 10 = 12880
        # vote_rating  = 5200 + 145000 * 30 // 1000 = 5200 + 4350 = 9550
        # total = 22430 -> SSS
        self.assertEqual(res["parameter_rating"], 12880)
        self.assertEqual(res["vote_rating"], 9550)
        self.assertEqual(res["score"], 22430)
        self.assertEqual(res["rank"], "SSS")
        self.assertEqual(rank_for_score(23000), "SSS+")

    def test_resolve_nia_audition_finale_saturation(self) -> None:
        # finale + skew + 饱和分项分，校验三层叠加分别取整逻辑
        new_params, gained_votes = resolve_nia_audition(
            params=[1000, 1500, 1200],
            scores=[40000, 150000, 70000],  # 分别超第3/1/2顺位饱和线
            stage="finale",
            param_order=(3, 1, 2),
            balance="skew",
            param_bonuses=(20.0, 25.0, 15.0),
            challenge_bonus=40.0,
            affection=10,
            max_param=2600,
        )
        # 第3顺位 skew 饱和=86; bonus=floor(86*0.2)=17; chal=floor(86*0.4)+floor(17*0.4)=34+6=40 -> +143
        self.assertEqual(new_params[0], 1000 + 86 + 17 + 40)
        # 第1顺位 skew 饱和=215; bonus=floor(215*0.25)=53; chal=floor(215*0.4)+floor(53*0.4)=86+21=107 -> +375
        self.assertEqual(new_params[1], 1500 + 215 + 53 + 107)
        # 第2顺位 skew 饱和=129; bonus=floor(129*0.15)=19; chal=floor(129*0.4)+floor(19*0.4)=51+7=58 -> +206
        self.assertEqual(new_params[2], 1200 + 129 + 19 + 58)
        self.assertGreater(gained_votes, 15000)


class TestNIAEnvAndEncoder(unittest.TestCase):
    def test_50_random_episodes_no_deadlock_and_invariants(self) -> None:
        env = NIAEnv()
        enc = OuterEncoder()
        rng = random.Random(2026)

        for ep in range(50):
            state, _ = env.reset(seed=1000 + ep)
            terminated = False
            steps = 0
            while not terminated:
                actions = env.legal_actions()
                self.assertGreater(len(actions), 0, f"死锁于 week={state.week}, phase={state.phase}")
                obs = enc.encode(env, state, actions)
                T = len(obs["t_kind"])
                self.assertEqual(obs["g_num"].shape, (G_NUM_DIM,))
                self.assertEqual(obs["g_cat"].shape, (G_CAT_DIM,))
                self.assertEqual(obs["t_num"].shape, (T, T_NUM_DIM))
                self.assertEqual(obs["t_ext"].shape, (T, T_EXT_DIM))
                self.assertEqual(obs["t_rel"].shape, (T, T))
                self.assertEqual(obs["a_tok"].shape, (len(actions),))
                self.assertTrue(all(0 <= int(idx) < T for idx in obs["a_tok"]))

                act_idx = rng.randrange(len(actions))
                state, reward, terminated, truncated, info = env.step(act_idx)
                self.assertFalse(truncated)
                self.assertGreaterEqual(state.stamina, 0)
                self.assertLessEqual(state.stamina, state.max_stamina)
                self.assertLessEqual(len(state.drinks), env.MAX_DRINKS)
                self.assertGreaterEqual(state.rest_remaining, 0)
                self.assertTrue(all(0 <= p <= state.config.max_param for p in state.params))
                steps += 1
                self.assertLess(steps, 350, "单局步数异常过多，可能存在状态循环")

            self.assertEqual(state.phase, Phase.TERMINAL)
            self.assertIn("evaluation", info)

    def test_clone_determinism(self) -> None:
        env = NIAEnv()
        env.reset(seed=42)
        for _ in range(15):
            if env.state.phase == Phase.TERMINAL:
                break
            env.step(0)

        branch_a = env.clone()
        branch_b = env.clone()
        seq = [0, 0, 1, 0, 0, 1, 0]
        for desired in seq:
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
            self.assertEqual(sa.p_points, sb.p_points)
            self.assertEqual(len(sa.deck), len(sb.deck))

    def test_special_guidance_relation_bit7_and_keychain(self) -> None:
        env = NIAEnv()
        enc = OuterEncoder()
        state, _ = env.reset(seed=7)
        # 校验 NIA 钥匙扣每拿 2 张卡 +3000 票
        v0 = state.votes
        env._acquire_card(state, CardInstance("card_imp_r1"))
        self.assertEqual(state.votes, v0)
        env._acquire_card(state, CardInstance("card_conv_r1"))
        self.assertEqual(state.votes, v0 + 3000)

        # 构造特别指导第 2 步（已选卡，展示定制词条预览）校验 bit 7 边
        state.p_points = 300
        state.phase = Phase.SPECIAL_GUIDANCE
        state.ctx = {
            "remaining_slots": 2,
            "selected_card_idx": 0,
            "cust_options": list(env.customize_options[:3]),
        }
        actions = env.legal_actions()
        obs = enc.encode(env, state, actions)
        # 应存在 bit 7 (1 << 7 = 128) 的改前-改后边
        self.assertTrue(bool((obs["t_rel"] & (1 << 7)).any()))
        # 同名重复卡 (basic_appeal 有两张) 应存在 bit 6 (1 << 6 = 64) 边
        self.assertTrue(bool((obs["t_rel"] & (1 << 6)).any()))

    def test_model_file_compiles(self) -> None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        py_compile.compile(os.path.join(root, "gakumas_rl", "model.py"), doraise=True)
        py_compile.compile(os.path.join(root, "scripts", "train_bc_ppo.py"), doraise=True)

    def test_batching_and_bc_collection(self) -> None:
        import json
        from gakumas_rl.batching import collate_observations_np
        from scripts.train_bc_ppo import collect_bc_dataset

        all_obs, all_act, all_ret = collect_bc_dataset(episodes=3, seed=77)
        self.assertGreater(len(all_obs), 100)
        self.assertEqual(len(all_obs), len(all_act))
        self.assertEqual(len(all_obs), len(all_ret))

        batch = collate_observations_np(all_obs[:16])
        B = 16
        max_t = max(len(o["t_kind"]) for o in all_obs[:16])
        max_a = max(len(o["a_tok"]) for o in all_obs[:16])
        self.assertEqual(batch["g_num"].shape, (B, G_NUM_DIM))
        self.assertEqual(batch["t_num"].shape, (B, max_t, T_NUM_DIM))
        self.assertEqual(batch["t_rel"].shape, (B, max_t, max_t))
        self.assertEqual(batch["t_mask"].shape, (B, max_t))
        self.assertEqual(batch["a_tok"].shape, (B, max_a))
        self.assertEqual(batch["a_mask"].shape, (B, max_a))
        for i in range(B):
            self.assertEqual(int(batch["t_mask"][i].sum()), len(all_obs[i]["t_kind"]))
            self.assertEqual(int(batch["a_mask"][i].sum()), len(all_obs[i]["a_tok"]))

        nb_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "notebooks",
            "train_colab.ipynb",
        )
        with open(nb_path, "r", encoding="utf-8") as fh:
            nb = json.load(fh)
        self.assertGreaterEqual(len(nb["cells"]), 5)


if __name__ == "__main__":
    unittest.main()

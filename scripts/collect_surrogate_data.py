"""方向 A 第一步：采集多样化试镜构筑快照，并用真实 gakumas-engine 并行标注真打牌得分。

用法示例（Colab / 本地均支持）：
  python scripts/collect_surrogate_data.py \
      --samples 3000 \
      --random-plan anomaly \
      --rollouts 3 \
      --workers 4 \
      --output /content/drive/MyDrive/gakumas-rl-surrogate/anomaly_3k.pkl
"""

from __future__ import annotations

import argparse
import copy
import os
import pickle
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gakumas_rl.config import AUDITION_TIERS_BY_WEEK, AuditionStageSpec, RunConfig
from gakumas_rl.encoder import OuterEncoder
from gakumas_rl.engine_bridge import GakumasEngineEvaluator, state_to_engine_request
from gakumas_rl.nia_env import NIAEnv, NIAState, Phase
from gakumas_rl.surrogate import encode_audition_snapshot
from scripts.run_baseline import heuristic_policy, random_policy


def harvest_snapshots(
    target_samples: int,
    config: RunConfig,
    seed: int = 2026,
    ppo_ckpt: str = "",
) -> List[Tuple[NIAState, AuditionStageSpec]]:
    """混合运行随机策略、启发式策略（及可选已训 PPO 策略），覆盖弱/中/强全分布试镜快照。"""
    env = NIAEnv(config=config)
    rng = random.Random(seed)
    snapshots: List[Tuple[NIAState, AuditionStageSpec]] = []

    ppo_model = None
    ppo_enc = None
    if ppo_ckpt and os.path.isfile(ppo_ckpt):
        import torch
        from gakumas_rl.batching import collate_observations_np, to_torch_batch
        from gakumas_rl.model import NIAMacroNet

        ck = torch.load(ppo_ckpt, map_location="cpu")
        cargs = ck.get("args", {})
        ppo_model = NIAMacroNet(
            d_model=cargs.get("d_model", 128),
            n_layers=cargs.get("n_layers", 4),
            n_heads=cargs.get("n_heads", 4),
        )
        ppo_model.load_state_dict(ck["model"])
        ppo_model.eval()
        ppo_enc = OuterEncoder()
        print(f"[Harvest] 已加载 PPO 检查点参与飞轮采样: {ppo_ckpt}", flush=True)

    ep = 0
    while len(snapshots) < target_samples:
        ep += 1
        state, _ = env.reset(seed=seed + ep * 17)
        # 按比例分配策略：30% 探索随机/半随机，50% 启发式，20% 已有 PPO（如有）
        r = rng.random()
        if ppo_model is not None and r < 0.40:
            mode = "ppo"
        elif r < 0.75:
            mode = "heuristic"
        else:
            mode = "mixed"

        done = False
        while not done and len(snapshots) < target_samples:
            actions = env.legal_actions()
            if state.phase == Phase.AUDITION_TIER:
                # 采集当前试镜快照（覆盖所有合法试镜档位中的 1 个）
                chosen_tier_act = actions[-1] if rng.random() < 0.8 else rng.choice(actions)
                spec: AuditionStageSpec = chosen_tier_act.payload["spec"]
                snapshots.append((copy.deepcopy(state), spec))

            if mode == "heuristic":
                act = heuristic_policy(env, actions, rng)
            elif mode == "mixed":
                act = random_policy(env, actions, rng) if rng.random() < 0.35 else heuristic_policy(env, actions, rng)
            else:
                import torch
                from gakumas_rl.batching import collate_observations_np, to_torch_batch

                obs = ppo_enc.encode(env, state, actions)
                tb = to_torch_batch(collate_observations_np([obs]), "cpu")
                with torch.no_grad():
                    logits, _ = ppo_model(tb)
                    act = int(torch.distributions.Categorical(logits=logits).sample().item())

            state, _, done, _, _ = env.step(act)

    return snapshots[:target_samples]


def main() -> None:
    p = argparse.ArgumentParser(description="用真实 gakumas-engine 批量标注试镜战力数据集")
    p.add_argument("--samples", type=int, default=3000, help="采集试镜快照总数")
    p.add_argument("--rollouts", type=int, default=3, help="每个快照在 gakumas-engine 真打几局取均值")
    p.add_argument("--workers", type=int, default=4, help="并发 Node.js 引擎进程数")
    p.add_argument("--p-idol-id", type=int, default=21)
    p.add_argument("--random-plan", type=str, default="anomaly", help="sense | logic | anomaly | all | ''")
    p.add_argument("--ppo-ckpt", type=str, default="", help="可选：传入已有 PPO best.pt 做飞轮采样")
    p.add_argument("--output", type=str, default="./surrogate_data.pkl")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    cfg = RunConfig(p_idol_id=args.p_idol_id, random_plan=args.random_plan or None)
    t0 = time.perf_counter()
    print(f"[Step 1/2] 正在采集 {args.samples} 个试镜快照 (random_plan={cfg.random_plan})...", flush=True)
    snapshots = harvest_snapshots(args.samples, cfg, seed=args.seed, ppo_ckpt=args.ppo_ckpt)
    print(f"[Step 1/2] 采集完成 ({time.perf_counter() - t0:.1f}s)，启动 {args.workers} 个 gakumas-engine 进程标注...", flush=True)

    enc = OuterEncoder()
    requests = [
        state_to_engine_request(st, spec, num_rollouts=args.rollouts, seed=args.seed + i * 31)
        for i, (st, spec) in enumerate(snapshots)
    ]

    t1 = time.perf_counter()
    dataset: List[Dict[str, Any]] = []
    batch_size = 128
    with GakumasEngineEvaluator(num_workers=args.workers, num_rollouts=args.rollouts) as engine:
        for start in range(0, len(requests), batch_size):
            chunk_req = requests[start : start + batch_size]
            chunk_snap = snapshots[start : start + batch_size]
            resps = engine.evaluate_batch(chunk_req)
            for (st, spec), resp in zip(chunk_snap, resps):
                feat = encode_audition_snapshot(st, spec, enc)
                dataset.append(
                    {
                        "feat": feat,
                        "scores_mean": resp["scores_mean"],
                        "scores_std": resp["scores_std"],
                        "stamina_after_mean": resp["stamina_after_mean"],
                        "max_stamina": st.max_stamina,
                        "pass_rate": resp["pass_rate"],
                        "stage_key": spec.stage_key,
                        "plan": st.config.plan,
                    }
                )
            done_n = min(len(requests), start + batch_size)
            elapsed = time.perf_counter() - t1
            rate = done_n / max(1e-6, elapsed)
            print(
                f"  [Labeling {done_n:5d}/{len(requests)}] {rate:.1f} snaps/s ({rate * args.rollouts:.0f} battles/s)",
                flush=True,
            )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "wb") as fh:
        pickle.dump(dataset, fh, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = os.path.getsize(args.output) / (1024.0 * 1024.0)
    print(f"[Done] 已保存 {len(dataset)} 条真实打牌样本至 {args.output} ({size_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()

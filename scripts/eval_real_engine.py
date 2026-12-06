"""方向 A 终极真机规则验收：直接在真实 gakumas-engine 上对比 Heuristic vs PPO 模型。"""

from __future__ import annotations

import argparse
import os
import random
import statistics
import sys
import time
from collections import Counter
from typing import List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gakumas_rl.batching import collate_observations_np, to_torch_batch
from gakumas_rl.config import RunConfig
from gakumas_rl.encoder import OuterEncoder
from gakumas_rl.engine_bridge import GakumasEngineEvaluator
from gakumas_rl.model import NIAMacroNet, TORCH_AVAILABLE
from gakumas_rl.nia_env import NIAEnv
from scripts.run_baseline import heuristic_policy


def run_benchmark(
    label: str,
    episodes: int,
    config: RunConfig,
    engine: GakumasEngineEvaluator,
    policy_mode: str,
    model=None,
    device=None,
    base_seed: int = 70000,
) -> None:
    env = NIAEnv(config=config, evaluator=engine)
    enc = OuterEncoder() if model is not None else None
    rng = random.Random(base_seed)

    t0 = time.perf_counter()
    scores: List[int] = []
    passed = 0
    ranks = Counter()
    aud_weeks_reached = Counter()

    for ep in range(episodes):
        st, _ = env.reset(seed=base_seed + ep)
        done = False
        steps = 0
        while not done and steps < 400:
            actions = env.legal_actions()
            if policy_mode == "heuristic":
                act = heuristic_policy(env, actions, rng)
            else:
                import torch

                obs = enc.encode(env, st, actions)
                tb = to_torch_batch(collate_observations_np([obs]), device)
                with torch.no_grad():
                    logits, _ = model(tb)
                    act = int(logits.argmax(dim=-1).item())
            st, _, done, _, info = env.step(act)
            steps += 1

        aud_weeks_reached[st.week] += 1
        if not info.get("failed", False):
            passed += 1
            ev = info["evaluation"]
            scores.append(int(ev["score"]))
            ranks[ev["rank"]] += 1
        else:
            ranks["FAIL"] += 1

    dt = time.perf_counter() - t0
    mean_s = statistics.mean(scores) if scores else 0.0
    med_s = statistics.median(scores) if scores else 0.0
    max_s = max(scores) if scores else 0
    print(f"=== [REAL gakumas-engine] {label} ({episodes} eps, {dt:.1f}s) ===", flush=True)
    print(f"  Pass rate : {100.0 * passed / episodes:.1f}% ({passed}/{episodes})", flush=True)
    print(f"  Eval score: mean={mean_s:,.0f} | median={med_s:,.0f} | max={max_s:,}", flush=True)
    print(f"  Ranks     : {dict(ranks.most_common())}", flush=True)
    print(f"  End weeks : {dict(aud_weeks_reached.most_common())}", flush=True)


def _load_ppo(ckpt_path: str, device) -> "NIAMacroNet":
    import torch

    ck = torch.load(ckpt_path, map_location=device)
    cargs = ck.get("args", {})
    model = NIAMacroNet(
        d_model=cargs.get("d_model", 128),
        n_layers=cargs.get("n_layers", 4),
        n_heads=cargs.get("n_heads", 4),
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def main() -> None:
    p = argparse.ArgumentParser(description="在真实 gakumas-engine 上盲测 Heuristic vs PPO（支持三方对比）")
    p.add_argument("--ppo-ckpt", type=str, required=True, help="待验收的当前 PPO best.pt 路径")
    p.add_argument("--compare-ckpt", type=str, default="", help="可选：上一轮 PPO best.pt 路径，用于同种子对照进步幅度")
    p.add_argument("--episodes", type=int, default=40)
    p.add_argument("--rollouts", type=int, default=2, help="每场试镜在真实引擎跑几局取均值")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--p-idol-id", type=int, default=21)
    p.add_argument("--random-plan", type=str, default="anomaly")
    args = p.parse_args()

    if not TORCH_AVAILABLE:
        raise RuntimeError("需要安装 PyTorch 才能加载 PPO 检查点")
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_ppo(args.ppo_ckpt, device)
    prev_model = _load_ppo(args.compare_ckpt, device) if (args.compare_ckpt and os.path.isfile(args.compare_ckpt)) else None

    cfg = RunConfig(p_idol_id=args.p_idol_id, random_plan=args.random_plan or None)
    with GakumasEngineEvaluator(num_workers=args.workers, num_rollouts=args.rollouts) as engine:
        run_benchmark("Heuristic Baseline", args.episodes, cfg, engine, "heuristic")
        if prev_model is not None:
            run_benchmark("Prev-Round PPO (Real-Engine)", args.episodes, cfg, engine, "ppo", model=prev_model, device=device)
        run_benchmark("Current PPO (Real-Engine)", args.episodes, cfg, engine, "ppo", model=model, device=device)


if __name__ == "__main__":
    main()

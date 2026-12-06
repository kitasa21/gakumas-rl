"""面向 Google Colab 的两阶段训练脚本：Behavior Cloning 热启动 + 批量 Maskable PPO。

核心特性：
- 零额外重依赖：仅需 Colab 自带的 PyTorch + NumPy；
- 向量化批量推理：N 个环境并行前向传播，显著降低 Colab 2核CPU 场景的通信与推理开销；
- 分布价值头：5 分位数 Quantile Huber Loss + GAE(gamma=1.0)，稳健优化 NIA 终局评价分；
- 防断连：定期向 Google Drive 写入 latest.pt / best.pt，支持 --resume 无缝断点续训；
- 一键导出 ONNX：训练完成自动导出 nia_macro_net.onnx 供本地 CPU 毫秒级推理。
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import os
import random
import statistics
import sys
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gakumas_rl.batching import collate_observations_np, to_torch_batch
from gakumas_rl.config import RunConfig
from gakumas_rl.encoder import OuterEncoder
from gakumas_rl.model import NIAMacroNet, QUANTILES, TORCH_AVAILABLE, quantile_huber_loss
from gakumas_rl.nia_env import NIAEnv
from scripts.run_baseline import heuristic_policy


def _make_amp_helpers(device: object):
    """为 CUDA (含 T4) 启用 FP16 混合精度上下文与 GradScaler；CPU 自动退化为空操作。"""
    import torch

    use_amp = getattr(device, "type", "") == "cuda"
    if not use_amp:
        return (lambda: nullcontext()), None, False

    def amp_ctx():
        try:
            return torch.amp.autocast("cuda", dtype=torch.float16)
        except AttributeError:
            return torch.cuda.amp.autocast(dtype=torch.float16)

    try:
        scaler = torch.amp.GradScaler("cuda")
    except AttributeError:
        scaler = torch.cuda.amp.GradScaler()
    return amp_ctx, scaler, True


def collect_bc_dataset(
    episodes: int,
    seed: int = 10000,
    config: Optional[RunConfig] = None,
    evaluator: Optional[object] = None,
) -> Tuple[List[Dict[str, np.ndarray]], List[int], List[float]]:
    """使用启发式基线采集 (obs, action_idx, final_return) 离线轨迹用于 BC 预训练。"""
    env = NIAEnv(config=config, evaluator=evaluator)
    enc = OuterEncoder()
    rng = random.Random(seed)

    all_obs: List[Dict[str, np.ndarray]] = []
    all_act: List[int] = []
    all_ret: List[float] = []

    for ep in range(episodes):
        state, _ = env.reset(seed=seed + ep)
        done = False
        ep_obs: List[Dict[str, np.ndarray]] = []
        ep_act: List[int] = []
        ep_rew: List[float] = []

        while not done:
            actions = env.legal_actions()
            obs = enc.encode(env, state, actions)
            act = heuristic_policy(env, actions, rng)
            state, rew, done, _, _ = env.step(act)
            ep_obs.append(obs)
            ep_act.append(act)
            ep_rew.append(rew)

        # 计算 gamma=1.0 的蒙特卡洛终局回报
        ret = 0.0
        ep_ret = [0.0] * len(ep_rew)
        for t in range(len(ep_rew) - 1, -1, -1):
            ret += ep_rew[t]
            ep_ret[t] = ret

        all_obs.extend(ep_obs)
        all_act.extend(ep_act)
        all_ret.extend(ep_ret)

    return all_obs, all_act, all_ret


def train_bc(
    model: "NIAMacroNet",
    device: object,
    episodes: int,
    epochs: int,
    batch_size: int,
    lr: float,
    config: Optional[RunConfig] = None,
    evaluator: Optional[object] = None,
) -> None:
    import torch
    import torch.nn.functional as F

    if episodes <= 0 or epochs <= 0:
        return

    t0 = time.perf_counter()
    print(f"[BC] 正在采集 {episodes} 局启发式专家轨迹...", flush=True)
    all_obs, all_act, all_ret = collect_bc_dataset(episodes, config=config, evaluator=evaluator)
    n = len(all_obs)
    print(f"[BC] 采集完成: {n:,} 步 ({time.perf_counter() - t0:.1f}s)，开始预训练 {epochs} epochs...")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    amp_ctx, scaler, use_amp = _make_amp_helpers(device)
    indices = list(range(n))
    model.train()

    for ep in range(1, epochs + 1):
        random.shuffle(indices)
        total_pi, total_v, correct, seen = 0.0, 0.0, 0, 0
        for start in range(0, n, batch_size):
            batch_idx = indices[start : start + batch_size]
            obs_b = to_torch_batch(collate_observations_np([all_obs[i] for i in batch_idx]), device)
            act_t = torch.tensor([all_act[i] for i in batch_idx], dtype=torch.long, device=device)
            ret_t = torch.tensor([all_ret[i] for i in batch_idx], dtype=torch.float32, device=device)

            with amp_ctx():
                logits, quantiles = model(obs_b)
                loss_pi = F.cross_entropy(logits.float(), act_t)
                loss_v = quantile_huber_loss(quantiles.float(), ret_t)
                loss = loss_pi + 0.5 * loss_v

            opt.zero_grad(set_to_none=True)
            if use_amp and scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            bs = len(batch_idx)
            total_pi += float(loss_pi.item()) * bs
            total_v += float(loss_v.item()) * bs
            correct += int((logits.argmax(dim=-1) == act_t).sum().item())
            seen += bs

        print(
            f"  [BC Epoch {ep:02d}/{epochs}] pi_loss={total_pi / seen:.4f} "
            f"v_loss={total_v / seen:.4f} acc={100.0 * correct / seen:.1f}%"
        )


def evaluate_model(
    model: "NIAMacroNet",
    device: object,
    episodes: int = 100,
    base_seed: int = 90000,
    greedy: bool = True,
    config: Optional[RunConfig] = None,
    evaluator: Optional[object] = None,
) -> Dict[str, object]:
    import torch

    model.eval()
    envs = [NIAEnv(config=config, evaluator=evaluator) for _ in range(min(32, episodes))]
    enc = OuterEncoder()
    scores: List[int] = []
    passed = 0
    ranks = Counter()

    completed = 0
    next_seed = base_seed
    active_states = []
    active_flags = []
    active_steps = []
    max_eval_steps = 400
    for e in envs:
        if next_seed < base_seed + episodes:
            st, _ = e.reset(seed=next_seed)
            next_seed += 1
            active_states.append(st)
            active_flags.append(True)
            active_steps.append(0)
        else:
            active_states.append(None)
            active_flags.append(False)
            active_steps.append(0)

    amp_ctx, _, _ = _make_amp_helpers(device)
    with torch.no_grad():
        while completed < episodes:
            live_indices = [i for i, flg in enumerate(active_flags) if flg]
            obs_batch = enc.encode_batch(
                [envs[i] for i in live_indices],
                [active_states[i] for i in live_indices],
            )
            t_batch = to_torch_batch(collate_observations_np(obs_batch), device)
            with amp_ctx():
                logits, _ = model(t_batch)
            logits_f = logits.float()
            if greedy:
                chosen = logits_f.argmax(dim=-1).cpu().tolist()
            else:
                dist = torch.distributions.Categorical(logits=logits_f)
                chosen = dist.sample().cpu().tolist()

            for idx_pos, env_i in enumerate(live_indices):
                st, _, done, _, info = envs[env_i].step(chosen[idx_pos])
                active_steps[env_i] += 1
                if not done and active_steps[env_i] >= max_eval_steps:
                    done = True
                    info = {"failed": True}
                if done:
                    completed += 1
                    if not info.get("failed", False):
                        passed += 1
                        ev = info["evaluation"]
                        scores.append(int(ev["score"]))
                        ranks[ev["rank"]] += 1
                    else:
                        ranks["FAIL"] += 1
                    if next_seed < base_seed + episodes:
                        st, _ = envs[env_i].reset(seed=next_seed)
                        next_seed += 1
                        active_states[env_i] = st
                        active_steps[env_i] = 0
                    else:
                        active_flags[env_i] = False
                else:
                    active_states[env_i] = st

    return {
        "pass_rate": 100.0 * passed / episodes,
        "mean": statistics.mean(scores) if scores else 0.0,
        "median": statistics.median(scores) if scores else 0.0,
        "max": max(scores) if scores else 0,
        "ranks": dict(ranks.most_common()),
    }


def export_onnx(model: "NIAMacroNet", output_path: str) -> None:
    import torch

    model_cpu = model.to("cpu").eval()
    env = NIAEnv()
    enc = OuterEncoder()
    st, _ = env.reset(seed=0)
    obs = enc.encode(env, st)
    sample = to_torch_batch(collate_observations_np([obs]), device="cpu")

    class _OnnxWrapper(torch.nn.Module):
        def __init__(self, net: "NIAMacroNet") -> None:
            super().__init__()
            self.net = net

        def forward(self, g_num, g_cat, t_kind, t_num, t_ext, t_rel, t_mask, a_tok, a_mask):
            return self.net(
                {
                    "g_num": g_num,
                    "g_cat": g_cat,
                    "t_kind": t_kind,
                    "t_num": t_num,
                    "t_ext": t_ext,
                    "t_rel": t_rel,
                    "t_mask": t_mask,
                    "a_tok": a_tok,
                    "a_mask": a_mask,
                }
            )

    input_names = ["g_num", "g_cat", "t_kind", "t_num", "t_ext", "t_rel", "t_mask", "a_tok", "a_mask"]
    args = tuple(sample[k] for k in input_names)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    wrapper = _OnnxWrapper(model_cpu).eval()
    export_kwargs = dict(
        input_names=input_names,
        output_names=["logits", "quantiles"],
        dynamic_axes={
            "g_num": {0: "B"},
            "g_cat": {0: "B"},
            "t_kind": {0: "B", 1: "T"},
            "t_num": {0: "B", 1: "T"},
            "t_ext": {0: "B", 1: "T"},
            "t_rel": {0: "B", 1: "T", 2: "T"},
            "t_mask": {0: "B", 1: "T"},
            "a_tok": {0: "B", 1: "A"},
            "a_mask": {0: "B", 1: "A"},
            "logits": {0: "B", 1: "A"},
            "quantiles": {0: "B"},
        },
        opset_version=17,
    )
    try:
        # 优先使用稳定兼容的传统导出路径，避免 PyTorch 2.9+ dynamo 对 dynamic_axes 的额外限制
        torch.onnx.export(wrapper, args, output_path, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, args, output_path, **export_kwargs)
    print(f"[ONNX] 已导出模型至: {output_path}")


def run_ppo(args: argparse.Namespace) -> None:
    if not TORCH_AVAILABLE:
        raise RuntimeError("请先安装 PyTorch（或直接在 Google Colab GPU 运行本脚本）。")

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    run_cfg = RunConfig(p_idol_id=args.p_idol_id, random_plan=args.random_plan or None)
    evaluator = None
    eval_desc = "HeuristicSurrogate"
    if args.surrogate_ckpt and os.path.isfile(args.surrogate_ckpt):
        from gakumas_rl.surrogate import NeuralSurrogateEvaluator

        evaluator = NeuralSurrogateEvaluator(args.surrogate_ckpt, device=str(device))
        eval_desc = f"NeuralSurrogate({os.path.basename(args.surrogate_ckpt)})"

    mode_desc = (
        f"random_plan={run_cfg.random_plan}"
        if run_cfg.random_plan
        else f"idol={run_cfg.idol_name} ({run_cfg.plan}/{run_cfg.recommended_effect})"
    )
    print(
        f"[Init] Device={device} | {mode_desc} | evaluator={eval_desc} | num_envs={args.num_envs} | updates={args.updates}",
        flush=True,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    model = NIAMacroNet(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    os.makedirs(args.save_dir, exist_ok=True)
    start_update = 1
    best_eval_mean = -1.0

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_update = int(ckpt.get("update", 0)) + 1
        best_eval_mean = float(ckpt.get("best_eval_mean", -1.0))
        print(f"[Resume] 已恢复检查点 {args.resume} (from update={start_update}, best_mean={best_eval_mean:,.0f})", flush=True)
    elif args.init_from and os.path.isfile(args.init_from):
        ckpt = torch.load(args.init_from, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"[InitFrom] 已加载上一轮权重做飞轮微调（跳过 BC，重置优化器）: {args.init_from}", flush=True)
        ev = evaluate_model(model, device, episodes=args.eval_episodes, config=run_cfg, evaluator=evaluator)
        best_eval_mean = float(ev["mean"])
        print(
            f"[Eval before Finetune] pass={ev['pass_rate']:.1f}% | mean={ev['mean']:,.0f} | "
            f"median={ev['median']:,.0f} | max={ev['max']:,} | ranks={ev['ranks']}",
            flush=True,
        )
        torch.save(
            {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "update": 0, "best_eval_mean": best_eval_mean, "args": vars(args)},
            os.path.join(args.save_dir, "best.pt"),
        )
    else:
        # 阶段 1: BC 冷启动预训练
        train_bc(
            model=model,
            device=device,
            episodes=args.bc_episodes,
            epochs=args.bc_epochs,
            batch_size=args.minibatch_size,
            lr=args.bc_lr,
            config=run_cfg,
            evaluator=evaluator,
        )
        if args.bc_episodes > 0:
            ev = evaluate_model(model, device, episodes=args.eval_episodes, config=run_cfg, evaluator=evaluator)
            best_eval_mean = float(ev["mean"])
            print(
                f"[Eval after BC] pass={ev['pass_rate']:.1f}% | mean={ev['mean']:,.0f} | "
                f"median={ev['median']:,.0f} | max={ev['max']:,} | ranks={ev['ranks']}",
                flush=True,
            )
            torch.save(
                {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "update": 0, "best_eval_mean": best_eval_mean, "args": vars(args)},
                os.path.join(args.save_dir, "best.pt"),
            )

    # 阶段 2: 向量化 Maskable PPO (AMP FP16 + 批量雷达推理)
    envs = [NIAEnv(config=run_cfg, evaluator=evaluator, fail_penalty=args.fail_penalty) for _ in range(args.num_envs)]
    enc = OuterEncoder()
    amp_ctx, scaler, use_amp = _make_amp_helpers(device)
    if use_amp:
        print("[AMP] 已启用 CUDA FP16 混合精度与批量雷达推理加速", flush=True)
    states = [e.reset(seed=args.seed * 1000 + i)[0] for i, e in enumerate(envs)]
    ep_seed_cursor = args.seed * 1000 + args.num_envs

    total_env_steps = 0
    t_start = time.perf_counter()

    for update in range(start_update, args.updates + 1):
        # 线性退火学习率与熵系数
        progress = (update - 1) / float(max(1, args.updates))
        cur_lr = args.lr * (1.0 - 0.85 * progress)
        cur_ent = args.ent_coef * (1.0 - 0.80 * progress)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        # 收集 N_envs * T_rollout 步轨迹
        buf_obs: List[List[Dict[str, np.ndarray]]] = []
        buf_act = np.zeros((args.rollout_steps, args.num_envs), dtype=np.int64)
        buf_logp = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
        buf_val = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
        buf_rew = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)
        buf_done = np.zeros((args.rollout_steps, args.num_envs), dtype=np.float32)

        model.eval()
        with torch.no_grad():
            for t in range(args.rollout_steps):
                step_obs = enc.encode_batch(envs, states)
                buf_obs.append(step_obs)
                t_batch = to_torch_batch(collate_observations_np(step_obs), device)
                with amp_ctx():
                    logits, quantiles = model(t_batch)
                dist = torch.distributions.Categorical(logits=logits.float())
                act = dist.sample()
                logp = dist.log_prob(act)
                val = quantiles.float().mean(dim=-1)

                act_np = act.cpu().numpy()
                buf_act[t] = act_np
                buf_logp[t] = logp.cpu().numpy()
                buf_val[t] = val.cpu().numpy()

                for i in range(args.num_envs):
                    st, rew, done, _, _ = envs[i].step(int(act_np[i]))
                    buf_rew[t, i] = rew
                    buf_done[t, i] = 1.0 if done else 0.0
                    if done:
                        st, _ = envs[i].reset(seed=ep_seed_cursor)
                        ep_seed_cursor += 1
                    states[i] = st

            # Bootstrap 末端价值
            last_obs = enc.encode_batch(envs, states)
            with amp_ctx():
                _, last_q = model(to_torch_batch(collate_observations_np(last_obs), device))
            last_val = last_q.float().mean(dim=-1).cpu().numpy()

        total_env_steps += args.rollout_steps * args.num_envs

        # 计算 GAE (NIA 有限时域默认 gamma=1.0)
        adv = np.zeros_like(buf_rew)
        last_gae = np.zeros(args.num_envs, dtype=np.float32)
        for t in range(args.rollout_steps - 1, -1, -1):
            next_non_term = 1.0 - buf_done[t]
            next_v = last_val if t == args.rollout_steps - 1 else buf_val[t + 1]
            delta = buf_rew[t] + args.gamma * next_v * next_non_term - buf_val[t]
            last_gae = delta + args.gamma * args.gae_lambda * next_non_term * last_gae
            adv[t] = last_gae
        returns = adv + buf_val

        # 展平为 B = rollout_steps * num_envs
        flat_obs = [buf_obs[t][i] for t in range(args.rollout_steps) for i in range(args.num_envs)]
        flat_act = buf_act.reshape(-1)
        flat_logp = buf_logp.reshape(-1)
        flat_adv = adv.reshape(-1)
        flat_ret = returns.reshape(-1)
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

        # PPO 多轮 Minibatch 更新
        model.train()
        n_samples = len(flat_obs)
        idxs = np.arange(n_samples)
        pi_losses, v_losses, ents, kls = [], [], [], []

        for _ in range(args.ppo_epochs):
            np.random.shuffle(idxs)
            for start in range(0, n_samples, args.minibatch_size):
                mb = idxs[start : start + args.minibatch_size]
                obs_b = to_torch_batch(collate_observations_np([flat_obs[j] for j in mb]), device)
                act_t = torch.from_numpy(flat_act[mb]).to(device)
                old_logp_t = torch.from_numpy(flat_logp[mb]).to(device)
                adv_t = torch.from_numpy(flat_adv[mb]).to(device)
                ret_t = torch.from_numpy(flat_ret[mb]).to(device)

                with amp_ctx():
                    logits, quantiles = model(obs_b)
                    dist = torch.distributions.Categorical(logits=logits.float())
                    new_logp = dist.log_prob(act_t)
                    entropy = dist.entropy().mean()

                    ratio = (new_logp - old_logp_t).exp()
                    surr1 = ratio * adv_t
                    surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_t
                    pi_loss = -torch.min(surr1, surr2).mean()
                    v_loss = quantile_huber_loss(quantiles.float(), ret_t)
                    loss = pi_loss + args.vf_coef * v_loss - cur_ent * entropy

                optimizer.zero_grad(set_to_none=True)
                if use_amp and scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.8)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.8)
                    optimizer.step()

                approx_kl = float((old_logp_t - new_logp).mean().item())
                pi_losses.append(float(pi_loss.item()))
                v_losses.append(float(v_loss.item()))
                ents.append(float(entropy.item()))
                kls.append(approx_kl)

        if update % args.log_interval == 0 or update == 1:
            sps = total_env_steps / max(1e-6, time.perf_counter() - t_start)
            print(
                f"[PPO {update:04d}/{args.updates}] steps={total_env_steps:,} ({sps:,.0f} sps) | "
                f"pi={np.mean(pi_losses):.4f} v={np.mean(v_losses):.4f} "
                f"ent={np.mean(ents):.3f} kl={np.mean(kls):.4f}",
                flush=True,
            )

        if update % args.eval_interval == 0 or update == args.updates:
            ev = evaluate_model(model, device, episodes=args.eval_episodes, config=run_cfg, evaluator=evaluator)
            print(
                f"  >>> [Eval @ {update}] pass={ev['pass_rate']:.1f}% | "
                f"mean={ev['mean']:,.0f} | median={ev['median']:,.0f} | "
                f"max={ev['max']:,} | ranks={ev['ranks']}",
                flush=True,
            )
            ckpt = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "update": update,
                "best_eval_mean": max(best_eval_mean, float(ev["mean"])),
                "args": vars(args),
            }
            torch.save(ckpt, os.path.join(args.save_dir, "latest.pt"))
            if float(ev["mean"]) > best_eval_mean:
                best_eval_mean = float(ev["mean"])
                torch.save(ckpt, os.path.join(args.save_dir, "best.pt"))
                print(f"  *** 新纪录! 已保存 best.pt (mean={best_eval_mean:,.0f}) ***")

    if args.export_onnx:
        best_path = os.path.join(args.save_dir, "best.pt")
        if os.path.isfile(best_path):
            model.load_state_dict(torch.load(best_path, map_location="cpu")["model"])
        export_onnx(model, os.path.join(args.save_dir, "nia_macro_net.onnx"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NIA MASTER 外层 BC + Maskable PPO 训练器 (Colab 优化)")
    p.add_argument("--save-dir", type=str, default="./checkpoints")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--init-from", type=str, default="", help="飞轮微调：只加载模型权重，跳过 BC 并重置学习率进度")
    p.add_argument("--fail-penalty", type=float, default=0.5, help="试镜失败惩罚幅度（第 2 轮可设 0.8 强化稳过）")
    p.add_argument("--export-onnx", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    # 偶像与流派配置
    p.add_argument("--p-idol-id", type=int, default=21, help="默认 21=藤田ことね SSR(理性好印象)")
    p.add_argument("--random-plan", type=str, default="", help="跨偶像泛化训练: sense | logic | anomaly | all")
    p.add_argument("--surrogate-ckpt", type=str, default="", help="方向 A：加载由 gakumas-engine 蒸馏的 BattleSurrogateNet 检查点")
    # 模型规模
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=4)
    # 阶段 1: BC 预训练
    p.add_argument("--bc-episodes", type=int, default=600)
    p.add_argument("--bc-epochs", type=int, default=6)
    p.add_argument("--bc-lr", type=float, default=1e-3)
    # 阶段 2: PPO 超参
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--updates", type=int, default=200)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.015)
    p.add_argument("--log-interval", type=int, default=5)
    p.add_argument("--eval-interval", type=int, default=20)
    p.add_argument("--eval-episodes", type=int, default=100)
    return p.parse_args()


if __name__ == "__main__":
    run_ppo(parse_args())

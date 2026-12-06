"""方向 A 第二步：使用 gakumas-engine 真打牌数据集蒸馏训练 BattleSurrogateNet。

输出验证指标：
- Log-space R²（总分预测拟合度）
- Spearman 秩相关系数（衡量模型对“强卡组 vs 弱卡组”的排序准确度，是外层构筑最关键指标）
- 中位相对误差 (Median APE)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import os
import pickle
import random
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gakumas_rl.surrogate import BattleSurrogateNet, TORCH_AVAILABLE, collate_snapshots_np


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """纯 NumPy 实现 Spearman 秩相关系数，零 SciPy 依赖。"""
    if len(x) < 2:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 1e-12 else 0.0


def main() -> None:
    if not TORCH_AVAILABLE:
        raise RuntimeError("请先安装 PyTorch（或直接在 Google Colab GPU 运行）。")
    import torch
    import torch.nn.functional as F

    p = argparse.ArgumentParser(description="蒸馏训练 BattleSurrogateNet")
    p.add_argument("--data", type=str, required=True, help="collect_surrogate_data.py 生成的 .pkl 数据路径")
    p.add_argument("--output", type=str, default="./surrogate_best.pt")
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--d-model", type=int, default=96)
    p.add_argument("--n-layers", type=int, default=3)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    with open(args.data, "rb") as fh:
        raw: List[Dict] = pickle.load(fh)
    print(f"[Surrogate] 已加载 {len(raw):,} 条真实打牌标注样本", flush=True)

    indices = list(range(len(raw)))
    random.shuffle(indices)
    split = int(len(indices) * 0.85)
    train_data = [raw[i] for i in indices[:split]]
    val_data = [raw[i] for i in indices[split:]]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if use_amp:
        def amp_ctx():
            try:
                return torch.amp.autocast("cuda", dtype=torch.float16)
            except AttributeError:
                return torch.cuda.amp.autocast(dtype=torch.float16)

        try:
            scaler = torch.amp.GradScaler("cuda")
        except AttributeError:
            scaler = torch.cuda.amp.GradScaler()
    else:
        amp_ctx = lambda: nullcontext()
        scaler = None

    model_cfg = {"d_model": args.d_model, "n_layers": args.n_layers, "n_heads": args.n_heads}
    model = BattleSurrogateNet(**model_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    def make_targets(batch_rows: List[Dict]):
        sc = np.asarray([r["scores_mean"] for r in batch_rows], dtype=np.float32)
        sd = np.asarray([r["scores_std"] for r in batch_rows], dtype=np.float32)
        rel_sd = np.clip(sd / (sc + 1.0), 0.03, 0.38)
        stam = np.asarray([r["stamina_after_mean"] / max(1.0, float(r["max_stamina"])) for r in batch_rows], dtype=np.float32)
        return (
            torch.from_numpy(np.log1p(np.maximum(0.0, sc))).to(device),
            torch.from_numpy(rel_sd).to(device),
            torch.from_numpy(np.clip(stam, 0.0, 1.0)).to(device),
        )

    best_val_loss = float("inf")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_data)
        tr_loss, tr_n = 0.0, 0
        for start in range(0, len(train_data), args.batch_size):
            rows = train_data[start : start + args.batch_size]
            np_b = collate_snapshots_np([r["feat"] for r in rows])
            t_b = {k: torch.from_numpy(v).to(device) for k, v in np_b.items()}
            tgt_log_sc, tgt_rel_sd, tgt_stam = make_targets(rows)

            with amp_ctx():
                pred_log_sc, pred_rel_sd, pred_stam = model(t_b)
                # 同时监督三维分项得分与总分 log1p 一致性，抑制总分过估导致 1/2 次试镜误判过关
                loss_sc = F.smooth_l1_loss(pred_log_sc.float(), tgt_log_sc, beta=0.25)
                pred_log_tot = torch.log1p(torch.expm1(pred_log_sc.float()).clamp(min=0.0).sum(dim=-1))
                tgt_log_tot = torch.log1p(torch.expm1(tgt_log_sc).clamp(min=0.0).sum(dim=-1))
                loss_tot = F.smooth_l1_loss(pred_log_tot, tgt_log_tot, beta=0.20)
                loss_sd = F.mse_loss(pred_rel_sd.float(), tgt_rel_sd)
                loss_st = F.mse_loss(pred_stam.float(), tgt_stam)
                loss = loss_sc + 0.60 * loss_tot + 0.25 * loss_sd + 0.5 * loss_st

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

            tr_loss += float(loss.item()) * len(rows)
            tr_n += len(rows)
        scheduler.step()

        # 验证集评估
        model.eval()
        val_loss, val_n = 0.0, 0
        pred_totals, true_totals = [], []
        with torch.no_grad():
            for start in range(0, len(val_data), args.batch_size):
                rows = val_data[start : start + args.batch_size]
                np_b = collate_snapshots_np([r["feat"] for r in rows])
                t_b = {k: torch.from_numpy(v).to(device) for k, v in np_b.items()}
                tgt_log_sc, tgt_rel_sd, tgt_stam = make_targets(rows)

                with amp_ctx():
                    pred_log_sc, pred_rel_sd, pred_stam = model(t_b)
                pred_log_sc = pred_log_sc.float()
                pred_log_tot = torch.log1p(torch.expm1(pred_log_sc).clamp(min=0.0).sum(dim=-1))
                tgt_log_tot = torch.log1p(torch.expm1(tgt_log_sc).clamp(min=0.0).sum(dim=-1))
                loss = (
                    F.smooth_l1_loss(pred_log_sc, tgt_log_sc, beta=0.25)
                    + 0.60 * F.smooth_l1_loss(pred_log_tot, tgt_log_tot, beta=0.20)
                    + 0.25 * F.mse_loss(pred_rel_sd.float(), tgt_rel_sd)
                    + 0.5 * F.mse_loss(pred_stam.float(), tgt_stam)
                )
                val_loss += float(loss.item()) * len(rows)
                val_n += len(rows)
                pred_sc = np.expm1(pred_log_sc.cpu().numpy()).sum(axis=-1)
                true_sc = np.asarray([sum(r["scores_mean"]) for r in rows], dtype=np.float32)
                pred_totals.append(pred_sc)
                true_totals.append(true_sc)

        val_loss /= max(1, val_n)
        p_arr = np.concatenate(pred_totals)
        t_arr = np.concatenate(true_totals)
        spearman = spearman_corr(p_arr, t_arr)
        log_p, log_t = np.log1p(np.maximum(0.0, p_arr)), np.log1p(np.maximum(0.0, t_arr))
        r2 = 1.0 - float(np.sum((log_t - log_p) ** 2) / max(1e-9, np.sum((log_t - log_t.mean()) ** 2)))
        med_ape = float(np.median(np.abs(p_arr - t_arr) / np.maximum(1.0, t_arr))) * 100.0

        mark = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {"model": model.state_dict(), "model_cfg": model_cfg, "val_loss": val_loss, "spearman": spearman, "r2": r2},
                args.output,
            )
            mark = " *"

        if ep % 5 == 0 or ep == 1 or ep == args.epochs:
            print(
                f"[Epoch {ep:02d}/{args.epochs}] tr={tr_loss / tr_n:.4f} val={val_loss:.4f} | "
                f"Spearman={spearman:.4f} | logR2={r2:.4f} | MedAPE={med_ape:.1f}%{mark}",
                flush=True,
            )

    # 输出分舞台精度诊断（便于排查 1次/2次/最终 试镜是否存在系统性高估或低估）
    stage_buckets: Dict[str, Tuple[List[float], List[float]]] = {}
    for row, p_val, t_val in zip(val_data, p_arr.tolist(), t_arr.tolist()):
        sk = row.get("stage_key", "unknown")
        if sk not in stage_buckets:
            stage_buckets[sk] = ([], [])
        stage_buckets[sk][0].append(p_val)
        stage_buckets[sk][1].append(t_val)
    print("[Per-Stage Validation Diagnostics]", flush=True)
    for sk, (ps, ts) in sorted(stage_buckets.items()):
        pa, ta = np.asarray(ps), np.asarray(ts)
        sp = spearman_corr(pa, ta)
        ratio = float(np.median((pa + 1.0) / (ta + 1.0)))
        mape = float(np.median(np.abs(pa - ta) / np.maximum(1.0, ta))) * 100.0
        print(f"  {sk:10s} (n={len(ps):4d}) | Spearman={sp:.4f} | MedAPE={mape:.1f}% | Pred/True中位比={ratio:.3f}", flush=True)

    print(f"[Done] 蒸馏完成 ({time.perf_counter() - t0:.1f}s)，最佳模型已存至: {args.output}", flush=True)


if __name__ == "__main__":
    main()

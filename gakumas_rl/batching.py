"""变长 Relational Token 观测的批量 Padding 拼接工具（纯 NumPy 实现，可选转 PyTorch Tensor）。"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .encoder import G_CAT_DIM, G_NUM_DIM, T_EXT_DIM, T_NUM_DIM


def collate_observations_np(obs_list: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """将一组变长观测字典填充为统一的 NumPy Batch 张量。

    Args:
        obs_list: 长度 B 的列表，每项为 OuterEncoder.encode() 的输出。

    Returns:
        包含 g_num, g_cat, t_kind, t_num, t_ext, t_rel, t_mask, a_tok, a_mask 的字典。
    """
    B = len(obs_list)
    if B == 0:
        raise ValueError("obs_list 不能为空")

    max_t = max(len(o["t_kind"]) for o in obs_list)
    max_a = max(max(1, len(o["a_tok"])) for o in obs_list)

    g_num = np.zeros((B, G_NUM_DIM), dtype=np.float32)
    g_cat = np.zeros((B, G_CAT_DIM), dtype=np.int64)
    t_kind = np.zeros((B, max_t), dtype=np.int64)
    t_num = np.zeros((B, max_t, T_NUM_DIM), dtype=np.float32)
    t_ext = np.zeros((B, max_t, T_EXT_DIM), dtype=np.float32)
    t_rel = np.zeros((B, max_t, max_t), dtype=np.int64)
    t_mask = np.zeros((B, max_t), dtype=np.bool_)
    a_tok = np.zeros((B, max_a), dtype=np.int64)
    a_mask = np.zeros((B, max_a), dtype=np.bool_)

    for i, o in enumerate(obs_list):
        T = len(o["t_kind"])
        A = len(o["a_tok"])
        g_num[i] = o["g_num"]
        g_cat[i] = o["g_cat"]
        t_kind[i, :T] = o["t_kind"]
        t_num[i, :T] = o["t_num"]
        t_ext[i, :T] = o["t_ext"]
        t_rel[i, :T, :T] = o["t_rel"]
        t_mask[i, :T] = True
        if A > 0:
            a_tok[i, :A] = o["a_tok"]
            a_mask[i, :A] = True

    return {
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


def to_torch_batch(np_batch: Dict[str, np.ndarray], device: Optional[object] = None) -> Dict[str, object]:
    """将 NumPy Batch 转为指定设备上的 PyTorch Tensor 字典。"""
    import torch

    out = {}
    for k, arr in np_batch.items():
        t = torch.from_numpy(arr)
        if device is not None:
            t = t.to(device, non_blocking=True)
        out[k] = t
    return out

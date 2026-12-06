"""外层全局决策神经网络：Relational Pointer Transformer + 5 分位数 Value Head。

架构对齐 GKMSUINet (Ver2.1) 思想：
- 4 层 Relational Self-Attention，将 8-bit 实体关系矩阵 t_rel 映射为每个注意力头的显式偏置；
- Pointer Policy Head 直接对 a_tok 指向的合法候选 Token 输出策略分布（支持变长牌库与动态货架）；
- 5 分位数 Value Head (10%/25%/50%/75%/90%) 使用 Quantile Huber Loss，稳健应对 Roguelike 育成高方差。
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

from .encoder import G_CAT_DIM, G_NUM_DIM, REL_BITS, T_EXT_DIM, T_NUM_DIM, TokenKind

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

QUANTILES: Tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)


if TORCH_AVAILABLE:

    class RelationalAttentionLayer(nn.Module):
        """带 8-bit 实体关系边偏置的多头自注意力层。"""

        def __init__(self, d_model: int = 128, n_heads: int = 4, dropout: float = 0.0) -> None:
            super().__init__()
            assert d_model % n_heads == 0
            self.d_model = d_model
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads

            self.norm1 = nn.LayerNorm(d_model)
            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.out_proj = nn.Linear(d_model, d_model)
            self.rel_bias = nn.Linear(REL_BITS, n_heads, bias=False)

            self.norm2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model),
            )

        def forward(
            self,
            x: "torch.Tensor",
            rel_bits: "torch.Tensor",
            pad_mask: "torch.Tensor",
        ) -> "torch.Tensor":
            """
            Args:
                x:        (B, T, D)
                rel_bits: (B, T, T, REL_BITS) float32 0/1 边特征
                pad_mask: (B, T) bool，True 表示有效 Token，False 表示 padding
            """
            B, T, D = x.shape
            h = self.norm1(x)
            qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)  # each: (B, T, H, Dh)
            q = q.transpose(1, 2)  # (B, H, T, Dh)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, T, T)
            bias = self.rel_bias(rel_bits).permute(0, 3, 1, 2)  # (B, H, T, T)
            attn = attn + bias

            key_mask = pad_mask[:, None, None, :]  # (B, 1, 1, T)
            # 使用 -1e4 替代 -1e9，避免 FP16 (AMP) 下超出 [-65504, 65504] 溢出，同时兼容 ONNX 导出
            attn = attn.masked_fill(~key_mask, -1e4)
            weights = F.softmax(attn, dim=-1)
            out = torch.matmul(weights, v).transpose(1, 2).contiguous().view(B, T, D)
            x = x + self.out_proj(out)
            x = x + self.ffn(self.norm2(x))
            return x

    class NIAMacroNet(nn.Module):
        """NIA MASTER 外层全局 Actor-Critic 网络。"""

        def __init__(
            self,
            d_model: int = 128,
            n_layers: int = 4,
            n_heads: int = 4,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            self.d_model = d_model

            # 全局状态编码 -> 注入 Token 0 (GLOBAL_CLS)
            self.g_cat_embs = nn.ModuleList(
                [
                    nn.Embedding(12, 16),  # phase
                    nn.Embedding(6, 8),  # plan
                    nn.Embedding(4, 4),  # balance
                    nn.Embedding(4, 8),  # next_aud_idx
                    nn.Embedding(8, 8),  # stage
                ]
            )
            g_in_dim = G_NUM_DIM + 16 + 8 + 4 + 8 + 8
            self.global_proj = nn.Sequential(
                nn.Linear(g_in_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )

            # 实体 Token 编码
            self.kind_emb = nn.Embedding(len(TokenKind) + 2, 16)
            self.token_proj = nn.Sequential(
                nn.Linear(16 + T_NUM_DIM + T_EXT_DIM, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )

            # 关系图 Transformer 主干
            self.layers = nn.ModuleList(
                [RelationalAttentionLayer(d_model, n_heads, dropout) for _ in range(n_layers)]
            )
            self.final_norm = nn.LayerNorm(d_model)

            # Pointer Policy Head: 对每个合法动作 Token 联合全局上下文打分
            self.policy_head = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Linear(d_model, 1),
            )

            # 5 分位数 Value Head (预测归一化终局评价分分布)
            self.value_head = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, len(QUANTILES)),
            )

            # 用 2^k 整数除法 + 取余替代位运算 >> / &，保证 ONNX (opset 17 & dynamo) 原生兼容
            self.register_buffer("bit_divisors", (1 << torch.arange(REL_BITS, dtype=torch.long)), persistent=False)

        def forward(self, batch: Dict[str, "torch.Tensor"]) -> Tuple["torch.Tensor", "torch.Tensor"]:
            """
            Args:
                batch:
                    g_num:      (B, 42) float32
                    g_cat:      (B, 5)  int64
                    t_kind:     (B, T)  int64
                    t_num:      (B, T, 20) float32
                    t_ext:      (B, T, 18) float32
                    t_rel:      (B, T, T) int64
                    t_mask:     (B, T) bool (有效 Token 掩码)
                    a_tok:      (B, A) int64 (合法动作指向的 Token 下标，padding 填 0)
                    a_mask:     (B, A) bool (合法动作掩码)

            Returns:
                logits:    (B, A) 经非法掩码屏蔽后的动作 logits
                quantiles: (B, 5) 终局评价分 5 分位数预测
            """
            g_cat = batch["g_cat"]
            g_embs = [emb(g_cat[:, i]) for i, emb in enumerate(self.g_cat_embs)]
            g_vec = self.global_proj(torch.cat([batch["g_num"], *g_embs], dim=-1))  # (B, D)

            tk = self.kind_emb(batch["t_kind"])
            x = self.token_proj(torch.cat([tk, batch["t_num"], batch["t_ext"]], dim=-1))  # (B, T, D)
            # 将全局状态注入位置 0 (GLOBAL_CLS)
            x = x.clone()
            x[:, 0, :] = x[:, 0, :] + g_vec

            # 展开 8-bit 关系矩阵 -> (B, T, T, 8)，避免 ONNX 不支持的 bitwise_right_shift/and
            rel_bits = torch.remainder(
                torch.div(batch["t_rel"].unsqueeze(-1), self.bit_divisors, rounding_mode="floor"),
                2,
            ).float()
            pad_mask = batch["t_mask"]

            for layer in self.layers:
                x = layer(x, rel_bits, pad_mask)
            x = self.final_norm(x)

            cls_h = x[:, 0, :]  # (B, D)
            a_tok = batch["a_tok"].clamp(min=0)  # (B, A)
            gather_idx = a_tok.unsqueeze(-1).expand(-1, -1, self.d_model)
            cand_h = torch.gather(x, dim=1, index=gather_idx)  # (B, A, D)
            cls_exp = cls_h.unsqueeze(1).expand_as(cand_h)

            logits = self.policy_head(torch.cat([cls_exp, cand_h], dim=-1)).squeeze(-1)  # (B, A)
            logits = logits.masked_fill(~batch["a_mask"], -1e4)
            quantiles = self.value_head(cls_h)  # (B, 5)
            return logits, quantiles

    def quantile_huber_loss(
        pred_quantiles: "torch.Tensor",
        target_returns: "torch.Tensor",
        kappa: float = 0.05,
    ) -> "torch.Tensor":
        """分位数 Huber Loss（对齐分布强化学习 / GKMSUINet 价值头训练）。"""
        taus = torch.tensor(QUANTILES, device=pred_quantiles.device, dtype=pred_quantiles.dtype).view(1, -1)
        td = target_returns.unsqueeze(-1) - pred_quantiles  # (B, Q)
        huber = torch.where(td.abs() <= kappa, 0.5 * td.pow(2), kappa * (td.abs() - 0.5 * kappa))
        weight = (taus - (td.detach() < 0).float()).abs()
        return (weight * huber / kappa).mean()

else:

    class NIAMacroNet:  # pragma: no cover
        def __init__(self, *args, **kwargs) -> None:
            raise ImportError("使用 NIAMacroNet 需要先安装 PyTorch：pip install torch")

    def quantile_huber_loss(*args, **kwargs):  # pragma: no cover
        raise ImportError("使用 quantile_huber_loss 需要先安装 PyTorch：pip install torch")

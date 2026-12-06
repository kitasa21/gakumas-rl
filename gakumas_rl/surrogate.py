"""基于 gakumas-engine 真实打牌蒸馏的神经网络代理评估器 (NeuralSurrogate)。

核心结构：
- 复用 OuterEncoder 的 32 维卡牌/饮料/P道具语义特征与 8-bit 关系矩阵 t_rel；
- 3 层轻量 Relational Transformer (d_model=96)，推理 < 0.4 ms；
- 预测真实打牌的 [log1p(s_Vo), log1p(s_Da), log1p(s_Vi)]、相对随机波动 std 及结束体力比例；
- NeuralSurrogateEvaluator 直接实现 BattleEvaluator 接口，可无缝热插拔进 NIAEnv 和 PPO 训练。
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

import numpy as np

from .catalog import GameCatalog, get_catalog
from .config import AuditionStageSpec
from .encoder import OuterEncoder, REL_BITS, T_NUM_DIM, TokenKind, slog
from .evaluator import BattleEvaluator, HeuristicSurrogateEvaluator, RadarPrediction, StageResult
from .formulas import shortfall_penalty_rate

if TYPE_CHECKING:
    from .nia_env import NIAState

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

S_NUM_DIM = 18
S_CAT_DIM = 4
S_EXT_DIM = 6

_PLAN_ID = {"free": 0, "sense": 1, "logic": 2, "anomaly": 3}
_BALANCE_ID = {"flat": 0, "skew": 1}
_STAGE_ID = {"melobang": 1, "galaxy": 2, "quartet": 3, "finale": 4}
_REC_ID = {
    "goodConditionTurns": 1,
    "concentration": 2,
    "goodImpressionTurns": 3,
    "motivation": 4,
    "strength": 5,
    "preservation": 6,
    "fullPower": 7,
}


def encode_audition_snapshot(
    state: "NIAState",
    stage_spec: AuditionStageSpec,
    encoder: OuterEncoder,
) -> Dict[str, np.ndarray]:
    """将试镜前瞬间状态编码为 BattleSurrogateNet 的输入字典（纯 NumPy）。"""
    cfg = state.config
    cat = encoder.catalog
    shortfall = shortfall_penalty_rate(state.params, stage_spec.criteria)

    s_cat = np.array(
        [
            _PLAN_ID.get(cfg.plan, 0),
            _BALANCE_ID.get(cfg.balance, 0),
            _STAGE_ID.get(stage_spec.stage_key, 0),
            _REC_ID.get(cfg.recommended_effect, 0),
        ],
        dtype=np.int64,
    )

    s_num = np.array(
        [
            state.params[0] / float(cfg.max_param),
            state.params[1] / float(cfg.max_param),
            state.params[2] / float(cfg.max_param),
            max(-2.0, min(2.0, (state.params[0] - stage_spec.criteria[0]) / 500.0)),
            max(-2.0, min(2.0, (state.params[1] - stage_spec.criteria[1]) / 500.0)),
            max(-2.0, min(2.0, (state.params[2] - stage_spec.criteria[2]) / 500.0)),
            shortfall,
            cfg.param_order[0] / 3.0,
            cfg.param_order[1] / 3.0,
            cfg.param_order[2] / 3.0,
            state.stamina / float(max(1, state.max_stamina)),
            state.stamina / 50.0,
            state.max_stamina / 60.0,
            stage_spec.turn_count / 12.0,
            slog(stage_spec.pass_score),
            len(state.deck) / 25.0,
            len(state.drinks) / 3.0,
            sum(1 for c in state.deck if cat.cards[c.card_id].limit == 1) / float(max(1, len(state.deck))),
        ],
        dtype=np.float32,
    )
    assert s_num.shape == (S_NUM_DIM,)

    t_kind: List[int] = [int(TokenKind.GLOBAL_CLS)]
    t_num: List[np.ndarray] = [np.zeros(T_NUM_DIM, dtype=np.float32)]
    t_ext: List[np.ndarray] = [np.zeros(S_EXT_DIM, dtype=np.float32)]

    card_tokens = []
    p_item_tokens = []
    deck_to_tok: Dict[int, int] = {}

    base_counts: Dict[int, int] = {}
    for c in state.deck:
        bid = cat.cards[c.card_id].base_id
        base_counts[bid] = base_counts.get(bid, 0) + 1

    for deck_idx, card in enumerate(state.deck):
        spec = cat.cards[card.card_id]
        tok_idx = len(t_kind)
        ext = np.zeros(S_EXT_DIM, dtype=np.float32)
        ext[0] = min(4, base_counts[spec.base_id]) / 4.0
        ext[1] = 1.0 if spec.upgraded else 0.0
        ext[2] = card.customize_count() / 2.0
        t_kind.append(int(TokenKind.DECK_CARD))
        t_num.append(encoder.card_vec(card))
        t_ext.append(ext)
        deck_to_tok[deck_idx] = tok_idx
        card_tokens.append((tok_idx, card, deck_idx))

    for slot_idx, drink_id in enumerate(state.drinks):
        tok_idx = len(t_kind)
        ext = np.zeros(S_EXT_DIM, dtype=np.float32)
        ext[0] = slot_idx / 3.0
        t_kind.append(int(TokenKind.HELD_DRINK))
        t_num.append(encoder.drink_vec(drink_id))
        t_ext.append(ext)

    for item_id in state.p_items:
        if item_id <= 0:
            continue
        tok_idx = len(t_kind)
        t_kind.append(int(TokenKind.HELD_P_ITEM))
        t_num.append(encoder.p_item_vec(item_id))
        t_ext.append(np.zeros(S_EXT_DIM, dtype=np.float32))
        p_item_tokens.append((tok_idx, item_id))

    T = len(t_kind)
    t_rel = np.zeros((T, T), dtype=np.int64)
    encoder._fill_relations(t_rel, t_kind, card_tokens, p_item_tokens, deck_to_tok)

    return {
        "s_num": s_num,
        "s_cat": s_cat,
        "t_kind": np.asarray(t_kind, dtype=np.int64),
        "t_num": np.stack(t_num, axis=0).astype(np.float32),
        "t_ext": np.stack(t_ext, axis=0).astype(np.float32),
        "t_rel": t_rel,
    }


def collate_snapshots_np(items: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    B = len(items)
    max_t = max(len(o["t_kind"]) for o in items)
    s_num = np.zeros((B, S_NUM_DIM), dtype=np.float32)
    s_cat = np.zeros((B, S_CAT_DIM), dtype=np.int64)
    t_kind = np.zeros((B, max_t), dtype=np.int64)
    t_num = np.zeros((B, max_t, T_NUM_DIM), dtype=np.float32)
    t_ext = np.zeros((B, max_t, S_EXT_DIM), dtype=np.float32)
    t_rel = np.zeros((B, max_t, max_t), dtype=np.int64)
    t_mask = np.zeros((B, max_t), dtype=np.bool_)

    for i, o in enumerate(items):
        T = len(o["t_kind"])
        s_num[i] = o["s_num"]
        s_cat[i] = o["s_cat"]
        t_kind[i, :T] = o["t_kind"]
        t_num[i, :T] = o["t_num"]
        t_ext[i, :T] = o["t_ext"]
        t_rel[i, :T, :T] = o["t_rel"]
        t_mask[i, :T] = True

    return {
        "s_num": s_num,
        "s_cat": s_cat,
        "t_kind": t_kind,
        "t_num": t_num,
        "t_ext": t_ext,
        "t_rel": t_rel,
        "t_mask": t_mask,
    }


if TORCH_AVAILABLE:
    from .model import RelationalAttentionLayer

    class BattleSurrogateNet(nn.Module):
        """轻量 3 层关系图 Transformer 试镜战力蒸馏网络。"""

        def __init__(self, d_model: int = 96, n_layers: int = 3, n_heads: int = 4, dropout: float = 0.05) -> None:
            super().__init__()
            self.s_cat_embs = nn.ModuleList(
                [
                    nn.Embedding(6, 8),  # plan
                    nn.Embedding(4, 4),  # balance
                    nn.Embedding(8, 8),  # stage
                    nn.Embedding(10, 8),  # recommended_effect
                ]
            )
            self.global_proj = nn.Sequential(
                nn.Linear(S_NUM_DIM + 8 + 4 + 8 + 8, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            self.kind_emb = nn.Embedding(len(TokenKind) + 2, 12)
            self.token_proj = nn.Sequential(
                nn.Linear(12 + T_NUM_DIM + S_EXT_DIM, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            self.layers = nn.ModuleList(
                [RelationalAttentionLayer(d_model, n_heads, dropout) for _ in range(n_layers)]
            )
            self.final_norm = nn.LayerNorm(d_model)
            # 输出: 3 维 log1p(score) + 3 维相对波动率 raw + 1 维结束体力比例 raw
            self.head = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, 7),
            )
            self.register_buffer("bit_divisors", (1 << torch.arange(REL_BITS, dtype=torch.long)), persistent=False)

        def forward(self, batch: Dict[str, "torch.Tensor"]) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            s_cat = batch["s_cat"]
            g_embs = [emb(s_cat[:, i]) for i, emb in enumerate(self.s_cat_embs)]
            g_vec = self.global_proj(torch.cat([batch["s_num"], *g_embs], dim=-1))

            tk = self.kind_emb(batch["t_kind"])
            x = self.token_proj(torch.cat([tk, batch["t_num"], batch["t_ext"]], dim=-1))
            x = x.clone()
            x[:, 0, :] = x[:, 0, :] + g_vec

            rel_bits = torch.remainder(
                torch.div(batch["t_rel"].unsqueeze(-1), self.bit_divisors, rounding_mode="floor"),
                2,
            ).float()
            for layer in self.layers:
                x = layer(x, rel_bits, batch["t_mask"])
            h = self.final_norm(x)[:, 0, :]
            out = self.head(h)

            log_scores = F.softplus(out[:, :3])  # >= 0
            rel_std = 0.03 + 0.35 * torch.sigmoid(out[:, 3:6])  # [0.03, 0.38]
            stamina_ratio = torch.sigmoid(out[:, 6])  # [0, 1]
            return log_scores, rel_std, stamina_ratio


class NeuralSurrogateEvaluator(BattleEvaluator):
    """加载蒸馏后的 BattleSurrogateNet，在 < 0.5ms 内逼近真实 gakumas-engine 试镜结算。"""

    def __init__(
        self,
        ckpt_path: str,
        device: str = "cpu",
        catalog: Optional[GameCatalog] = None,
    ) -> None:
        if not TORCH_AVAILABLE:
            raise ImportError("NeuralSurrogateEvaluator 需要安装 PyTorch")
        import torch

        self.catalog = catalog or get_catalog()
        self.encoder = OuterEncoder(catalog=self.catalog)
        self.device = torch.device(device)
        ckpt = torch.load(ckpt_path, map_location=self.device)
        cfg = ckpt.get("model_cfg", {})
        self.net = BattleSurrogateNet(
            d_model=cfg.get("d_model", 96),
            n_layers=cfg.get("n_layers", 3),
            n_heads=cfg.get("n_heads", 4),
            dropout=0.0,
        ).to(self.device)
        self.net.load_state_dict(ckpt["model"])
        self.net.eval()
        self._lesson_fallback = HeuristicSurrogateEvaluator(catalog=self.catalog)
        self._pred_cache: Dict[Tuple[Any, ...], Tuple[Tuple[float, float, float], Tuple[float, float, float], float]] = {}

    def _cache_key(self, state: "NIAState", stage_spec: AuditionStageSpec) -> Tuple[Any, ...]:
        return (
            state.config.p_idol_id,
            tuple(state.params),
            state.stamina,
            stage_spec.stage_key,
            tuple(c.key() for c in state.deck),
            tuple(state.drinks),
            tuple(state.p_items),
        )

    def _predict_batch_raw(
        self,
        states: Sequence["NIAState"],
        stage_specs: Sequence[AuditionStageSpec],
    ) -> List[Tuple[Tuple[float, float, float], Tuple[float, float, float], float]]:
        import torch

        keys = [self._cache_key(s, sp) for s, sp in zip(states, stage_specs)]
        results: List[Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float], float]]] = [None] * len(keys)
        miss_indices: Dict[Tuple[Any, ...], List[int]] = {}
        miss_snaps: List[Dict[str, np.ndarray]] = []
        miss_keys: List[Tuple[Any, ...]] = []

        for i, k in enumerate(keys):
            cached = self._pred_cache.get(k)
            if cached is not None:
                results[i] = cached
            else:
                if k not in miss_indices:
                    miss_indices[k] = []
                    miss_keys.append(k)
                    miss_snaps.append(encode_audition_snapshot(states[i], stage_specs[i], self.encoder))
                miss_indices[k].append(i)

        if miss_snaps:
            np_b = collate_snapshots_np(miss_snaps)
            t_b = {k: torch.from_numpy(v).to(self.device, non_blocking=True) for k, v in np_b.items()}
            use_amp = self.device.type == "cuda"
            with torch.no_grad():
                if use_amp:
                    try:
                        amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16)
                    except AttributeError:
                        amp_ctx = torch.cuda.amp.autocast(dtype=torch.float16)
                    with amp_ctx:
                        log_scores, rel_std, stam_ratio = self.net(t_b)
                else:
                    log_scores, rel_std, stam_ratio = self.net(t_b)

            sc_np = np.expm1(log_scores.float().cpu().numpy()).clip(min=0.0)
            rs_np = rel_std.float().cpu().numpy()
            sr_np = stam_ratio.float().cpu().numpy()

            if len(self._pred_cache) + len(miss_keys) > 16384:
                self._pred_cache.clear()

            for j, k in enumerate(miss_keys):
                pred = (
                    (float(sc_np[j, 0]), float(sc_np[j, 1]), float(sc_np[j, 2])),
                    (float(rs_np[j, 0]), float(rs_np[j, 1]), float(rs_np[j, 2])),
                    float(sr_np[j]),
                )
                self._pred_cache[k] = pred
                for orig_i in miss_indices[k]:
                    results[orig_i] = pred

        return results  # type: ignore[return-value]

    def _predict(
        self,
        state: "NIAState",
        stage_spec: AuditionStageSpec,
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], float]:
        return self._predict_batch_raw([state], [stage_spec])[0]

    def _to_radar(
        self,
        state: "NIAState",
        stage_spec: AuditionStageSpec,
        pred: Tuple[Tuple[float, float, float], Tuple[float, float, float], float],
    ) -> RadarPrediction:
        means, rel_stds, stam_ratio = pred
        total = sum(means)
        sigma = max(1.0, math.sqrt(sum((m * r) ** 2 for m, r in zip(means, rel_stds))))
        z = (total - stage_spec.pass_score) / (sigma * math.sqrt(2.0))
        pass_prob = 0.5 * (1.0 + math.erf(z))
        est_cost = max(0.0, state.stamina - state.max_stamina * stam_ratio)
        return RadarPrediction(
            expected_scores=means,
            pass_probability=float(pass_prob),
            expected_stamina_cost=float(est_cost),
        )

    def predict_radar_batch(
        self,
        states: List["NIAState"],
        next_stages: List[AuditionStageSpec],
    ) -> List[RadarPrediction]:
        if not states:
            return []
        preds = self._predict_batch_raw(states, next_stages)
        return [self._to_radar(s, sp, p) for s, sp, p in zip(states, next_stages, preds)]

    def run_lesson(self, state: "NIAState", attr_idx: int, is_sp: bool, rng: random.Random) -> StageResult:
        return self._lesson_fallback.run_lesson(state, attr_idx, is_sp, rng)

    def run_audition(
        self,
        state: "NIAState",
        stage_spec: AuditionStageSpec,
        rng: random.Random,
    ) -> StageResult:
        means, rel_stds, stam_ratio = self._predict(state, stage_spec)
        # 共享抽牌运气因子 + 分项微扰
        shared_z = rng.gauss(0.0, 1.0)
        scores = []
        for m, rstd in zip(means, rel_stds):
            factor = max(0.55, min(1.55, 1.0 + rstd * (0.75 * shared_z + 0.25 * rng.gauss(0.0, 1.0))))
            scores.append(max(0, int(round(m * factor))))
        passed = sum(scores) >= stage_spec.pass_score
        stamina_after = max(0, min(state.max_stamina, int(round(state.max_stamina * stam_ratio))))

        used_drinks: List[int] = []
        if state.drinks:
            max_use = len(state.drinks) if stage_spec.stage_key == "finale" else min(1, len(state.drinks))
            used_drinks = sorted(
                range(len(state.drinks)),
                key=lambda idx: self.catalog.drink_score_boost(state.drinks[idx]),
                reverse=True,
            )[:max_use]

        return StageResult(
            scores=(scores[0], scores[1], scores[2]),
            stamina_after=stamina_after,
            passed=passed,
            used_drink_slots=used_drinks,
        )

    def predict_radar(self, state: "NIAState", next_stage: AuditionStageSpec) -> RadarPrediction:
        return self._to_radar(state, next_stage, self._predict(state, next_stage))

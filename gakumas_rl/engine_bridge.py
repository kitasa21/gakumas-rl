"""Python <-> Node.js (gakumas-engine) 常驻多进程桥接评估器。

用途：
1. 离线批量采样：把外层产出的数千套真实构筑并行交给 gakumas-engine 真打牌，生成 Neural Surrogate 训练集；
2. 终极真机规则验收：直接传入 NIAEnv(evaluator=GakumasEngineEvaluator())，在真实打牌规则下检验 PPO 策略的真实分数。
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

from .catalog import GameCatalog, get_catalog
from .config import AuditionStageSpec, lesson_stamina_cost
from .evaluator import BattleEvaluator, HeuristicSurrogateEvaluator, RadarPrediction, StageResult
from .formulas import shortfall_penalty_rate

if TYPE_CHECKING:
    from .nia_env import NIAState

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOADER_PATH = os.path.join(REPO_ROOT, "vendor", "gakumas-tools", "extensionless-loader.mjs")
BRIDGE_SCRIPT = os.path.join(REPO_ROOT, "bridge", "gakumas_batch_sim.mjs")


def _file_url(path: str) -> str:
    norm = os.path.abspath(path).replace("\\", "/")
    if not norm.startswith("/"):
        norm = "/" + norm
    return "file://" + norm


def state_to_engine_request(
    state: "NIAState",
    stage_spec: AuditionStageSpec,
    num_rollouts: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    """将 NIAState 与当前试镜规格转换为 gakumas_batch_sim.mjs 的 JSON 请求。"""
    cards_payload = []
    for c in state.deck:
        cust_dict = {str(cid): int(lv) for cid, lv in c.customizes if lv > 0}
        cards_payload.append({"id": int(c.card_id), "customizes": cust_dict})

    shortfall = shortfall_penalty_rate(state.params, stage_spec.criteria)
    return {
        "params": [int(state.params[0]), int(state.params[1]), int(state.params[2])],
        "max_stamina": int(state.max_stamina),
        "start_stamina": int(state.stamina),
        "support_bonus": 0.0,
        "p_item_ids": [int(pid) for pid in state.p_items if pid > 0],
        "p_drink_ids": [int(did) for did in state.drinks if did > 0],
        "cards": cards_payload,
        "plan": state.config.plan,
        "param_order": list(state.config.param_order),
        "stage": {
            "stage_key": str(stage_spec.stage_key),
            "turn_count": int(stage_spec.turn_count),
            "criteria": list(stage_spec.criteria),
            "pass_score": int(stage_spec.pass_score),
        },
        "shortfall_rate": float(shortfall),
        "num_rollouts": int(num_rollouts),
        "seed": int(seed),
    }


class _NodeEngineWorker:
    """单个常驻 Node.js 子进程包装器（线程安全）。"""

    def __init__(self, node_bin: str = "node") -> None:
        cmd = [
            node_bin,
            "--no-warnings",
            "--loader",
            _file_url(LOADER_PATH),
            BRIDGE_SCRIPT,
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            cwd=REPO_ROOT,
        )
        self._lock = threading.Lock()

    def call(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._lock:
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(line)
            self.proc.stdin.flush()
            resp_line = self.proc.stdout.readline()
            if not resp_line:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"gakumas-engine Node worker 意外退出: {err}")
        resp = json.loads(resp_line)
        if not resp.get("ok"):
            raise RuntimeError(f"gakumas-engine 执行报错: {resp.get('error')}")
        return resp

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()


class GakumasEngineEvaluator(BattleEvaluator):
    """直接驱动真实 gakumas-engine 的多进程战斗评估器。"""

    def __init__(
        self,
        num_workers: int = 2,
        num_rollouts: int = 1,
        node_bin: str = "node",
        catalog: Optional[GameCatalog] = None,
    ) -> None:
        self.catalog = catalog or get_catalog()
        self.num_rollouts = num_rollouts
        self.workers = [_NodeEngineWorker(node_bin=node_bin) for _ in range(max(1, num_workers))]
        self._rr = 0
        self._rr_lock = threading.Lock()
        # 自主课极易满分过关，雷达预测需毫秒级响应，回退至轻量解析估算
        self._fallback = HeuristicSurrogateEvaluator(catalog=self.catalog)

    def _next_worker(self) -> _NodeEngineWorker:
        with self._rr_lock:
            w = self.workers[self._rr % len(self.workers)]
            self._rr += 1
            return w

    def evaluate_request(self, req: Dict[str, Any]) -> Dict[str, Any]:
        return self._next_worker().call(req)

    def evaluate_batch(self, requests: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not requests:
            return []
        if len(self.workers) == 1:
            return [self.workers[0].call(r) for r in requests]
        with ThreadPoolExecutor(max_workers=len(self.workers)) as pool:
            return list(pool.map(self.evaluate_request, requests))

    def run_lesson(
        self,
        state: "NIAState",
        attr_idx: int,
        is_sp: bool,
        rng: random.Random,
    ) -> StageResult:
        return self._fallback.run_lesson(state, attr_idx, is_sp, rng)

    def run_audition(
        self,
        state: "NIAState",
        stage_spec: AuditionStageSpec,
        rng: random.Random,
    ) -> StageResult:
        req = state_to_engine_request(
            state,
            stage_spec,
            num_rollouts=self.num_rollouts,
            seed=rng.randint(1, 1_000_000),
        )
        resp = self.evaluate_request(req)
        s0, s1, s2 = resp["scores_mean"]
        scores = (max(0, int(round(s0))), max(0, int(round(s1))), max(0, int(round(s2))))
        passed = sum(scores) >= stage_spec.pass_score
        stamina_after = max(0, min(state.max_stamina, int(round(resp["stamina_after_mean"]))))
        return StageResult(
            scores=scores,
            stamina_after=stamina_after,
            passed=passed,
            used_drink_slots=list(resp.get("used_drink_slots", [])),
        )

    def predict_radar(
        self,
        state: "NIAState",
        next_stage: AuditionStageSpec,
    ) -> RadarPrediction:
        return self._fallback.predict_radar(state, next_stage)

    def close(self) -> None:
        for w in self.workers:
            w.close()

    def __enter__(self) -> "GakumasEngineEvaluator":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

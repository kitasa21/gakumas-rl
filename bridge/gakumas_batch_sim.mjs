/**
 * 常驻 Node.js JSONL 批量打牌引擎桥接服务（基于官方 gakumas-engine）。
 *
 * 协议：
 *   stdin  每行一个 JSON 请求:
 *     {
 *       "params": [vo, da, vi],
 *       "max_stamina": 38,
 *       "start_stamina": 34,
 *       "support_bonus": 0.15,
 *       "p_item_ids": [47],
 *       "p_drink_ids": [5, 16],
 *       "cards": [{"id": 222, "customizes": {"65": 1}}, ...],
 *       "plan": "logic",
 *       "param_order": [3, 1, 2],
 *       "stage": {
 *         "turn_count": 12,
 *         "criteria": [1150, 1650, 1350],
 *         "pass_score": 170000
 *       },
 *       "shortfall_rate": 1.0,
 *       "num_rollouts": 3,
 *       "seed": 42
 *     }
 *   stdout 每行一个 JSON 响应:
 *     {
 *       "ok": true,
 *       "scores_mean": [s_vo, s_da, s_vi],
 *       "scores_std": [std_vo, std_da, std_vi],
 *       "total_mean": 285000.0,
 *       "pass_rate": 1.0,
 *       "stamina_after_mean": 18.3,
 *       "used_drink_slots": [0, 1]
 *     }
 */

import readline from "node:readline";
import {
  IdolConfig,
  StageConfig,
  IdolStageConfig,
  StageEngine,
  STRATEGIES,
  S,
  resetRand,
} from "gakumas-engine";

const ATTR_KEYS = ["vocal", "dance", "visual"];

const STAGE_MULTIPLIER_SCALE = {
  melobang: 2.0,
  galaxy: 3.6,
  quartet: 5.2,
  finale: 9.0,
};

/**
 * 将 NIA 试镜三维属性换算为局内倍率百分比（传入 enterPercents=true）。
 * 结合舞台档位倍率（melobang/galaxy/quartet/finale）与足切り shortfall_rate 折减。
 */
function buildExamMultipliersPercent(params, stageKey = "melobang", shortfallRate = 1.0) {
  const stageScale = STAGE_MULTIPLIER_SCALE[stageKey] || 2.0;
  return params.map((p) => {
    const clamped = Math.max(100, Math.min(2600, p));
    let basePct;
    if (clamped <= 600) {
      basePct = 100 + clamped * 1.05;
    } else if (clamped <= 1400) {
      basePct = 730 + (clamped - 600) * 1.15;
    } else {
      basePct = 1650 + (clamped - 1400) * 0.95;
    }
    return Math.max(100, Math.round(basePct * stageScale * shortfallRate));
  });
}

/**
 * 按偶像属性顺位分配试镜各回合属性数量（保证每维都有回合，主属性回合更多）。
 */
function buildTurnCounts(turnCount, paramOrder) {
  // paramOrder[i] in {1,2,3}: 1 = 第一顺位
  const weights = paramOrder.map((ord) => (ord === 1 ? 0.45 : ord === 2 ? 0.33 : 0.22));
  const counts = weights.map((w) => Math.max(1, Math.floor(turnCount * w)));
  let diff = turnCount - (counts[0] + counts[1] + counts[2]);
  const idxByOrder = [0, 1, 2].sort((a, b) => paramOrder[a] - paramOrder[b]);
  let cursor = 0;
  while (diff > 0) {
    counts[idxByOrder[cursor % 3]] += 1;
    diff -= 1;
    cursor += 1;
  }
  while (diff < 0) {
    const idx = idxByOrder[2 - (cursor % 3)];
    if (counts[idx] > 1) {
      counts[idx] -= 1;
      diff += 1;
    }
    cursor += 1;
  }
  return { vocal: counts[0], dance: counts[1], visual: counts[2] };
}

async function runSinglePlayout(engine, strategy) {
  engine.logger.reset();
  let state = engine.getInitialState();
  state = engine.startStage(state);

  const attrScores = [0, 0, 0];
  const initialDrinkCount = (state[S.pDrinks] || []).length;

  let safety = 0;
  while (state[S.turnsRemaining] > 0 && safety < 200) {
    safety += 1;
    const prevScore = state[S.score] || 0;
    const turnType = engine.turnManager.getTurnType(state);
    const attrIdx = turnType === "vocal" ? 0 : turnType === "dance" ? 1 : 2;

    const decision = await strategy.evaluate(state);
    state = engine.executeDecision(state, decision);

    const delta = (state[S.score] || 0) - prevScore;
    if (delta !== 0) {
      attrScores[attrIdx] += delta;
    }
  }

  // 对齐总分（处理可能发生在回合末切换后的微差）
  const total = state[S.score] || 0;
  const sumAttr = attrScores[0] + attrScores[1] + attrScores[2];
  if (sumAttr !== total) {
    attrScores[0] += total - sumAttr;
  }

  const remainingSlots = new Set(state[S.pDrinks] || []);
  const usedSlots = [];
  for (let i = 0; i < initialDrinkCount; i++) {
    if (!remainingSlots.has(i)) usedSlots.push(i);
  }

  return {
    attrScores,
    total,
    staminaAfter: Math.max(0, state[S.stamina] || 0),
    usedSlots,
  };
}

async function evaluateRequest(req) {
  const params = req.params || [600, 800, 700];
  const maxStamina = req.max_stamina || 38;
  const startStamina = req.start_stamina ?? maxStamina;
  const paramOrder = req.param_order || [3, 1, 2];
  const shortfall = req.shortfall_rate ?? 1.0;
  const turnCount = req.stage?.turn_count || 10;
  const stageKey = req.stage?.stage_key || "melobang";
  const passScore = req.stage?.pass_score || 0;
  const numRollouts = Math.max(1, req.num_rollouts || 3);
  const baseSeed = req.seed ?? 42;

  const multPct = buildExamMultipliersPercent(params, stageKey, shortfall);
  const turnCounts = buildTurnCounts(turnCount, paramOrder);

  // 构造 IdolConfig 所需卡牌与定制数组
  const cards = req.cards || [];
  const skillCardIds = cards.map((c) => Number(c.id));
  const customizes = cards.map((c) => c.customizes || {});

  const idolConfig = new IdolConfig({
    params: [multPct[0], multPct[1], multPct[2], maxStamina],
    supportBonus: req.support_bonus || 0,
    pItemIds: req.p_item_ids || [],
    pDrinkIds: req.p_drink_ids || [],
    skillCardIdGroups: [skillCardIds],
    customizationGroups: [customizes],
    startStamina,
  });

  // 按偶像属性顺位设定 criteria 权重
  const criteria = {
    vocal: paramOrder[0] === 1 ? 0.5 : paramOrder[0] === 2 ? 0.3 : 0.2,
    dance: paramOrder[1] === 1 ? 0.5 : paramOrder[1] === 2 ? 0.3 : 0.2,
    visual: paramOrder[2] === 1 ? 0.5 : paramOrder[2] === 2 ? 0.3 : 0.2,
  };

  const stageConfig = new StageConfig({
    id: 0,
    type: "produceExam",
    plan: req.plan || "free",
    season: 0,
    turnCounts,
    firstTurns: { vocal: 0.34, dance: 0.33, visual: 0.33 },
    criteria,
    effects: [],
  });

  const config = new IdolStageConfig(idolConfig, stageConfig, true);
  const engine = new StageEngine(config);
  const strategy = new STRATEGIES.HeuristicStrategy(engine);
  engine.strategy = strategy;

  const allAttr = [[], [], []];
  const allTotals = [];
  const allStamina = [];
  let passCount = 0;
  let lastUsedSlots = [];

  for (let r = 0; r < numRollouts; r++) {
    resetRand(baseSeed + r * 9973);
    const out = await runSinglePlayout(engine, strategy);
    allAttr[0].push(out.attrScores[0]);
    allAttr[1].push(out.attrScores[1]);
    allAttr[2].push(out.attrScores[2]);
    allTotals.push(out.total);
    allStamina.push(out.staminaAfter);
    if (out.total >= passScore) passCount += 1;
    lastUsedSlots = out.usedSlots;
  }

  const mean = (arr) => arr.reduce((a, b) => a + b, 0) / arr.length;
  const std = (arr, m) => Math.sqrt(arr.reduce((a, b) => a + (b - m) ** 2, 0) / arr.length);

  const m0 = mean(allAttr[0]);
  const m1 = mean(allAttr[1]);
  const m2 = mean(allAttr[2]);

  return {
    ok: true,
    scores_mean: [m0, m1, m2],
    scores_std: [std(allAttr[0], m0), std(allAttr[1], m1), std(allAttr[2], m2)],
    total_mean: mean(allTotals),
    pass_rate: passCount / numRollouts,
    stamina_after_mean: mean(allStamina),
    used_drink_slots: lastUsedSlots,
  };
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", async (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  try {
    const req = JSON.parse(trimmed);
    const res = await evaluateRequest(req);
    process.stdout.write(JSON.stringify(res) + "\n");
  } catch (err) {
    process.stdout.write(JSON.stringify({ ok: false, error: String(err && err.stack ? err.stack : err) }) + "\n");
  }
});

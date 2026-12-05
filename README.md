# Gakumas RL — 《学园偶像大师》N.I.A MASTER 全局强化学习外层无头模拟器

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kitasa21/gakumas-rl/blob/main/notebooks/train_colab.ipynb)

本项目实现面向《学园偶像大师》**N.I.A MASTER** 剧本的外层养成无头模拟器、精确数值公式、Relational Token 特征编码器、PyTorch 关系图指针网络以及 **Google Colab 一键训练管线**。

## 目录结构

```text
E:\gakumas-rl\
├── gakumas_rl\
│   ├── formulas.py       # 精确 NIA MASTER 试镜三维增量、投票增量、足切り惩罚、终局评价分
│   ├── config.py         # 26 周日程骨架、试镜档位、MVP 卡池、定制词条与领域随机化配置
│   ├── evaluator.py      # BattleEvaluator 抽象接口 + HeuristicSurrogateEvaluator 快速代理评估器
│   ├── nia_env.py        # 10 状态原子决策无头状态机（支持 clone() 深拷贝）
│   ├── encoder.py        # 统一 Relational Token 编码器（含 8-bit 关系矩阵 t_rel 与动作指针 a_tok）
│   ├── batching.py       # 变长观测批量 Padding 拼接器
│   └── model.py          # PyTorch Relational Pointer Transformer + 5 分位数 Value Head
├── scripts\
│   ├── run_baseline.py   # 随机策略 vs 启发式规则策略 200 局对照基准脚本
│   └── train_bc_ppo.py   # 两阶段训练：BC 热启动 + 向量化 Maskable PPO + 断点续训 + ONNX 导出
├── notebooks\
│   └── train_colab.ipynb # Google Colab 一键训练 Notebook（挂载 Drive 防断连）
└── tests\
    └── test_nia_env.py   # 单元测试
```

## Google Colab 训练流程（推荐，本地无需装 PyTorch）

1. 将整个 `E:\gakumas-rl` 文件夹上传到你的 **Google Drive** 根目录（或推送到你的 GitHub 仓库）。
2. 在 Google Colab 中打开 `notebooks/train_colab.ipynb`，将运行时类型切换为 **GPU（T4 / L4 / A100）**。
3. 依次运行 5 个单元格：
   * 自动挂载 Drive 并把项目复制到 Colab 本地高速盘；
   * 跑通单元测试与基线对照；
   * 自动执行 **BC 热启动 + Maskable PPO**（每 20 次更新向 `MyDrive/gakumas-rl-checkpoints` 保存 `latest.pt` 和 `best.pt`，断连重跑自动续训）；
   * 训练结束后导出轻量化 `nia_macro_net.onnx`（~5 MB）到 Google Drive，下载回本地即可用 `onnxruntime` CPU 毫秒级推理。

## 本地快速验证（仅需 NumPy）

```powershell
cd E:\gakumas-rl
python -m unittest discover -s tests -v
python scripts\run_baseline.py --episodes 200
```

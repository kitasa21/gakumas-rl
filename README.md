# Gakumas RL — 《学园偶像大师》N.I.A MASTER 全局强化学习外层模拟器 & 纯只读 AI 军师悬浮窗

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kitasa21/gakumas-rl/blob/main/notebooks/train_colab.ipynb)
[![Direction A: Real Engine Distillation](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kitasa21/gakumas-rl/blob/main/notebooks/train_colab_direction_a.ipynb)

本项目实现面向《学园偶像大师》**N.I.A MASTER** 剧本的外层全局决策强化学习系统：
- **方向 A（真打牌蒸馏 + DAgger 飞轮）**：接入官方 `gakumas-engine` 真实打牌引擎，蒸馏 `BattleSurrogateNet` 后在 Colab GPU 上训练 Relational Pointer Transformer（`NIAMacroNet`），在全非凡 SSR 盲测 40 局中将真打牌合格率从启发式 `7.5%` 提升至 **`57.5%`**（均分 `20,097`，12 局 `SSS`）。
- **方向 B（纯只读悬浮窗 AI 军师）**：零自动点击、零内存注入、零抓包的 Windows 置顶半透明悬浮窗，直接加载 Colab 导出的轻量化 `*.onnx` 模型（~2.5 MB，本地 CPU 推理 ~1~3 ms，无需本地安装 PyTorch）。

## 目录结构

```text
E:\gakumas-rl\
├── data\gakumas_data\     # 官方 gakumas-data 全量表 (935 卡 / 111 定制 / 28 饮料 / 537 P道具 / 168 P偶像, BSD-3-Clause)
├── vendor\gakumas-tools\  # 官方 pure-ESM gakumas-engine 真打牌引擎 (BSD-3-Clause)
├── bridge\                # Node.js 批量真打牌 JSONL Worker 桥接器
├── gakumas_rl\
│   ├── catalog.py         # 全量官方图鉴加载与全 7 流派 DSL 语义解析器
│   ├── formulas.py        # 精确 NIA MASTER 试镜三维增量、投票增量、足切り惩罚、终局评价分
│   ├── config.py          # 26 周日程骨架、试镜档位、P 偶像配置与领域随机化参数
│   ├── evaluator.py       # BattleEvaluator 抽象接口 + 全流派真实 DSL 代理评估器
│   ├── engine_bridge.py   # Python ↔ Node.js gakumas-engine 真实打牌桥接
│   ├── surrogate.py       # BattleSurrogateNet (3-Layer Transformer + FP16 批量雷达)
│   ├── nia_env.py         # 10 状态原子决策无头状态机（支持真实 + 解锁定制、unique 重複不可、clone()）
│   ├── encoder.py         # 32 维全流派 Relational Token 编码器（含 8-bit 关系矩阵 t_rel 与动作指针 a_tok）
│   ├── batching.py        # 变长观测批量 Padding 拼接器
│   └── model.py           # PyTorch Relational Pointer Transformer + 5 分位数 Value Head
├── advisor\               # 方向 B：纯只读悬浮窗 AI 军师（严格只读，零模拟输入）
│   ├── inference.py       # 本地 CPU ONNX 毫秒级推理 + 可撤销状态追踪 + 视觉自动同步
│   ├── capture.py         # 只读 Win32 窗口抓屏（零 pywin32 依赖）
│   ├── vision.py          # YOLO ONNX UI 定位 + RapidOCR + 官方 935 卡池模糊匹配自动读屏引擎
│   └── overlay_app.py     # HiDPI 高清置顶半透明暗色 tkinter 悬浮窗（支持后台自动盯屏）
├── models\                # 存放从 Google Drive 下载的 nia_macro_*.onnx（自动加载最新模型）
├── scripts\
│   ├── launch_advisor.py  # 一键启动只读悬浮窗 AI 军师
│   ├── run_baseline.py    # 随机策略 vs 启发式规则策略对照基准
│   ├── train_bc_ppo.py    # BC 热启动 + 向量化 Maskable PPO + 断点续训 + ONNX 导出
│   ├── collect_surrogate_data.py  # 采集真打牌快照（支持 DAgger 策略引导）
│   ├── train_surrogate.py         # 蒸馏训练 BattleSurrogateNet
│   └── eval_real_engine.py        # 真打牌引擎闭环评测
├── notebooks\
│   ├── train_colab.ipynb              # 基础版 Colab 训练
│   └── train_colab_direction_a.ipynb  # 方向 A（真打牌蒸馏 + 多轮 DAgger 飞轮）一键 Colab 训练
└── tests\
    └── test_nia_env.py    # 单元测试（含方向 A 真引擎与方向 B 只读军师回归测试）
```

## 方向 B：本地启动纯只读 AI 军师悬浮窗（全部安装在 E 盘，无需 PyTorch）

### 1. 放置 ONNX 模型
将 Google Drive 上训练导出的模型（例如 `nia_macro_dirA_r2_anomaly.onnx`）复制到：
```text
E:\gakumas-rl\models\nia_macro_dirA_r2_anomaly.onnx
```

### 2. 创建轻量化推理环境（约 150 MB，安装到 E 盘，不占 C 盘）
```powershell
conda create -p E:\conda_envs\gakumas-advisor python=3.11 -y
conda activate E:\conda_envs\gakumas-advisor
pip install onnxruntime rapidocr-onnxruntime pillow numpy
```
> 提示：如果不安装 `onnxruntime` / `rapidocr-onnxruntime`，直接用现有 Python 也能启动悬浮窗（会自动降级为内置启发式演示 + 手动数值校准模式）。

### 3. 启动方式（两种 UI 任选）

#### 方式 A：MFAAvalonia 现代桌面端（推荐 · SukiUI 高清 Fluent 界面）
```powershell
cd E:\gakumas-rl
# 首次打包同步 mfa/ 资源与本地 Python Agent 到 mfa_dist/
E:\conda_envs\gakumas-advisor\python.exe scripts\build_mfa_dist.py --python-exe E:\conda_envs\gakumas-advisor\python.exe
```
直接双击根目录的 **`启动MFAAvalonia军师.bat`** 即可启动 `MFAAvalonia.exe`：
- 支持 **模拟器 (ADB / MuMu12)** 与 **桌面端 (DMM / Win32 FramePool 后台抓帧)**；
- 勾选 **「实时 AI 军师（纯只读盯屏 · 零点击）」** 后点开始，AI 建议、5 分位数预测与风险预警会带配色实时输出在右侧任务日志栏，点「停止」随时结束。

#### 方式 B：轻量置顶透明小窗（贴靠在游戏旁）
```powershell
cd E:\gakumas-rl
python scripts\launch_advisor.py
```
或直接双击根目录的 **`启动AI军师.bat`**。

### 安全边界声明
- `advisor/` 全模块 **100% 纯只读**：仅读取屏幕像素做数值识别与展示 AI 决策概率分布，不包含任何鼠标点击、模拟按键、ADB 注入、内存读取或网络抓包代码。

## 本地单元测试

```powershell
cd E:\gakumas-rl
python -m unittest discover -s tests -v
```

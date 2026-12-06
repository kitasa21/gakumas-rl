"""一键启动 N.I.A MASTER 纯只读悬浮窗 AI 军师。

用法示例:
    python scripts/launch_advisor.py
    python scripts/launch_advisor.py --model models/nia_macro_dirA_r2_anomaly.onnx --alpha 0.92
"""

from __future__ import annotations

import argparse
import os
import sys

# 确保从任意工作目录执行都能找到 gakumas_rl / advisor 包
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from advisor.overlay_app import run_overlay  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="启动《学园偶像大师》N.I.A MASTER 纯只读 AI 军师悬浮窗")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="ONNX 模型路径（默认自动扫描 E:\\gakumas-rl\\models\\*.onnx）",
    )
    parser.add_argument(
        "--p-idol-id",
        type=int,
        default=None,
        help="初始培育 P 偶像卡 ID（默认自动选择首个非凡 SSR）",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.94,
        help="悬浮窗初始透明度 (0.65 ~ 1.0，默认 0.94)",
    )
    args = parser.parse_args()
    run_overlay(onnx_path=args.model, p_idol_id=args.p_idol_id, alpha=args.alpha)


if __name__ == "__main__":
    main()

"""将 mfa/ 资源与 Agent 打包进 mfa_dist/（搭配 MFAAvalonia.exe 构成完整一键桌面程序）。

用法:
    python scripts/build_mfa_dist.py --python-exe E:\\conda_envs\\gakumas-advisor\\python.exe
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys


def main() -> None:
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="同步 mfa/ 资源与 Agent 到 mfa_dist/ 并绑定本地 Python 路径")
    parser.add_argument("--dist", type=str, default=os.path.join(project_root, "mfa_dist"))
    parser.add_argument("--python-exe", type=str, default=sys.executable)
    args = parser.parse_args()

    src_mfa = os.path.join(project_root, "mfa")
    dist_dir = os.path.abspath(args.dist)
    os.makedirs(dist_dir, exist_ok=True)

    # 复制 resource/ 与 agent/
    for sub in ("resource", "agent"):
        src_sub = os.path.join(src_mfa, sub)
        dst_sub = os.path.join(dist_dir, sub)
        if os.path.exists(dst_sub):
            shutil.rmtree(dst_sub)
        shutil.copytree(src_sub, dst_sub)

    # 生成绑定了绝对 Python 路径的 interface.json，避免用户全局 PATH 指向旧 Python 3.7
    with open(os.path.join(src_mfa, "interface.json"), "r", encoding="utf-8") as fh:
        iface = json.load(fh)

    py_exe = os.path.abspath(args.python_exe).replace("\\", "/")
    iface["agent"] = {
        "child_exec": py_exe,
        "child_args": ["-u", "./agent/main.py"],
    }
    with open(os.path.join(dist_dir, "interface.json"), "w", encoding="utf-8") as fh:
        json.dump(iface, fh, ensure_ascii=False, indent=4)

    # 写入根目录一键双击启动脚本
    bat_path = os.path.join(project_root, "启动MFAAvalonia军师.bat")
    bat_content = (
        "@echo off\r\n"
        "chcp 65001 >nul\r\n"
        f'set "GAKUMAS_RL_ROOT={project_root}"\r\n'
        f'cd /d "{dist_dir}"\r\n'
        'start "" "MFAAvalonia.exe"\r\n'
    )
    with open(bat_path, "w", encoding="utf-8") as fh:
        fh.write(bat_content)

    print(f"[OK] 已完成 MFAAvalonia 打包同步 -> {dist_dir}")
    print(f"[OK] Agent Python 绑定为: {py_exe}")
    print(f"[OK] 双击启动脚本已生成: {bat_path}")


if __name__ == "__main__":
    main()

"""MFAAvalonia / MaaFramework AgentServer 入口脚本。"""

from __future__ import annotations

import os
import sys

# 自动把 E:\gakumas-rl 根目录加入 sys.path，确保可直接导入 advisor 与 gakumas_rl
_HERE = os.path.dirname(os.path.abspath(__file__))
for _cand in (
    os.environ.get("GAKUMAS_RL_ROOT", ""),
    os.path.dirname(os.path.dirname(_HERE)),
    os.path.dirname(os.path.dirname(os.path.dirname(_HERE))),
    r"E:\gakumas-rl",
):
    if _cand and os.path.isdir(os.path.join(_cand, "advisor")):
        if _cand not in sys.path:
            sys.path.insert(0, _cand)
        break
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from maa.agent.agent_server import AgentServer  # noqa: E402
from maa.toolkit import Toolkit  # noqa: E402

import advisor_agent  # noqa: F401,E402  # 注册 CustomAction


def main() -> None:
    Toolkit.init_option("./")
    if len(sys.argv) < 2:
        print("Usage: python main.py <socket_id>")
        sys.exit(1)

    socket_id = sys.argv[-1]
    AgentServer.start_up(socket_id)
    AgentServer.join()
    AgentServer.shut_down()


if __name__ == "__main__":
    main()

"""mock：human-confirm 的 Mock 测试入口（节点管理→测试面板）。

不依赖任何服务/文件：直接打印将要在真实执行中产出的输出形态。
"""
import json
import os

approved = os.environ.get("APPROVED", "1")
print("human-confirm mock ok")
print(json.dumps({
    "approved": approved,
    "decision": "approved" if approved == "1" else "rejected",
    "comment": "（mock 决策）",
    "waited_seconds": 0.0,
}, ensure_ascii=False))

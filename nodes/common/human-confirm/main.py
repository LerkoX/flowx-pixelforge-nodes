"""human-confirm：人工确认门节点（纯本地文件信箱，零服务依赖）。

流水线跑到本节点时写一个待确认单文件并阻塞轮询，直到人类提交决策：

    ~/.flowx-confirm/
    ├── 1421_SwGate.json               # 待确认单（节点写，title/message/pending）
    └── 1421_SwGate.decision.json      # 决策（人写，存在且合法 = 决策完成）

人决策的三种方式（节点 stdout 打印现成命令）：
    1. 画布节点按钮（执行中 widget 经 Studio 信箱桥端点
       /executions/:id/nodes/:nodeId/confirm 写决策文件，与 CLI 平级）
    2. 自带 CLI：flowx-confirm decide 1421_SwGate approved "画质OK"
    3. echo '{"decision":"approved","comment":"ok"}' \\
         > ~/.flowx-confirm/1421_SwGate.decision.json

决策文件写到一半（echo 非原子）会被节点 JSON 解析失败兜住，视为未完成
继续等，下一轮重读——天然容忍半截写入。

设计约束：纯文件系统交互，零网络、零服务依赖（不碰推理服务/Studio）——
等待期间 GPU 机器可以关机，确认数据全在本地。重跑幂等：启动时清掉旧
决策文件、重写待确认单（重置 pending）。决策后信箱清理（决策留痕在
节点 emit 输出/执行记录里）。

输出 approved（1/0）/decision/comment/waited_seconds——approved 可接下游
条件分支：拒绝走替代路径，通过走主线。
"""
import json
import os
import re
import time

from flowx_client import emit, flush_print, param

POLL_FLOOR = 1.0
KEY_RE = re.compile(r"[^A-Za-z0-9_.-]")   # 信箱文件名白名单
VALID_DECISIONS = ("approved", "rejected")
# 信箱目录固化（平台约定）：与 Studio 信箱桥端点 /executions/:id/nodes/:nodeId/confirm
# 共用（两端同读 FLOWX_CONFIRM_DIR env 覆盖）。不作为节点参数暴露——参数与 Studio
# 配置分叉会造成 widget 按钮和节点轮询看的是两个信箱的隐蔽坑。
BOX_DIR = os.path.expanduser(
    os.environ.get("FLOWX_CONFIRM_DIR", "~/.flowx-confirm"))


def box_key():
    """信箱 key：{FLOWX_EXECUTION_ID}_{FLOWX_NODE_ID}（文件名安全化）。"""
    raw = "{}_{}".format(os.environ.get("FLOWX_EXECUTION_ID", "0"),
                         os.environ.get("FLOWX_NODE_ID", "node"))
    return KEY_RE.sub("_", raw)


def _atomic_write(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def _cleanup(*paths):
    """信箱清理（正常决策/超时 fail 退出都走——节点退出即信箱清空，
    决策留痕在节点输出与执行记录里）。"""
    for p in paths:
        try:
            if os.path.exists(p):
                os.remove(p)
        except OSError:
            pass


def main():
    title = (param("title", "等待人工确认") or "").strip() or "等待人工确认"
    message = param("message", "") or ""
    timeout_minutes = float(param("timeout_minutes", "0") or 0)
    on_timeout = (param("on_timeout", "reject") or "reject").strip().lower()
    if on_timeout not in ("approve", "reject", "fail"):
        on_timeout = "reject"
    poll_seconds = max(POLL_FLOOR, float(param("poll_seconds", "5") or 5))
    confirm_dir = BOX_DIR

    key = box_key()
    os.makedirs(confirm_dir, exist_ok=True)
    pending_path = os.path.join(confirm_dir, key + ".json")
    decision_path = os.path.join(confirm_dir, key + ".decision.json")

    # 重置信箱：清掉旧决策（重跑场景残留），写新的待确认单
    for p in (decision_path,):
        if os.path.exists(p):
            os.remove(p)
    started = time.time()
    _atomic_write(pending_path, json.dumps({
        "key": key, "title": title, "message": message,
        "status": "pending", "created": started,
        "execution_id": os.environ.get("FLOWX_EXECUTION_ID", ""),
        "node_id": os.environ.get("FLOWX_NODE_ID", ""),
    }, ensure_ascii=False, indent=1))

    cmd = (f"flowx-confirm decide {key} approved|rejected \"意见\"")
    flush_print(
        f"[human-confirm] ⏸ 等待人工确认（信箱 {pending_path}）\n"
        f"  标题: {title}\n"
        f"  说明: {message or '（无）'}\n"
        f"  超时: {'无限等待' if timeout_minutes <= 0 else f'{timeout_minutes:g} 分钟后按 {on_timeout} 自动决策'}\n"
        f"  决策: 画布节点按钮（执行中在节点上点 ✅通过/❌拒绝）\n"
        f"       或 CLI: {cmd}\n"
        f"       或 echo '{{\"decision\":\"approved\",\"comment\":\"ok\"}}' > {decision_path}")

    deadline = None if timeout_minutes <= 0 else started + timeout_minutes * 60
    decision, comment = None, ""
    warned = False
    while True:
        if deadline is not None and time.time() >= deadline:
            if on_timeout == "fail":
                _cleanup(pending_path, decision_path)
                raise SystemExit(
                    f"human-confirm: 等待人工确认超时（{timeout_minutes:g} 分钟），"
                    f"on_timeout=fail，节点中止")
            decision = "approved" if on_timeout == "approve" else "rejected"
            comment = (f"（等待超时 {timeout_minutes:g} 分钟，"
                       f"按 on_timeout={on_timeout} 自动决策）")
            flush_print(f"[human-confirm] 超时自动决策: {decision}")
            break
        if os.path.exists(decision_path):
            try:
                with open(decision_path, "r", encoding="utf-8") as f:
                    d = json.load(f)
                dec = str(d.get("decision") or "").strip().lower()
                if dec not in VALID_DECISIONS:
                    raise ValueError(f"decision 必须是 {'|'.join(VALID_DECISIONS)}")
                decision, comment = dec, str(d.get("comment") or "")
                break
            except (ValueError, OSError) as e:
                # 决策文件写到一半 / 非法内容：视为未完成，下轮重读
                if not warned:
                    flush_print(f"[human-confirm] 决策文件存在但未完成"
                                f"（{e}），继续等待…")
                    warned = True
        time.sleep(poll_seconds)

    waited = round(time.time() - started, 1)
    flush_print(f"[human-confirm] ✅ 决策: {decision}"
                f"{'（' + comment + '）' if comment else ''}（等待 {waited}s）")
    _cleanup(pending_path, decision_path)

    emit(approved=1 if decision == "approved" else 0,
         decision=decision, comment=comment, waited_seconds=waited)


if __name__ == "__main__":
    main()

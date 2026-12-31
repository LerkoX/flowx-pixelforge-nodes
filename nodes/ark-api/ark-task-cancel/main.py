"""ark-task-cancel：取消/删除火山方舟异步任务（DELETE /contents/generations/tasks/{id}）。

⚠️ 方舟限制：**只支持取消 queued 状态的任务**；running 无法取消（服务端会报错），
本节点遇到这种情况不会失败退出，而是返回 result=not_cancellable 并给出提示。
已结束任务（succeeded/failed/cancelled/expired）的 DELETE 是删除任务记录，
不影响已下载到本地的产物。
"""
import os
import sys
import time

from ark_api import ArkClient, ArkError
from flowx_client import emit, param


def main():
    key = param("api_key", "") or os.environ.get("ARK_API_KEY", "")
    base_url = param("base_url", "") or None
    cli = ArkClient(key, base_url=base_url or "https://ark.cn-beijing.volces.com/api/v3")
    task_id = (param("task_id", "") or "").strip()
    if not task_id:
        print("[error] task_id 不能为空", file=sys.stderr, flush=True)
        sys.exit(1)

    t0 = time.time()
    status = ""
    try:
        task = cli.task_get(task_id)
        status = (task.get("status") or "").lower()
    except ArkError as e:
        print("[warn] 预查状态失败（继续尝试取消）：%s" % e, flush=True)

    result = ""
    message = ""
    if status and status != "queued":
        result = "not_cancellable"
        message = ("任务当前状态 %s：方舟只支持取消 queued 状态的任务；"
                   "running 只能等它跑完（可用 ark-task-query 取回结果）" % status)
        print("[skip] %s" % message, flush=True)
    else:
        try:
            cli.task_cancel(task_id)
            result = "cancelled" if status == "queued" else "deleted"
            message = "已请求取消/删除（queued 取消后 24h 自动删除记录）"
            print("[done] task_id=%s %s" % (task_id, message), flush=True)
        except ArkError as e:
            result = "failed"
            message = str(e)[:300]
            print("[error] %s" % e, file=sys.stderr, flush=True)

    emit(task_id=task_id, result=result, status=status, message=message,
         elapsed_seconds=int(time.time() - t0))
    if result == "failed":
        sys.exit(1)


if __name__ == "__main__":
    main()

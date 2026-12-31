"""ark-task-list：列出火山方舟异步任务（GET /contents/generations/tasks）。

用途：找回丢失的 task_id（进程被 SIGKILL、忘了记录、执行记录被清）——
配合 <output_dir>/.ark_tasks.jsonl 双保险。
"""
import json
import os
import sys
import time

from ark_api import ArkClient, ArkError
from flowx_client import emit, param


def main():
    key = param("api_key", "") or os.environ.get("ARK_API_KEY", "")
    base_url = param("base_url", "") or None
    cli = ArkClient(key, base_url=base_url or "https://ark.cn-beijing.volces.com/api/v3")

    page_num = int(float(param("page_num", 1) or 1))
    page_size = int(float(param("page_size", 20) or 20))
    status = (param("status", "") or "").strip()
    model = (param("model", "") or "").strip()
    # widget 下拉占位符（如 "(全部)"）视为不过滤
    if status.startswith(("(", "（")):
        status = ""
    if model.startswith(("(", "（")):
        model = ""
    status = status or None
    model = model or None

    t0 = time.time()
    try:
        resp = cli.task_list(page_num=page_num, page_size=page_size,
                             status=status, model=model)
    except ArkError as e:
        print("[error] %s" % e, file=sys.stderr, flush=True)
        sys.exit(1)

    items = resp.get("data") or resp.get("items") or resp.get("tasks") or []
    if not isinstance(items, list):
        items = []
    total = resp.get("total") or resp.get("total_count") or len(items)

    brief = []
    for t in items:
        if not isinstance(t, dict):
            continue
        content = t.get("content") or {}
        brief.append({
            "id": t.get("id"),
            "model": t.get("model"),
            "status": t.get("status"),
            "created_at": t.get("created_at"),
            "duration": t.get("duration"),
            "resolution": t.get("resolution"),
            "ratio": t.get("ratio"),
            "video_url": bool(content.get("video_url")),
            "error": (t.get("error") or {}).get("message"),
        })
        print("[task] %s %s %s" % (t.get("id"), t.get("model"), t.get("status")), flush=True)

    emit(tasks=json.dumps(brief, ensure_ascii=False), total=total,
         page_num=page_num, page_size=page_size,
         elapsed_seconds=int(time.time() - t0))


if __name__ == "__main__":
    main()

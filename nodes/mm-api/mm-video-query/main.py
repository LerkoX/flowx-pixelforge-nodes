"""mm-video-query：查询 MiniMax 云端视频任务，succeeded 时可选下载落盘。"""
import os
import re
import signal
import sys
import time

from flowx_client import emit, param
from minimax_api import VIDEO_V2_MODEL, VIDEO_WAIT_TIMEOUT_DEFAULT, MinimaxClient, MinimaxError


def sanitize(s):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s or "mm")


def main():
    key = param("api_key", "") or os.environ.get("MINIMAX_API_KEY", "")
    cli = MinimaxClient(key, region=param("region", "cn") or "cn")
    model = param("model", VIDEO_V2_MODEL)
    task_id = (param("task_id", "") or "").strip()
    auto_download = (param("auto_download", "1") or "1") in ("1", "true", "True")
    wait_finish = (param("wait_finish", "0") or "0") in ("1", "true", "True")
    poll_interval = int(param("poll_interval", 10) or 10)
    out_dir = os.path.expanduser(param("output_dir", "~/flowx-output"))
    prefix = sanitize(param("filename_prefix", "mm-video"))
    if not task_id:
        print("[error] task_id 不能为空", file=sys.stderr)
        sys.exit(1)

    stop = {"flag": False}
    try:
        signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))
        signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))
    except (ValueError, OSError):
        pass

    err_msg = ""
    try:
        if model == VIDEO_V2_MODEL:
            if wait_finish:
                task = cli.video_wait_v2(task_id, poll_interval=poll_interval,
                                         timeout=VIDEO_WAIT_TIMEOUT_DEFAULT,
                                         stop_check=lambda: stop["flag"])
            else:
                task = cli.video_query_v2(task_id)
            status = task.get("status", "?")
            err = task.get("error") or {}
            err_msg = err.get("message") or err.get("code") or ""
            url = (task.get("content") or {}).get("url") if status == "succeeded" else None
        else:
            if wait_finish:
                resp = cli.video_wait_v1(task_id, poll_interval=poll_interval,
                                         timeout=VIDEO_WAIT_TIMEOUT_DEFAULT,
                                         stop_check=lambda: stop["flag"])
            else:
                resp = cli.video_query_v1(task_id)
            status = resp.get("status", "?")
            url = None
            file_id = resp.get("file_id")
            if status == "Success" and auto_download and file_id:
                url = cli.file_retrieve(file_id)
        if status in ("failed", "Fail", "cancelled", "expired"):
            print("[error] 任务终态失败 status=%s %s" % (status, err_msg), file=sys.stderr)
            emit(task_id=task_id, status=status, error=err_msg)
            sys.exit(1)
    except KeyboardInterrupt:
        emit(task_id=task_id, status="interrupted")
        return
    except MinimaxError as e:
        print("[error] %s" % e, file=sys.stderr)
        sys.exit(1)

    file_path = ""
    if url and auto_download:
        out_path = os.path.join(out_dir, "%s_%s.mp4" % (prefix, time.strftime("%Y%m%d_%H%M%S")))
        cli.download(url, out_path)
        file_path = out_path
        print("[done] %s" % out_path, flush=True)
    emit(task_id=task_id, status=status, file_path=file_path, error=err_msg)


if __name__ == "__main__":
    main()

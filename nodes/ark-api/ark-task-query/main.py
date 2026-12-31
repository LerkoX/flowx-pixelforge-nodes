"""ark-task-query：查询/等待/下载火山方舟异步任务（Seedance 视频等）。

用途：
- 配合 seedance-video-generate 的 submit_only 模式异步取货
- 取回被终止/超时/下载失败的任务（任务 ID 7 天有效，视频 URL 24h 有效、
  2.5/2.6 下载次数上限 100 次 → 查到 succeeded 就尽快下载）
- 也可只查状态不下载（auto_download=false）

自适应产物：content.video_url / audio_url / last_frame_url / file_url。
"""
import os
import signal
import sys
import time

from ark_api import (DEFAULT_POLL_INTERVAL, VIDEO_WAIT_TIMEOUT_DEFAULT, ArkClient,
                     ArkError, ArkTaskInterrupted, ArkTaskTimeout, append_task_log,
                     extract_task_outputs)
from flowx_client import emit, param


def _bool(name, default):
    raw = param(name, "")
    if raw == "" or raw is None or str(raw).strip().startswith(("(", "（")):
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _sanitize(s):
    import re
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s or "ark")


def _ext_of(url, default):
    path = (url or "").split("?")[0]
    ext = os.path.splitext(path)[1].lower()
    return ext if ext in (".mp4", ".mov", ".wav", ".mp3", ".jpg", ".jpeg", ".png") else default


def main():
    key = param("api_key", "") or os.environ.get("ARK_API_KEY", "")
    base_url = param("base_url", "") or None
    cli = ArkClient(key, base_url=base_url or "https://ark.cn-beijing.volces.com/api/v3")

    task_id = (param("task_id", "") or "").strip()
    if not task_id:
        print("[error] task_id 不能为空", file=sys.stderr, flush=True)
        sys.exit(1)
    wait_finish = _bool("wait_finish", True)
    auto_download = _bool("auto_download", True)
    poll_interval = int(float(param("poll_interval", DEFAULT_POLL_INTERVAL) or DEFAULT_POLL_INTERVAL))
    timeout = int(float(param("timeout", VIDEO_WAIT_TIMEOUT_DEFAULT) or VIDEO_WAIT_TIMEOUT_DEFAULT))
    out_dir = os.path.expanduser(param("output_dir", "~/flowx-output"))
    prefix = _sanitize(param("filename_prefix", "ark-task"))
    log_path = os.path.join(out_dir, ".ark_tasks.jsonl")

    stop = {"flag": False}

    def _on_sig(_sig, _frm):
        stop["flag"] = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _on_sig)
        except (ValueError, OSError):
            pass

    def on_poll(task, elapsed):
        print("[poll] status=%s elapsed=%.0fs" % ((task.get("status") or "?"), elapsed),
              flush=True)

    t0 = time.time()
    try:
        if wait_finish:
            task = cli.task_wait(task_id, poll_interval=poll_interval, timeout=timeout,
                                 on_poll=on_poll, stop_check=lambda: stop["flag"])
        else:
            task = cli.task_get(task_id)
    except ArkTaskInterrupted:
        print("[abort] 查询被终止（任务仍在云端，task_id=%s）" % task_id, flush=True)
        emit(task_id=task_id, status="interrupted", elapsed_seconds=int(time.time() - t0))
        return
    except ArkTaskTimeout as e:
        print("[warn] %s" % e, flush=True)
        emit(task_id=task_id, status="timeout", elapsed_seconds=int(time.time() - t0))
        return
    except ArkError as e:
        print("[error] %s" % e, file=sys.stderr, flush=True)
        emit(task_id=task_id, status="failed", error=str(e)[:300],
             elapsed_seconds=int(time.time() - t0))
        sys.exit(1)

    status = (task.get("status") or "").lower()
    err = task.get("error") or {}
    usage = task.get("usage") or {}
    outs = extract_task_outputs(task)

    file_path = ""
    last_frame_path = ""
    audio_path = ""
    if status == "succeeded" and auto_download:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        for key_name, target in (("video_url", "file_path"), ("audio_url", "audio_path"),
                                 ("last_frame_url", "last_frame_path")):
            url = outs.get(key_name)
            if not url:
                continue
            default_ext = {"video_url": ".mp4", "audio_url": ".wav",
                           "last_frame_url": ".jpg"}[key_name]
            out = os.path.join(out_dir, "%s_%s%s" % (prefix, stamp, _ext_of(url, default_ext)))
            try:
                cli.download(url, out)
                if target == "file_path":
                    file_path = out
                elif target == "audio_path":
                    audio_path = out
                else:
                    last_frame_path = out
                print("[done] %s" % out, flush=True)
            except Exception as e:  # noqa: BLE001
                print("[warn] %s 下载失败（URL 24h 内有效，可重试）：%s" % (key_name, e),
                      flush=True)
        append_task_log(log_path, {"task_id": task_id, "event": "downloaded",
                                   "file_path": file_path or audio_path})

    emit(task_id=task_id, status=status,
         file_path=file_path, audio_path=audio_path, last_frame_path=last_frame_path,
         model=task.get("model") or "",
         duration=task.get("duration") or 0,
         resolution=task.get("resolution") or "",
         ratio=task.get("ratio") or "",
         usage_tokens=usage.get("completion_tokens") or 0,
         error=(err.get("message") or "")[:300],
         elapsed_seconds=int(time.time() - t0))


if __name__ == "__main__":
    main()

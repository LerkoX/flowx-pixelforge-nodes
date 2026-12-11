"""mm-video-generate：MiniMax 官方云 API 视频生成（纯客户端，不走推理服务）。

MiniMax-H3 走 v2（content 数组 + 轮询 /v2/query），Hailuo 系列走 v1（file_id 中转）。
本地媒体自动处理：≤上限 base64 data URI；超限自动 /v1/files/upload 转 mm_file://。
SIGTERM（终止执行）时在宽限期内退出并保留 task_id——云端任务不会取消，
可用 mm-video-query 续查取货。
"""
import json
import os
import re
import signal
import sys
import time

from flowx_client import emit, param
from minimax_api import (VIDEO_V2_MODEL, VIDEO_WAIT_TIMEOUT_DEFAULT, MinimaxClient,
                         MinimaxError)


def split_list(s):
    """JSON 数组 / 逗号 / 换行分隔 -> 路径列表。"""
    s = (s or "").strip()
    if not s:
        return []
    if s.startswith("["):
        try:
            v = json.loads(s)
            return [str(x).strip() for x in v if str(x).strip()]
        except ValueError:
            pass
    out = []
    for part in re.split(r"[,\n]", s):
        part = part.strip()
        if part:
            out.append(part)
    return out


def sanitize(s):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s or "mm")


def main():
    key = param("api_key", "") or os.environ.get("MINIMAX_API_KEY", "")
    region = param("region", "cn") or "cn"
    cli = MinimaxClient(key, region=region)
    model = param("model", VIDEO_V2_MODEL)
    wait_mode = (param("wait_mode", "submit_wait") or "submit_wait") == "submit_wait"
    prompt = param("prompt", "")
    duration = int(float(param("duration", 5) or 0))
    resolution = (param("resolution", "768P") or "").strip()
    ratio = (param("ratio", "") or "").strip()
    if ratio in ("(auto)", "auto(默认)"):
        ratio = ""  # widget 下拉占位符：不传
    poll_interval = int(param("poll_interval", 10) or 10)
    out_dir = os.path.expanduser(param("output_dir", "~/flowx-output"))
    prefix = sanitize(param("filename_prefix", "mm-video"))

    first_frame = param("first_frame", "") or None
    last_frame = param("last_frame", "") or None
    ref_images = split_list(param("ref_images", ""))
    ref_videos = split_list(param("ref_videos", ""))
    ref_audio = split_list(param("ref_audio", ""))

    stop = {"flag": False}

    def on_sigterm(_sig, _frm):
        stop["flag"] = True

    try:
        signal.signal(signal.SIGTERM, on_sigterm)
        signal.signal(signal.SIGINT, on_sigterm)
    except (ValueError, OSError):
        pass  # 非 main 线程等环境

    def on_poll(task, elapsed):
        st = task.get("status") if isinstance(task, dict) else str(task)
        print("[poll] status=%s elapsed=%.0fs" % (st, elapsed), flush=True)

    t0 = time.time()
    is_v2 = model == VIDEO_V2_MODEL
    try:
        if is_v2:
            task_id = cli.video_generate_v2(
                prompt, first_frame=first_frame, last_frame=last_frame,
                reference_images=ref_images, reference_videos=ref_videos,
                reference_audios=ref_audio, resolution=resolution or None,
                duration=duration or None, ratio=ratio or None)
        else:
            if first_frame is None and last_frame:
                first_frame = last_frame  # v1 只有首帧入参
            task_id = cli.video_generate_v1(
                prompt, model, first_frame_image=first_frame,
                duration=duration or None, resolution=resolution or None)
    except MinimaxError as e:
        print("[error] %s" % e, file=sys.stderr, flush=True)
        sys.exit(1)
    print("[submit] task_id=%s model=%s (%.1fs)" % (task_id, model, time.time() - t0), flush=True)

    if not wait_mode:
        emit(task_id=task_id, status="submitted", model=model, elapsed_seconds=int(time.time() - t0))
        return

    try:
        if is_v2:
            task = cli.video_wait_v2(task_id, poll_interval=poll_interval,
                                     timeout=VIDEO_WAIT_TIMEOUT_DEFAULT,
                                     on_poll=on_poll, stop_check=lambda: stop["flag"])
            url = ((task.get("content") or {}).get("url")) if isinstance(task, dict) else None
            status = task.get("status", "succeeded") if isinstance(task, dict) else "succeeded"
        else:
            resp = cli.video_wait_v1(task_id, poll_interval=poll_interval,
                                     timeout=VIDEO_WAIT_TIMEOUT_DEFAULT,
                                     on_poll=on_poll, stop_check=lambda: stop["flag"])
            status = "succeeded"
            url = None
            file_id = (resp or {}).get("file_id")
            if file_id:
                url = cli.file_retrieve(file_id)
        if not url:
            raise MinimaxError(0, "任务成功但未取得下载地址 (task_id=%s)" % task_id)
    except KeyboardInterrupt:
        emit(task_id=task_id, status="interrupted", model=model,
             elapsed_seconds=int(time.time() - t0))
        return
    except MinimaxError as e:
        print("[error] %s" % e, file=sys.stderr, flush=True)
        emit(task_id=task_id, status="failed", model=model,
             elapsed_seconds=int(time.time() - t0))
        sys.exit(1)

    out_path = os.path.join(out_dir, "%s_%s.mp4" % (prefix, time.strftime("%Y%m%d_%H%M%S")))
    cli.download(url, out_path)
    print("[done] %s (%.1fs)" % (out_path, time.time() - t0), flush=True)
    emit(task_id=task_id, status=status, file_path=out_path, model=model,
         elapsed_seconds=int(time.time() - t0))


if __name__ == "__main__":
    main()

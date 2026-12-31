"""mm-video-generate：MiniMax 官方云 API 视频生成（纯客户端，不走推理服务）。

MiniMax-H3 走 v2（content 数组 + 轮询 /v2/query），Hailuo 系列走 v1（file_id 中转）。
本地媒体自动处理：≤上限 base64 data URI；超限自动 /v1/files/upload 转 mm_file://。
SIGTERM（终止执行）时在宽限期内退出并保留 task_id——云端任务不会取消，
可用 mm-video-query 续查取货。

**1.1.0 起本节点只做「提交 + 轮询 + 落盘」**：提示词/规格/参考媒体/凭证全部由
上游编排节点提供（mm-video-prompt / mm-video-size / mm-video-refs|mm-video-frames /
mm-api-auth），不再内置任何字面默认值——缺参数会直接点名该接哪个节点。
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
    """JSON 数组 / 逗号 / 换行分隔 -> 路径列表。

    额外兜底：上游节点输出**空数组**时，Studio 的绑定渲染会给出 Go 占位串
    （如 `<[]interface {} Value>`），这里当空处理并告警，避免下游把它当路径。
    """
    s = (s or "").strip()
    if not s:
        return []
    if s.startswith("<") and s.endswith(">"):
        print("[warn] 忽略空值占位：%s（上游输出为空数组）" % s, flush=True)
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


def _require(name, value, source):
    """编排节点拆分后本节点不再有字面默认值——缺失即点名该接哪个上游节点。"""
    v = str(value or "").strip()
    if not v:
        raise SystemExit(
            "[error] mm-video-generate: 缺少参数 %s —— 请接 %s 节点"
            "（1.1.0 起不再内置默认值）" % (name, source))
    return v


def main():
    prompt = _require("prompt", param("prompt", ""), "mm-video-prompt")
    model = _require("model", param("model", ""), "mm-api-auth")
    wait_mode = _require("wait_mode", param("wait_mode", ""), "mm-api-auth") == "submit_wait"
    region = _require("region", param("region", ""), "mm-api-auth")
    resolution = _require("resolution", param("resolution", ""), "mm-video-size")
    ratio = _require("ratio", param("ratio", ""), "mm-video-size")
    duration_raw = _require("duration", param("duration", ""), "mm-video-size")
    poll_raw = _require("poll_interval", param("poll_interval", ""), "mm-api-auth")
    prefix_raw = _require("filename_prefix", param("filename_prefix", ""), "mm-api-auth")
    out_dir_raw = _require("output_dir", param("output_dir", ""), "mm-api-auth")
    key = param("api_key", "") or os.environ.get("MINIMAX_API_KEY", "")
    if not key:
        raise SystemExit("[error] mm-video-generate: 缺少 api_key —— 请接 mm-api-auth 节点"
                         "或设置执行机环境变量 MINIMAX_API_KEY")
    try:
        duration = int(float(duration_raw))
        poll_interval = int(float(poll_raw))
    except (TypeError, ValueError):
        raise SystemExit("[error] mm-video-generate: duration/poll_interval 必须是整数秒"
                         "（duration=%r poll_interval=%r）" % (duration_raw, poll_raw))
    cli = MinimaxClient(key, region=region)
    out_dir = os.path.expanduser(out_dir_raw)
    prefix = sanitize(prefix_raw)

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

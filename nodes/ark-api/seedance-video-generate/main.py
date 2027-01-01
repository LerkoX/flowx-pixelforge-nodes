"""seedance-video-generate：火山方舟 Seedance 视频生成（纯客户端节点，不走推理服务）。

异步任务：POST /contents/generations/tasks → 轮询 GET /tasks/{id} → 下载 content.video_url。
- wait_mode=submit_wait：提交后轮询到终态并落盘
- wait_mode=submit_only：只提交返回 task_id（配合 ark-task-query 异步取货）

终止兜底（SIGTERM / 超时）：
- 提交成功即把 task_id 追加到 <output_dir>/.ark_tasks.jsonl（防 SIGKILL 丢失）
- cancel_on_abort=true（默认）：终止瞬间查一次状态，仍 queued 就 DELETE 取消（省钱）；
  已 running 无法取消（方舟只支持取消 queued），保留 task_id 供 ark-task-query 取回
"""
import os
import signal
import sys
import time

from ark_api import (ArkClient, ArkError, ArkTaskInterrupted, ArkTaskTimeout,
                     append_task_log, build_video_payload, extract_task_outputs, split_list)
from flowx_client import emit, param


def _is_placeholder(v):
    """widget 下拉占位符（如 "(不传)" / "（默认）"）视为未设置。"""
    s = str(v or "").strip()
    return s.startswith("(") or s.startswith("（")


def _bool(name, default):
    raw = param(name, "")
    if raw == "" or raw is None or _is_placeholder(raw):
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _tri_bool(name):
    """三态：未设置/占位符/-1 → None（不传该参数）；否则 True/False。"""
    raw = param(name, "")
    if raw == "" or raw is None or _is_placeholder(raw):
        return None
    if str(raw).strip() == "-1":
        return None
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _opt(name):
    v = param(name, "")
    v = (v or "").strip()
    if not v or _is_placeholder(v):
        return None
    return v


def _require(name, source, cast=str):
    """必填参数：1.1.0 起不再内置默认值，缺失即点名该接哪个编排节点。"""
    v = param(name, "")
    if v is None or (isinstance(v, str) and not v.strip()):
        raise SystemExit(
            "[error] seedance-video-generate: 缺少参数 %s —— 请接 %s 节点"
            "（1.1.0 起不再内置默认值）" % (name, source))
    try:
        return cast(v)
    except (TypeError, ValueError):
        raise SystemExit("[error] seedance-video-generate: 参数 %s=%r 类型不合法（应为 %s）"
                         % (name, v, cast.__name__))


def _sanitize(s):
    import re
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s or "seedance")


def main():
    key = param("api_key", "") or os.environ.get("ARK_API_KEY", "")
    if not key:
        raise SystemExit("[error] seedance-video-generate: 缺少 api_key —— 请接 seedance-auth 节点"
                         "或设置执行机环境变量 ARK_API_KEY")
    base_url = param("base_url", "") or None
    cli = ArkClient(key, base_url=base_url or "https://ark.cn-beijing.volces.com/api/v3")

    prompt = _require("prompt", "seedance-prompt")
    model = _require("model", "seedance-auth")
    wait_mode = _require("wait_mode", "seedance-auth")
    out_dir = os.path.expanduser(_require("output_dir", "seedance-auth"))
    prefix = _sanitize(_require("filename_prefix", "seedance-auth"))
    poll_interval = _require("poll_interval", "seedance-auth", int)
    timeout = _require("timeout", "seedance-auth", int)
    cancel_on_abort = str(_require("cancel_on_abort", "seedance-auth")).strip() in ("1", "true", "yes", "on")
    _ratio = _require("ratio", "seedance-size")
    _duration = _require("duration", "seedance-size")
    _resolution = _require("resolution", "seedance-size")
    log_path = os.path.join(out_dir, ".ark_tasks.jsonl")

    stop = {"flag": False}

    def _on_sig(_sig, _frm):
        stop["flag"] = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _on_sig)
        except (ValueError, OSError):
            pass

    def _try_cancel(task_id, why):
        """终止时尽量取消：仅 queued 可取消，running 取消不了（方舟限制）。"""
        if not cancel_on_abort:
            print("[abort] cancel_on_abort=false，保留云端任务 task_id=%s" % task_id, flush=True)
            return
        try:
            task = cli.task_get(task_id)
            status = (task.get("status") or "").lower()
            if status == "queued":
                cli.task_cancel(task_id)
                print("[abort] %s：任务仍排队 → 已取消 task_id=%s" % (why, task_id), flush=True)
                append_task_log(log_path, {"task_id": task_id, "model": model,
                                           "event": "cancelled_on_abort"})
            else:
                print("[abort] %s：任务状态 %s 无法取消（方舟仅支持取消 queued），"
                      "保留 task_id=%s，可用 ark-task-query 取回" % (why, status, task_id),
                      flush=True)
        except ArkError as e:
            print("[abort] 取消尝试失败（忽略）：%s" % e, flush=True)

    def on_poll(task, elapsed):
        print("[poll] status=%s elapsed=%.0fs" % ((task.get("status") or "?"), elapsed),
              flush=True)

    t0 = time.time()
    try:
        payload = build_video_payload(
            cli, model, prompt,
            first_frame=_opt("first_frame"), last_frame=_opt("last_frame"),
            ref_images=split_list(param("ref_images", "")),
            ref_videos=split_list(param("ref_videos", "")),
            ref_audios=split_list(param("ref_audio", "")),
            ratio=_opt("ratio") or _ratio, duration=_opt("duration") or _duration,
            resolution=_opt("resolution") or _resolution,
            generate_audio=_tri_bool("generate_audio"),
            watermark=_tri_bool("watermark"),
            output_format=_opt("output_format"),
            return_last_frame=_bool("return_last_frame", False),
            draft=_bool("draft", False),
            task_type=_opt("task_type"),
            draft_task_id=_opt("draft_task_id"),
            priority=_opt("priority"),
            execution_expires_after=_opt("execution_expires_after"),
            callback_url=_opt("callback_url"),
            safety_identifier=_opt("safety_identifier"),
        )
    except ArkError as e:
        print("[error] 提交前校验失败：%s" % e, file=sys.stderr, flush=True)
        sys.exit(1)

    try:
        task_id = cli.task_create(payload)
    except ArkError as e:
        print("[error] %s" % e, file=sys.stderr, flush=True)
        sys.exit(1)
    print("[submit] task_id=%s model=%s (%.1fs)" % (task_id, model, time.time() - t0), flush=True)
    append_task_log(log_path, {"task_id": task_id, "model": model, "event": "submitted",
                               "wait_mode": wait_mode})

    if wait_mode == "submit_only":
        emit(task_id=task_id, status="submitted", model=model,
             elapsed_seconds=int(time.time() - t0))
        return

    try:
        task = cli.task_wait(task_id, poll_interval=poll_interval, timeout=timeout,
                             on_poll=on_poll, stop_check=lambda: stop["flag"])
    except ArkTaskInterrupted:
        _try_cancel(task_id, "执行被终止")
        emit(task_id=task_id, status="interrupted", model=model,
             elapsed_seconds=int(time.time() - t0))
        return
    except ArkTaskTimeout as e:
        print("[warn] %s" % e, flush=True)
        emit(task_id=task_id, status="timeout", model=model,
             elapsed_seconds=int(time.time() - t0))
        return
    except ArkError as e:
        print("[error] %s" % e, file=sys.stderr, flush=True)
        emit(task_id=task_id, status="failed", model=model,
             elapsed_seconds=int(time.time() - t0))
        sys.exit(1)

    outs = extract_task_outputs(task)
    url = outs.get("video_url")
    if not url:
        print("[error] 任务成功但未取得 video_url (task_id=%s)" % task_id,
              file=sys.stderr, flush=True)
        emit(task_id=task_id, status="failed", model=model,
             elapsed_seconds=int(time.time() - t0))
        sys.exit(1)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(out_dir, "%s_%s.mp4" % (prefix, stamp))
    try:
        cli.download(url, out_path)
    except Exception as e:  # noqa: BLE001
        print("[error] 下载失败（URL 24h 内有效，可重试）：%s" % e, file=sys.stderr, flush=True)
        emit(task_id=task_id, status="download_failed", model=model,
             elapsed_seconds=int(time.time() - t0))
        sys.exit(1)
    print("[done] %s (%.1fs)" % (out_path, time.time() - t0), flush=True)

    last_frame_path = ""
    if outs.get("last_frame_url"):
        try:
            last_frame_path = cli.download(
                outs["last_frame_url"], os.path.join(out_dir, "%s_%s_last.jpg" % (prefix, stamp)))
        except Exception as e:  # noqa: BLE001
            print("[warn] 尾帧下载失败（忽略）：%s" % e, flush=True)

    usage = task.get("usage") or {}
    append_task_log(log_path, {"task_id": task_id, "model": model, "event": "succeeded",
                               "file_path": out_path})
    emit(task_id=task_id, status=(task.get("status") or "succeeded"),
         file_path=out_path, last_frame_path=last_frame_path,
         model=task.get("model") or model,
         duration=task.get("duration") or 0,
         resolution=task.get("resolution") or "",
         ratio=task.get("ratio") or "",
         usage_tokens=usage.get("completion_tokens") or 0,
         elapsed_seconds=int(time.time() - t0))


if __name__ == "__main__":
    main()

"""seed-audio-generate：火山方舟 Seed Audio 音频生成（同步接口）。

POST /contents/generations（**不是** /tasks）→ {"id":..., "content":{"audios":[{"url":...}]}}
真机探测确认（2026-12）：Seed Audio 1.5 走同步端点，models 元数据里的
`api_supported.contents/generations=true` 指的是这个同步端点，任务版
`/contents/generations/tasks` 会报 "does not support content generation"。

已确认存在的参数只有：model / content[] / duration(int) / watermark(bool) /
output_format(string)。⚠️ 方舟对**未知参数静默忽略并照常执行（真实计费）**，
因此本节点不发送任何未验证参数。

⚠️ 同步接口：执行被终止时无法取消云端计算，只会丢弃结果。
"""
import json
import os
import re
import sys
import time

from ark_api import (AUDIO_TIMEOUT_DEFAULT, SEED_AUDIO_MODELS, ArkClient, ArkError,
                     build_audio_payload, extract_task_outputs, split_list)
from flowx_client import emit, param


def _is_placeholder(v):
    s = str(v or "").strip()
    return s.startswith("(") or s.startswith("（")


def _opt(name):
    v = (param(name, "") or "").strip()
    if not v or _is_placeholder(v):
        return None
    return v


def _bool_opt(name):
    raw = (param(name, "") or "").strip()
    if raw == "" or _is_placeholder(raw):
        return None
    return raw.lower() in ("1", "true", "yes", "on")


def _sanitize(s):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s or "seed-audio")


def _ext_of(url, default=".wav"):
    path = (url or "").split("?")[0]
    ext = os.path.splitext(path)[1].lower()
    return ext if ext in (".wav", ".mp3", ".mp4", ".mov", ".m4a", ".aac", ".flac") else default


def main():
    key = param("api_key", "") or os.environ.get("ARK_API_KEY", "")
    base_url = param("base_url", "") or None
    cli = ArkClient(key, base_url=base_url or "https://ark.cn-beijing.volces.com/api/v3")

    model = param("model", SEED_AUDIO_MODELS[0])
    prompt = param("prompt", "")
    out_dir = os.path.expanduser(param("output_dir", "~/flowx-output"))
    prefix = _sanitize(param("filename_prefix", "seed-audio"))
    timeout = int(float(param("timeout", AUDIO_TIMEOUT_DEFAULT) or AUDIO_TIMEOUT_DEFAULT))

    t0 = time.time()
    try:
        payload = build_audio_payload(
            cli, model, prompt,
            images=split_list(param("images", "")),
            videos=split_list(param("videos", "")),
            audios=split_list(param("audios", "")),
            duration=_opt("duration"),
            watermark=_bool_opt("watermark"),
            output_format=_opt("output_format"),
        )
    except ArkError as e:
        print("[error] 提交前校验失败：%s" % e, file=sys.stderr, flush=True)
        sys.exit(1)

    print("[submit] model=%s content=%d 项 (%.1fs)" % (model, len(payload["content"]),
                                                     time.time() - t0), flush=True)
    try:
        resp = cli.audio_generate(payload, timeout=timeout)
    except ArkError as e:
        print("[error] %s" % e, file=sys.stderr, flush=True)
        sys.exit(1)

    request_id = resp.get("id") or ""
    content = resp.get("content") or {}
    urls = []
    for k in ("audios", "videos"):
        arr = content.get(k)
        if isinstance(arr, list):
            for it in arr:
                if isinstance(it, dict) and it.get("url"):
                    urls.append(it["url"])
    single = extract_task_outputs(resp)
    for k in ("audio_url", "video_url", "file_url"):
        if single.get(k) and single[k] not in urls:
            urls.append(single[k])

    if not urls:
        print("[error] 响应中未找到音频/视频 URL: %s" % str(resp)[:400],
              file=sys.stderr, flush=True)
        sys.exit(1)

    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    paths = []
    for i, url in enumerate(urls):
        out = os.path.join(out_dir, "%s_%s_%02d%s" % (prefix, stamp, i, _ext_of(url)))
        try:
            cli.download(url, out)
            paths.append(out)
            print("[done] %s" % out, flush=True)
        except Exception as e:  # noqa: BLE001
            print("[warn] 下载失败（URL 有时效，可重试）：%s" % e, flush=True)

    emit(request_id=request_id,
         file_paths=json.dumps(paths, ensure_ascii=False),
         file_path=(paths[0] if paths else ""),
         urls=json.dumps(urls, ensure_ascii=False),
         count=len(paths),
         model=resp.get("model") or model,
         elapsed_seconds=int(time.time() - t0))
    if not paths:
        sys.exit(1)


if __name__ == "__main__":
    main()

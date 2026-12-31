"""seedream-image-generate：火山方舟 Seedream 图片生成（同步接口）。

POST /images/generations → data[]（url 或 b64_json），节点立即落盘（URL 24h 有效）。
支持：文生图 / 单图生图 / 多图生图（≤10 或 ≤14 参考图）/ 透明底 RGBA（5.5·5.0）/
组图（仅 4.0，sequential_image_generation=auto）。

⚠️ 同步接口：执行被终止时无法取消云端计算（请求已在服务端跑），只会丢弃结果。
"""
import base64
import json
import os
import re
import sys
import time

from ark_api import (IMAGE_TIMEOUT_DEFAULT, SEEDREAM_MODELS, ArkClient, ArkError,
                     build_image_payload, extract_image_outputs, split_list)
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
    """三态：留空/占位符 → None（不传该参数）；true/false → bool。"""
    raw = (param(name, "") or "").strip()
    if raw == "" or _is_placeholder(raw):
        return None
    return raw.lower() in ("1", "true", "yes", "on")


def _sanitize(s):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s or "seedream")


def main():
    key = param("api_key", "") or os.environ.get("ARK_API_KEY", "")
    base_url = param("base_url", "") or None
    cli = ArkClient(key, base_url=base_url or "https://ark.cn-beijing.volces.com/api/v3")

    model = param("model", SEEDREAM_MODELS[0])
    prompt = param("prompt", "")
    images = split_list(param("images", ""))
    out_dir = os.path.expanduser(param("output_dir", "~/flowx-output"))
    prefix = _sanitize(param("filename_prefix", "seedream"))
    timeout = int(float(param("timeout", IMAGE_TIMEOUT_DEFAULT) or IMAGE_TIMEOUT_DEFAULT))
    response_format = _opt("response_format") or "url"

    t0 = time.time()
    try:
        payload = build_image_payload(
            cli, model, prompt, images=images,
            size=_opt("size"), output_format=_opt("output_format"),
            background=_opt("background"), watermark=_bool_opt("watermark"),
            optimize_mode=_opt("optimize_mode"),
            sequential=_bool_opt("sequential"),
            max_images=_opt("max_images"),
            response_format=response_format,
            safety_identifier=_opt("safety_identifier"),
        )
    except ArkError as e:
        print("[error] 提交前校验失败：%s" % e, file=sys.stderr, flush=True)
        sys.exit(1)

    try:
        resp = cli.image_generate(payload, timeout=timeout)
    except ArkError as e:
        print("[error] %s" % e, file=sys.stderr, flush=True)
        sys.exit(1)

    items = extract_image_outputs(resp)
    if not items:
        print("[error] 未返回图片数据: %s" % str(resp)[:300], file=sys.stderr, flush=True)
        sys.exit(1)

    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    paths, sizes, failed = [], [], []
    for i, it in enumerate(items):
        if it.get("error"):
            failed.append(str(it["error"])[:200])
            print("[warn] 第 %d 张生成失败：%s" % (i, it["error"]), flush=True)
            continue
        fmt = (it.get("output_format") or _opt("output_format") or "png").lower()
        ext = ".jpg" if fmt in ("jpeg", "jpg") else ".png"
        out = os.path.join(out_dir, "%s_%s_%02d%s" % (prefix, stamp, i, ext))
        try:
            if it.get("url"):
                cli.download(it["url"], out)
            elif it.get("b64_json"):
                with open(out, "wb") as f:
                    f.write(base64.b64decode(it["b64_json"]))
            else:
                failed.append("第 %d 张既无 url 也无 b64_json" % i)
                continue
        except Exception as e:  # noqa: BLE001
            failed.append("第 %d 张落盘失败：%s" % (i, e))
            print("[warn] %s" % failed[-1], flush=True)
            continue
        paths.append(out)
        sizes.append(it.get("size") or "")
        print("[done] %s (%s)" % (out, it.get("size") or "?"), flush=True)

    emit(file_paths=json.dumps(paths, ensure_ascii=False),
         file_path=(paths[0] if paths else ""),
         sizes=json.dumps(sizes, ensure_ascii=False),
         count=len(paths),
         failed=json.dumps(failed, ensure_ascii=False),
         model=resp.get("model") or model,
         elapsed_seconds=int(time.time() - t0))
    if not paths:
        sys.exit(1)


if __name__ == "__main__":
    main()

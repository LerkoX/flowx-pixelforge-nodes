"""seedream-image-layers：Seedream 图层拆分（layer_decomposition）。

把单张图拆成 1 张底图（z_index=0）+ 多个带透明通道的 PNG 图层（5.5 最多 99 层、
5.0 最多 16 层），并返回每层的 z_index / name / description / bounding_box
（5.5 可选富文本 OCR）。

典型用途：角色卡/电商图的分层素材、重新排版、单独调色。
⚠️ 任一图层生成失败则整体请求报错（不支持部分成功）。
"""
import base64
import json
import os
import re
import sys
import time

from ark_api import (IMAGE_TIMEOUT_DEFAULT, SEEDREAM_MODELS, ArkClient, ArkError,
                     build_image_payload, extract_image_outputs)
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
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s or "seedream-layers")


def main():
    key = param("api_key", "") or os.environ.get("ARK_API_KEY", "")
    base_url = param("base_url", "") or None
    cli = ArkClient(key, base_url=base_url or "https://ark.cn-beijing.volces.com/api/v3")

    model = param("model", SEEDREAM_MODELS[0])
    image = (param("image", "") or "").strip()
    prompt = param("prompt", "")
    out_dir = os.path.expanduser(param("output_dir", "~/flowx-output"))
    prefix = _sanitize(param("filename_prefix", "seedream-layers"))
    timeout = int(float(param("timeout", IMAGE_TIMEOUT_DEFAULT) or IMAGE_TIMEOUT_DEFAULT))

    if not image:
        print("[error] 图层拆分必须提供 image（单张待拆分图）", file=sys.stderr, flush=True)
        sys.exit(1)

    t0 = time.time()
    try:
        payload = build_image_payload(
            cli, model, prompt, images=[image],
            size=_opt("size"), output_format=_opt("output_format"),
            watermark=_bool_opt("watermark"),
            layer_decomposition=True,
            layer_max_images=_opt("layer_max_images"),
            text_recognition=_bool_opt("text_recognition"),
            response_format="url",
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
        print("[error] 未返回图层数据: %s" % str(resp)[:300], file=sys.stderr, flush=True)
        sys.exit(1)

    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base_path = ""
    layer_paths, layers = [], []
    for i, it in enumerate(items):
        z = it.get("z_index")
        is_base = (z == 0)
        fmt = (it.get("output_format") or _opt("output_format") or "png").lower()
        ext = ".png" if not is_base else (".jpg" if fmt in ("jpeg", "jpg") else ".png")
        tag = "base" if is_base else ("layer%02d" % (z if isinstance(z, int) else i))
        out = os.path.join(out_dir, "%s_%s_%s%s" % (prefix, stamp, tag, ext))
        try:
            if it.get("url"):
                cli.download(it["url"], out)
            elif it.get("b64_json"):
                with open(out, "wb") as f:
                    f.write(base64.b64decode(it["b64_json"]))
            else:
                print("[warn] 第 %d 项既无 url 也无 b64_json，跳过" % i, flush=True)
                continue
        except Exception as e:  # noqa: BLE001
            print("[warn] %s 落盘失败：%s" % (tag, e), flush=True)
            continue

        if is_base:
            base_path = out
        else:
            layer_paths.append(out)
        layers.append({
            "path": out,
            "z_index": z,
            "name": it.get("name"),
            "description": it.get("description"),
            "bounding_box": it.get("bounding_box"),
            "text_recognition": it.get("text_recognition"),
        })
        print("[done] %s (z_index=%s)" % (out, z), flush=True)

    emit(base_path=base_path,
         layer_paths=json.dumps(layer_paths, ensure_ascii=False),
         layers=json.dumps(layers, ensure_ascii=False),
         count=len(layer_paths),
         model=resp.get("model") or model,
         elapsed_seconds=int(time.time() - t0))
    if not base_path and not layer_paths:
        sys.exit(1)


if __name__ == "__main__":
    main()

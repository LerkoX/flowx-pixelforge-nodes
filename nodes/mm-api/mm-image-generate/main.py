"""mm-image-generate：MiniMax 云端文生图（H3-Image / image-01），落盘 PNG。"""
import json
import os
import re
import sys
import time

from flowx_client import emit, param
from minimax_api import MinimaxClient, MinimaxError


def sanitize(s):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s or "mm")


def download_all(cli, urls, out_dir, prefix):
    os.makedirs(out_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    paths = []
    for i, url in enumerate(urls):
        ext = ".png"
        p = os.path.join(out_dir, "%s_%s_%d%s" % (prefix, ts, i, ext))
        cli.download(url, p)
        paths.append(p)
    return paths


def main():
    key = param("api_key", "") or os.environ.get("MINIMAX_API_KEY", "")
    cli = MinimaxClient(key, region=param("region", "cn") or "cn")
    aspect_ratio = (param("aspect_ratio", "1:1") or "").strip()
    area = (param("area", "2K") or "").strip()
    size = (param("size", "") or "").strip()
    if aspect_ratio.lower() in ("auto", "(auto)", ""):
        aspect_ratio = aspect_ratio if aspect_ratio.lower() == "auto" else ""
    if area.lower() in ("(api 默认)", ""):
        area = ""
    try:
        urls = cli.image_generations(
            param("prompt", ""), model=param("model", "MiniMax-H3-Image"),
            aspect_ratio=aspect_ratio or None, area=area or None,
            size=size or None, n=int(param("n", 1) or 1),
            prompt_optimizer=(param("prompt_optimizer", "1") or "1") in ("1", "true", "True"))
    except MinimaxError as e:
        print("[error] %s" % e, file=sys.stderr)
        sys.exit(1)
    paths = download_all(cli, urls, os.path.expanduser(param("output_dir", "~/flowx-output")),
                         sanitize(param("filename_prefix", "mm-image")))
    print("[done] %d 张: %s" % (len(paths), paths), flush=True)
    emit(file_path=paths[0], file_paths=json.dumps(paths), count=len(paths))


if __name__ == "__main__":
    main()

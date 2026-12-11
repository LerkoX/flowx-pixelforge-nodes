"""mm-image-edit：H3-Image 参考图编辑（/v1/images/edits，<Picture N> 语法），落盘 PNG。"""
import json
import os
import re
import sys
import time

from flowx_client import emit, param
from minimax_api import MinimaxClient, MinimaxError


def split_list(s):
    s = (s or "").strip()
    if not s:
        return []
    if s.startswith("["):
        try:
            v = json.loads(s)
            return [str(x).strip() for x in v if str(x).strip()]
        except ValueError:
            pass
    return [x.strip() for x in re.split(r"[,\n]", s) if x.strip()]


def sanitize(s):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s or "mm")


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
        urls = cli.image_edits(
            param("prompt", ""), split_list(param("images", "")),
            aspect_ratio=aspect_ratio or None, area=area or None,
            size=size or None, n=int(param("n", 1) or 1))
    except MinimaxError as e:
        print("[error] %s" % e, file=sys.stderr)
        sys.exit(1)
    out_dir = os.path.expanduser(param("output_dir", "~/flowx-output"))
    os.makedirs(out_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    prefix = sanitize(param("filename_prefix", "mm-edit"))
    paths = []
    for i, url in enumerate(urls):
        p = os.path.join(out_dir, "%s_%s_%d.png" % (prefix, ts, i))
        cli.download(url, p)
        paths.append(p)
    print("[done] %d 张: %s" % (len(paths), paths), flush=True)
    emit(file_path=paths[0], file_paths=json.dumps(paths), count=len(paths))


if __name__ == "__main__":
    main()

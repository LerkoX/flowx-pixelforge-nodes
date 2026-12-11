"""mm-tts：MiniMax 云端 TTS（/v1/t2a_v2），hex 响应解码落盘。"""
import os
import re
import sys
import time

from flowx_client import emit, param
from minimax_api import MinimaxClient, MinimaxError


def sanitize(s):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s or "mm")


def main():
    key = param("api_key", "") or os.environ.get("MINIMAX_API_KEY", "")
    cli = MinimaxClient(key, region=param("region", "cn") or "cn")
    fmt = (param("format", "mp3") or "mp3").strip()
    emotion = (param("emotion", "") or "").strip()
    if emotion.lower() in ("(自动)", "none", ""):
        emotion = ""
    try:
        data = cli.tts(
            param("text", ""), voice_id=param("voice_id", "female-shaonv"),
            model=param("model", "speech-2.8-hd"),
            speed=float(param("speed", 1.0) or 1.0),
            vol=float(param("vol", 1.0) or 1.0),
            pitch=int(float(param("pitch", 0) or 0)),
            emotion=emotion or None, fmt=fmt,
            language_boost=(param("language_boost", "auto") or None),
            sample_rate=int(param("sample_rate", 32000) or 32000))
    except MinimaxError as e:
        print("[error] %s" % e, file=sys.stderr)
        sys.exit(1)
    out_dir = os.path.expanduser(param("output_dir", "~/flowx-output"))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "%s_%s.%s" % (
        sanitize(param("filename_prefix", "mm-tts")), time.strftime("%Y%m%d_%H%M%S"), fmt))
    with open(out_path, "wb") as f:
        f.write(data)
    print("[done] %s (%d bytes)" % (out_path, len(data)), flush=True)
    emit(file_path=out_path, size_bytes=len(data), format=fmt)


if __name__ == "__main__":
    main()

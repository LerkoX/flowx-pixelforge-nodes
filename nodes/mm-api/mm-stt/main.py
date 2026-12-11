"""mm-stt：MiniMax 云端 STT（/v1/speech_to_text）。json 文本直出；srt/vtt 落盘 + 全文输出。"""
import json
import os
import re
import sys
import time

from flowx_client import emit, param
from minimax_api import MinimaxClient, MinimaxError


def main():
    key = param("api_key", "") or os.environ.get("MINIMAX_API_KEY", "")
    cli = MinimaxClient(key, region=param("region", "cn") or "cn")
    fmt = (param("response_format", "json") or "json").strip()
    ts_level = (param("timestamp_level", "") or "").strip()
    language = (param("language", "") or "").strip()
    try:
        resp = cli.stt(param("audio_file", ""), model=param("model", "speech-02-stt"),
                       response_format=fmt, timestamp_level=ts_level or None,
                       language=language or None)
    except MinimaxError as e:
        print("[error] %s" % e, file=sys.stderr)
        sys.exit(1)

    text, segments_json, doc_path = "", "", ""
    if isinstance(resp, str):
        text = resp  # srt/vtt 纯文本文档
    else:
        text = resp.get("text", "")
        if "segments" in resp:
            segments_json = json.dumps(resp["segments"], ensure_ascii=False)
        if fmt == "verbose_json" and not segments_json:
            segments_json = json.dumps({k: resp[k] for k in resp if k not in ("text",)},
                                       ensure_ascii=False)
    if fmt in ("srt", "vtt") and text:
        out_dir = os.path.expanduser(param("output_dir", "~/flowx-output"))
        os.makedirs(out_dir, exist_ok=True)
        doc_path = os.path.join(out_dir, "mm-stt_%s.%s" % (time.strftime("%Y%m%d_%H%M%S"), fmt))
        with open(doc_path, "w", encoding="utf-8") as f:
            f.write(text)
        print("[done] %s" % doc_path, flush=True)
    if not text:
        print("[error] 未解析到识别文本: %s" % str(resp)[:300], file=sys.stderr)
        sys.exit(1)
    emit(text=text, doc_path=doc_path, segments_json=segments_json, format=fmt)


if __name__ == "__main__":
    main()

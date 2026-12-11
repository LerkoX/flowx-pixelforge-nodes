"""mm-file-upload：本地文件上传 MiniMax 云端 -> file_id（mm_file:// 引用）。"""
import os
import sys

from flowx_client import emit, param
from minimax_api import MinimaxClient, MinimaxError


def main():
    key = param("api_key", "") or os.environ.get("MINIMAX_API_KEY", "")
    cli = MinimaxClient(key, region=param("region", "cn") or "cn")
    try:
        file_id = cli.file_upload(param("file_path", ""),
                                  purpose=param("purpose", "file_input") or "file_input")
    except MinimaxError as e:
        print("[error] %s" % e, file=sys.stderr)
        sys.exit(1)
    print("[done] file_id=%s" % file_id, flush=True)
    emit(file_id=str(file_id), mm_ref="mm_file://%s" % file_id)


if __name__ == "__main__":
    main()

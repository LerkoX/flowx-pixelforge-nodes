"""mm-account：MiniMax 云端余额/配额查询（调试鉴权/计费）。"""
import json
import os
import sys

from flowx_client import emit, param
from minimax_api import MinimaxClient, MinimaxError


def main():
    key = param("api_key", "") or os.environ.get("MINIMAX_API_KEY", "")
    cli = MinimaxClient(key, region=param("region", "cn") or "cn")
    balance, quota = {}, {}
    try:
        balance = cli.balance() or {}
    except MinimaxError as e:
        print("[warn] balance 查询失败: %s" % e, flush=True)
    try:
        quota = cli.quota() or {}
    except MinimaxError as e:
        print("[warn] quota 查询失败: %s" % e, flush=True)
    if not balance and not quota:
        print("[error] 余额与配额均查询失败，请检查 api_key/region", file=sys.stderr)
        sys.exit(1)
    print("[done] balance=%s" % json.dumps(balance, ensure_ascii=False)[:300], flush=True)
    emit(balance_json=json.dumps(balance, ensure_ascii=False),
         quota_json=json.dumps(quota, ensure_ascii=False))


if __name__ == "__main__":
    main()

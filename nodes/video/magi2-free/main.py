"""magi2-free：释放 MAGI-2 sidecar 显存（POST /free）。"""
import json

from flowx_client import emit, ensure_plugin, param, submit_job, token, wait_job


def main():
    url = param("service_url").rstrip("/")
    tok = token()
    ensure_plugin(url, "magi2.free", tok=tok)
    inputs = {}
    port = param("port", 0, int)
    if port:
        inputs["port"] = port
    jid = submit_job(url, {"name": "magi2.free", "inputs": inputs}, tok)
    result = wait_job(url, jid, tok,
                      timeout=param("job_timeout", 300, int),
                      poll=param("poll_interval", 5, int))
    freed = result["outputs"]["freed"].get("value") or ""
    info = {}
    try:
        info = json.loads(freed)
    except ValueError:
        pass
    print(f"[magi2-free] {info}", flush=True)
    emit(freed=freed)


if __name__ == "__main__":
    main()

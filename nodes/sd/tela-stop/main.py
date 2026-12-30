"""tela-stop：停止 tela serve sidecar 进程并清理状态（治理）。"""
import json

from flowx_client import emit, ensure_plugin, param, submit_job, token, wait_job


def main():
    url = param("service_url").rstrip("/")
    tok = token()

    ensure_plugin(url, "tela.stop", tok=tok)

    inputs = {}
    port = param("port", 0, int)
    if port:
        inputs["port"] = port
    jid = submit_job(url, {"name": "tela.stop", "inputs": inputs}, tok)
    result = wait_job(url, jid, tok,
                      timeout=param("job_timeout", 300, int),
                      poll=param("poll_interval", 5, int))
    stopped = result["outputs"]["stopped"].get("value") or ""
    info = {}
    try:
        info = json.loads(stopped)
    except ValueError:
        pass
    print(f"[tela-stop] {info}", flush=True)
    emit(stopped=stopped)


if __name__ == "__main__":
    main()

"""tela-free：释放 tela serve 显存（POST /free，~12.7GiB 可秒级回收）。"""
import json

from flowx_client import emit, ensure_plugin, param, submit_job, token, wait_job


def main():
    url = param("service_url").rstrip("/")
    tok = token()

    ensure_plugin(url, "tela.free", tok=tok)

    inputs = {}
    port = param("port", 0, int)
    if port:
        inputs["port"] = port
    jid = submit_job(url, {"name": "tela.free", "inputs": inputs}, tok)
    result = wait_job(url, jid, tok,
                      timeout=param("job_timeout", 300, int),
                      poll=param("poll_interval", 5, int))
    freed = result["outputs"]["freed"].get("value") or ""
    info = {}
    try:
        info = json.loads(freed)
    except ValueError:
        pass
    print(f"[tela-free] {info}", flush=True)
    emit(freed=freed)


if __name__ == "__main__":
    main()

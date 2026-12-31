"""magi2-load：启动/复用 MAGI-2 sidecar（tela 同款模式）。"""
import json
import time

from flowx_client import emit, ensure_plugin, param, submit_job, token, wait_job


def main():
    url = param("service_url").rstrip("/")
    tok = token()
    ensure_plugin(url, "magi2.load", tok=tok)
    inputs = {}
    for key in ("model", "text_encoder", "video_decoder", "audio_decoder",
                "vae", "tokenizer", "models_dir"):
        v = param(key, "")
        if str(v).strip():
            inputs[key] = v
    inputs["port"] = param("port", 8766, int)
    inputs["load_timeout"] = param("load_timeout", 300, int)
    print(f"[magi2-load] model={inputs.get('model')} port={inputs['port']}", flush=True)
    t0 = time.time()
    jid = submit_job(url, {"name": "magi2.load", "inputs": inputs}, tok)
    result = wait_job(url, jid, tok,
                      timeout=param("job_timeout", 600, int),
                      poll=param("poll_interval", 5, int))
    server = result["outputs"]["server"].get("value") or ""
    info = {}
    try:
        info = json.loads(server)
    except ValueError:
        pass
    print(f"[magi2-load] done in {time.time()-t0:.1f}s: {info}", flush=True)
    emit(server=server)


if __name__ == "__main__":
    main()

"""h3img-pipe：H3-Image 管道组装（组件 → MiniMaxH3ImageModularPipeline）"""
import time

from flowx_client import (emit, emit_preview, ensure_plugin, host_base, param,
                          ref, submit_job, wait_job, token)



def main():
    url = param("service_url").rstrip("/")
    pbase = host_base(url)
    tok = token()

    ensure_plugin(url, "minimax.h3img.pipe", tok=tok)

    inputs = {
        "transformer": ref(param("transformer", "")),
        "text_encoder": ref(param("text_encoder", "")),
        "vae": ref(param("vae", "")),
    }

    t0 = time.time()
    jid = submit_job(url, {"name": "minimax.h3img.pipe", "inputs": inputs}, tok)
    emit_preview(f"{pbase}/preview/{jid}", 0.0, tok, base=pbase, job_id=jid)
    print(f"[h3img-pipe] job={jid} inputs={inputs}", flush=True)
    result = wait_job(url, jid, tok,
                      timeout=param("job_timeout", 3600, int),
                      poll=param("poll_interval", 5, int))
    out = {k: m.get("id", m.get("value"))
           for k, m in result.get("outputs", {}).items()}
    print(f"[h3img-pipe] -> {out} ({time.time()-t0:.1f}s)", flush=True)
    emit(model=out['model'])


if __name__ == "__main__":
    main()

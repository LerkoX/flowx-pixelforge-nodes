"""h3img-transformer-load：H3-Image transformer 组件加载（33.1B int8 逐层 offload）"""
import time

from flowx_client import (emit, emit_preview, ensure_plugin, host_base, param,
                          submit_job, wait_job, token)



def main():
    url = param("service_url").rstrip("/")
    pbase = host_base(url)
    tok = token()

    ensure_plugin(url, "minimax.h3img.transformer_load", tok=tok)

    inputs = {
        "transformer": param("transformer", "minimax_h3_image_pruned_int8_convrot.safetensors"),
        "offload": param("offload", "sequential"),
    }

    t0 = time.time()
    jid = submit_job(url, {"name": "minimax.h3img.transformer_load", "inputs": inputs}, tok)
    emit_preview(f"{pbase}/preview/{jid}", 0.0, tok, base=pbase, job_id=jid)
    print(f"[h3img-transformer-load] job={jid} inputs={inputs}", flush=True)
    result = wait_job(url, jid, tok,
                      timeout=param("job_timeout", 3600, int),
                      poll=param("poll_interval", 5, int))
    out = {k: m.get("id", m.get("value"))
           for k, m in result.get("outputs", {}).items()}
    print(f"[h3img-transformer-load] -> {out} ({time.time()-t0:.1f}s)", flush=True)
    emit(transformer=out['transformer'])


if __name__ == "__main__":
    main()

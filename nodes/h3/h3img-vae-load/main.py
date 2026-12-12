"""h3img-vae-load：H3-Image 图像 VAE 加载（fp16 单文件，常驻上卡）"""
import time

from flowx_client import (emit, emit_preview, ensure_plugin, host_base, param,
                          submit_job, wait_job, token)



def main():
    url = param("service_url").rstrip("/")
    pbase = host_base(url)
    tok = token()

    ensure_plugin(url, "minimax.h3img.vae_load", tok=tok)

    inputs = {
        "vae": param("vae", "minimax_h3_image_vae_fp16.safetensors"),
    }

    t0 = time.time()
    jid = submit_job(url, {"name": "minimax.h3img.vae_load", "inputs": inputs}, tok)
    emit_preview(f"{pbase}/preview/{jid}", 0.0, tok, base=pbase, job_id=jid)
    print(f"[h3img-vae-load] job={jid} inputs={inputs}", flush=True)
    result = wait_job(url, jid, tok,
                      timeout=param("job_timeout", 3600, int),
                      poll=param("poll_interval", 5, int))
    out = {k: m.get("id", m.get("value"))
           for k, m in result.get("outputs", {}).items()}
    print(f"[h3img-vae-load] -> {out} ({time.time()-t0:.1f}s)", flush=True)
    emit(vae=out['vae'])


if __name__ == "__main__":
    main()

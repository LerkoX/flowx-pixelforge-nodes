"""moss-image-pipe：MOSS-Image 管道组装（分离式装配最后一步）。

自包含节点：服务端算子 moss_image.pipe 由 server_op.py 自注册（ensure_plugin）。

把 moss-image-transformer-load / moss-image-te-load / moss-image-vae-load 的
组件装成 MOSSImagePipeline（模型仓库自带 custom pipeline）。lora 参数可挂
MOSS-Image-Edit LoRA（merge 进 transformer 权重）——挂后 gen 给 image 走
指令编辑；不挂则 gen 给 image 走 i2i。
"""
import time

from flowx_client import (emit, emit_preview, ensure_plugin, host_base, param,
                          ref, submit_job, wait_job, token)


def main():
    url = param("service_url").rstrip("/")
    pbase = host_base(url)
    tok = token()

    ensure_plugin(url, "moss_image.pipe", tok=tok)

    tr = param("transformer", "")
    te = param("text_encoder", "")
    va = param("vae", "")
    if not (tr and te and va):
        raise RuntimeError(
            "moss-image-pipe: transformer / text_encoder / vae 三个组件必填")

    inputs = {
        "transformer": ref(tr),
        "text_encoder": ref(te),
        "vae": ref(va),
        "model": param("model", "MOSS-Image-SFT"),
        "lora": param("lora", ""),
        "lora_scale": param("lora_scale", 1.0, float),
    }

    t0 = time.time()
    jid = submit_job(url, {"name": "moss_image.pipe", "inputs": inputs}, tok)
    emit_preview(f"{pbase}/preview/{jid}", 0.0, tok, base=pbase, job_id=jid)
    print(f"[moss-image-pipe] job={jid} lora={inputs['lora'] or 'none'}",
          flush=True)
    result = wait_job(url, jid, tok,
                      timeout=param("job_timeout", 3600, int),
                      poll=param("poll_interval", 5, int))
    out = {k: m.get("id", m.get("value"))
           for k, m in result.get("outputs", {}).items()}
    print(f"[moss-image-pipe] -> model={out['model']} ({time.time()-t0:.1f}s)",
          flush=True)
    emit(model=out['model'])


if __name__ == "__main__":
    main()

"""moss-image-gen：MOSS-Image 生成（T2I / i2i / edit 一体）。

自包含节点：服务端算子 moss_image.gen 由 server_op.py 自注册（ensure_plugin）。

不给 image → T2I（prompt 支持自然语言 / tag / JSON Layout）；
给 image → pipe 挂了 edit LoRA 时走指令编辑，否则走 i2i（strength 控重绘强度）。
分钟级任务，走异步 POST /jobs + 轮询。
"""
import time

from flowx_client import (emit, emit_preview, ensure_plugin, host_base, param,
                          ref, submit_job, wait_job, token)


def main():
    url = param("service_url").rstrip("/")
    pbase = host_base(url)
    tok = token()

    ensure_plugin(url, "moss_image.gen", tok=tok)

    model_id = param("model", "")
    if not model_id:
        raise RuntimeError(
            "moss-image-gen: model 必填（接 moss-image-pipe 的 model 输出）")

    inputs = {
        "model": ref(model_id),
        "prompt": param("prompt", ""),
        "negative_prompt": param("negative_prompt", ""),
        "mode": param("mode", "auto"),
        "steps": param("steps", 0, int),
        "guidance_scale": param("guidance_scale", 0.0, float),
        "width": param("width", 0, int),
        "height": param("height", 0, int),
        "seed": param("seed", -1, int),
        "num_images": param("num_images", 1, int),
        "max_sequence_length": param("max_sequence_length", 4096, int),
        "uncond_skip_layers": param("uncond_skip_layers", "22"),
        "slg_layers": param("slg_layers", ""),
        "slg_scale": param("slg_scale", 0.0, float),
        "ref_max_edge": param("ref_max_edge", 512, int),
        "ref_pixels": param("ref_pixels", 0, int),
    }

    image_id = param("image", "")
    if image_id:
        inputs["image"] = ref(image_id)
        inputs["strength"] = param("strength", -1.0, float)

    t0 = time.time()
    jid = submit_job(url, {"name": "moss_image.gen", "inputs": inputs}, tok)
    emit_preview(f"{pbase}/preview/{jid}", 0.0, tok, base=pbase, job_id=jid)
    print(f"[moss-image-gen] job={jid} mode={inputs['mode']} "
          f"{inputs['width']}x{inputs['height']} steps={inputs['steps']} "
          f"cfg={inputs['guidance_scale']} seed={inputs['seed']}", flush=True)
    result = wait_job(url, jid, tok,
                      timeout=param("job_timeout", 3600, int),
                      poll=param("poll_interval", 5, int))
    out = {k: m.get("id", m.get("value"))
           for k, m in result.get("outputs", {}).items()}
    print(f"[moss-image-gen] -> image={out['image']} seed={out['seed']} "
          f"({time.time()-t0:.1f}s)", flush=True)
    emit(image=out["image"], seed=out["seed"])


if __name__ == "__main__":
    main()

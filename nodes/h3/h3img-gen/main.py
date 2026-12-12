"""h3img-gen：MiniMax-H3-Image 生成（T2I / 多图编辑，6 步 PDD 蒸馏）。"""
import time

from flowx_client import (emit, emit_preview, ensure_plugin, host_base, param,
                          ref, submit_job, wait_job, token)



def main():
    url = param("service_url").rstrip("/")
    pbase = host_base(url)
    tok = token()

    ensure_plugin(url, "minimax.h3img.gen", tok=tok)

    model_id = param("model", "")
    if not model_id:
        raise RuntimeError("h3img-gen: model 必填（接 h3img-pipe 的 model 输出）")

    inputs = {
        "model": ref(model_id),
        "prompt": param("prompt", ""),
        "width": param("width", 2048, int),
        "height": param("height", 2048, int),
        "seed": param("seed", -1, int),
        "min_generation_area": param("min_generation_area", 0, int),
    }
    image_id = param("image", "")
    if image_id:
        inputs["image"] = ref(image_id)
    images_json = param("images", "")
    if images_json:
        inputs["images"] = images_json

    t0 = time.time()
    jid = submit_job(url, {"name": "minimax.h3img.gen", "inputs": inputs}, tok)
    emit_preview(f"{pbase}/preview/{jid}", 0.0, tok, base=pbase, job_id=jid)
    print(f"[h3img-gen] job={jid} {inputs['width']}x{inputs['height']} "
          f"refs={'1+json' if image_id and images_json else '1' if image_id else 'json' if images_json else '0'} "
          f"seed={inputs['seed']}", flush=True)
    result = wait_job(url, jid, tok,
                      timeout=param("job_timeout", 3600, int),
                      poll=param("poll_interval", 5, int))
    out = {k: m.get("id", m.get("value"))
           for k, m in result.get("outputs", {}).items()}
    print(f"[h3img-gen] -> image={out['image']} seed={out['seed']} "
          f"({time.time()-t0:.1f}s)", flush=True)
    emit(image=out["image"], seed=out["seed"])


if __name__ == "__main__":
    main()

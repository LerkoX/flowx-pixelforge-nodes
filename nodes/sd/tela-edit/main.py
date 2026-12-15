"""tela-edit：tela 局部重绘 / 修脸（canvas + mask，v0.5.21 /v1 接口）。

算子 tela.edit：video 底片走 /v1/videos（异步 + progress），image 底片走
/v1/images/edits（同步）。遮罩白=重绘 / 黑=锁定；facefix=1 走内置裁脸放大
重绘贴回。本节点透传参数并把对象引用转成服务端对象引用。
"""
import time

from flowx_client import (emit, ensure_plugin, param, ref, submit_job, token,
                          wait_job)


def _opt(p):
    v = param(p, "")
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    return v


def main():
    url = param("service_url").rstrip("/")
    tok = token()
    ensure_plugin(url, "tela.edit", tok=tok)

    inputs = {
        "prompt": param("prompt", ""),
        "prompt_neg": param("prompt_neg", ""),
        "denoise": param("denoise", 1.0, float),
        "size": param("size", ""),
        "frames": param("frames", 0, int),
        "seed": param("seed", -1, int),
        "facefix": param("facefix", 0, int),
        "mask_invert": param("mask_invert", 0, int),
        "mask_grow": param("mask_grow", 0, int),
        "mask_feather": param("mask_feather", 0, int),
        "cfg": param("cfg", 1.0, float),
        "ref_mp": param("ref_mp", 0.92, float),
        "crf": param("crf", 16, int),
        "render_timeout": param("render_timeout", 3600, int),
    }
    for key in ("video", "image", "mask_video", "mask_image", "ref_image"):
        v = _opt(key)
        if v is not None:
            inputs[key] = ref(v)
    for key, cast in (("diff_diffusion", str), ("audio_mode", str),
                      ("sampler", str), ("steps", int), ("shift", str),
                      ("refmod", str), ("upscaler", str),
                      ("extra_options", str)):
        v = _opt(key)
        if v is not None:
            inputs[key] = cast(v)

    print(f"[tela-edit] canvas={'video' if 'video' in inputs else ('image' if 'image' in inputs else 'NONE')} "
          f"mask={'Y' if ('mask_video' in inputs or 'mask_image' in inputs) else 'N'} "
          f"denoise={inputs['denoise']} facefix={inputs['facefix']} "
          f"seed={inputs['seed']} size={inputs['size'] or '自动'}", flush=True)
    t0 = time.time()
    jid = submit_job(url, {"name": "tela.edit", "inputs": inputs}, tok)
    result = wait_job(url, jid, tok,
                      timeout=param("job_timeout", 4200, int),
                      poll=param("poll_interval", 5, int))
    outs = result["outputs"]

    def _oid(name):
        return (outs.get(name) or {}).get("id")

    video_id = _oid("video")
    image_id = _oid("image")
    frames = (outs.get("frames") or {}).get("value")
    w = (outs.get("width") or {}).get("value")
    h = (outs.get("height") or {}).get("value")
    seed = (outs.get("seed") or {}).get("value")
    wall_s = (outs.get("wall_s") or {}).get("value")
    print(f"[tela-edit] done in {time.time()-t0:.1f}s (tela wall={wall_s}s) "
          f"-> video={video_id} image={image_id} frames={frames} {w}x{h} "
          f"seed={seed}", flush=True)
    emit(video=video_id, image=image_id, frames=frames, width=w, height=h,
         seed=seed, wall_s=wall_s)


if __name__ == "__main__":
    main()

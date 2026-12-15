"""tela-upscale：tela standalone 超分（RelayVSR / SeedVR2，2D/3D）。

算子 tela.upscale 走 /v1/videos 或 /v1/images/generations（standalone：
无 prompt/checkpoint，refs 传待超分媒体路径）。本节点透传参数并把对象
引用转成服务端对象引用。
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
    ensure_plugin(url, "tela.upscale", tok=tok)

    inputs = {
        "upscaler": param("upscaler", "relayvsr:x2"),
        "crf": param("crf", 16, int),
        "render_timeout": param("render_timeout", 1800, int),
    }
    for key in ("video", "image"):
        v = _opt(key)
        if v is not None:
            inputs[key] = ref(v)
    v = _opt("extra_options")
    if v is not None:
        inputs["extra_options"] = str(v)
    print(f"[tela-upscale] upscaler={inputs['upscaler']} "
          f"input={'video' if 'video' in inputs else ('image' if 'image' in inputs else 'NONE')}",
          flush=True)
    t0 = time.time()
    jid = submit_job(url, {"name": "tela.upscale", "inputs": inputs}, tok)
    result = wait_job(url, jid, tok,
                      timeout=param("job_timeout", 1800, int),
                      poll=param("poll_interval", 5, int))
    outs = result["outputs"]

    def _oid(name):
        return (outs.get(name) or {}).get("id")

    video_id = _oid("video")
    image_id = _oid("image")
    frames = (outs.get("frames") or {}).get("value")
    w = (outs.get("width") or {}).get("value")
    h = (outs.get("height") or {}).get("value")
    wall_s = (outs.get("wall_s") or {}).get("value")
    print(f"[tela-upscale] done in {time.time()-t0:.1f}s (tela wall={wall_s}s)"
          f" -> video={video_id} image={image_id} frames={frames} {w}x{h}",
          flush=True)
    emit(video=video_id, image=image_id, frames=frames, width=w, height=h,
         wall_s=wall_s)


if __name__ == "__main__":
    main()

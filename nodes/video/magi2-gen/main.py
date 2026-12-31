"""magi2-gen：MAGI-2 生成（T2V / I2V / R2V）。"""
import json
import time

from flowx_client import (emit, ensure_plugin, param, ref, submit_job, token,
                          wait_job)


def _opt(name, default=""):
    v = param(name, default)
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    return v


def main():
    url = param("service_url").rstrip("/")
    tok = token()
    ensure_plugin(url, "magi2.gen", tok=tok)

    inputs = {
        "prompt": param("prompt", ""),
        "resolution": param("resolution", "352p"),
        "aspect_ratio": param("aspect_ratio", "16:9"),
        "width": param("width", 0, int),
        "height": param("height", 0, int),
        "fps": param("fps", 12.5, float),
        "seconds": param("seconds", 5.0, float),
        "steps": param("steps", 16, int),
        "seed": param("seed", -1, int),
        "top_k": param("top_k", 8, int),
        "cache_mode": param("cache_mode", "Off (Exact)"),
        "sampler": param("sampler", "euler"),
        "scheduler": param("scheduler", "magi2_shifted"),
        "video_shift": param("video_shift", 7.0, float),
        "audio_shift": param("audio_shift", 3.0, float),
        "vram_preset": param("vram_preset", "Auto (Detect GPU)"),
        "vram_cache_gb": param("vram_cache_gb", 0.0, float),
        "ram_cache_gb": param("ram_cache_gb", 0.0, float),
        "experts_per_batch": param("experts_per_batch", 64, int),
        "token_chunk": param("token_chunk", 1024, int),
        "tile_size": param("tile_size", -1, int),
        "attention_backend": param("attention_backend", "Default"),
        "render_timeout": param("render_timeout", 3600, int),
    }
    port = param("port", 0, int)
    if port:
        inputs["port"] = port
    for key in ("image", "reference_video", "reference_audio"):
        v = _opt(key)
        if v is not None:
            inputs[key] = ref(v)
    for key in ("reference_images",):
        v = _opt(key)
        if v is not None:
            inputs[key] = str(v)
    print(f"[magi2-gen] {inputs['resolution']} {inputs['width']}x{inputs['height']} "
          f"{inputs['fps']}fps {inputs['seconds']}s steps={inputs['steps']} "
          f"seed={inputs['seed']} image={'Y' if 'image' in inputs else 'N'} "
          f"ref_imgs={'Y' if 'reference_images' in inputs else 'N'} "
          f"ref_video={'Y' if 'reference_video' in inputs else 'N'} "
          f"ref_audio={'Y' if 'reference_audio' in inputs else 'N'}", flush=True)
    t0 = time.time()
    jid = submit_job(url, {"name": "magi2.gen", "inputs": inputs}, tok)
    print(f"[magi2-gen] job={jid} submitted", flush=True)
    result = wait_job(url, jid, tok,
                      timeout=param("job_timeout", 4200, int),
                      poll=param("poll_interval", 5, int))
    outs = result["outputs"]

    def _oid(name):
        return (outs.get(name) or {}).get("id")

    video_id = _oid("video")
    frames = (outs.get("frames") or {}).get("value")
    w = (outs.get("width") or {}).get("value")
    h = (outs.get("height") or {}).get("value")
    seed = (outs.get("seed") or {}).get("value")
    wall_s = (outs.get("wall_s") or {}).get("value")
    print(f"[magi2-gen] done in {time.time()-t0:.1f}s (magi2 wall={wall_s}s) "
          f"-> video={video_id} frames={frames} {w}x{h} seed={seed}", flush=True)
    emit(frames=frames, width=w, height=h, seed=seed, wall_s=wall_s,
         video=video_id)


if __name__ == "__main__":
    main()

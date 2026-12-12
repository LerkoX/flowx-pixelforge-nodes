"""tela-gen：tela render 渲染节点（参考图/驱动视频/音频 → mp4/png）。

算子 tela.gen 在服务端做对象→文件物化、POST /render、产物入库；本节点透传
参数并把媒体引用（image/guide/audio 对象 id）转成服务端对象引用。
可选输入有值才放进 inputs（服务端未提供的 input 落到算子 Python 默认值）。
"""
import time

from flowx_client import (emit, ensure_plugin, param, ref, submit_job, token,
                          wait_job)


def _opt(p):
    """可选参数：空串/None → 不传（算子落默认值）。"""
    v = param(p, "")
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    return v


def main():
    url = param("service_url").rstrip("/")
    tok = token()

    ensure_plugin(url, "tela.gen", tok=tok)

    inputs = {
        "prompt": param("prompt", ""),
        "prompt_neg": param("prompt_neg", ""),
        "size": param("size", "0.92mp"),
        "frames": param("frames", 0, int),
        "seed": param("seed", -1, int),
        "cfg": param("cfg", 1.0, float),
        "ref_mp": param("ref_mp", 0.92, float),
        "crf": param("crf", 16, int),
        "render_timeout": param("render_timeout", 3600, int),
    }
    for key in ("image", "guide", "audio"):  # 对象引用：有值才传
        v = _opt(key)
        if v is not None:
            inputs[key] = ref(v)
    for key, cast in (("image_refs", str), ("sampler", str), ("steps", int),
                      ("shift", str), ("audio_mode", str),
                      ("window_frames", int), ("window_overlap", int),
                      ("window_blend", str), ("extra_options", str)):
        v = _opt(key)
        if v is not None:
            inputs[key] = cast(v)

    print(f"[tela-gen] frames={inputs['frames']} size={inputs['size']} "
          f"seed={inputs['seed']} sampler={inputs.get('sampler', '(lcm)')} "
          f"refs: image={'Y' if 'image' in inputs else 'N'} "
          f"guide={'Y' if 'guide' in inputs else 'N'} "
          f"audio={'Y' if 'audio' in inputs else 'N'}", flush=True)
    # ⚠ 2026-12-12 实证（exec 2355 噪音事件）：tela 无条件音频生成全坏
    # （0.4.11~0.5.19 全版本复现，产出高频嘶声），有参考音轨才正常。
    _am = str(inputs.get("audio_mode", "") or "").strip()
    _eff_gen = (_am == "generate") or (not _am and "audio" not in inputs)
    if _eff_gen and "audio" not in inputs and "guide" not in inputs:
        print("[tela-gen] ⚠ audio=generate 且无音频参考：tela 无条件音频生"
              "成会产出嘶声噪声（上游引擎限制）。建议 audio_mode=forced 给音"
              "频参考 / none 后期配音 / 改用 minimax-h3 节点栈", flush=True)

    t0 = time.time()
    jid = submit_job(url, {"name": "tela.gen", "inputs": inputs}, tok)
    print(f"[tela-gen] job={jid} submitted", flush=True)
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
    print(f"[tela-gen] done in {time.time()-t0:.1f}s (tela wall={wall_s}s) "
          f"-> video={video_id} image={image_id} frames={frames} "
          f"{w}x{h} seed={seed}", flush=True)
    # 媒体预览由 emit() 自动上报（探测制，None 安全，无需手写）
    emit(image=image_id, frames=frames, width=w, height=h, seed=seed,
         wall_s=wall_s, video=video_id)


if __name__ == "__main__":
    main()

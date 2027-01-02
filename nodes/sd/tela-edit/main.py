"""tela-edit：tela 局部重绘 / 修脸（canvas + mask，v0.5.21 /v1 接口）。

算子 tela.edit：video 底片走 /v1/videos（异步 + progress），image 底片走
/v1/images/edits（同步）。遮罩白=重绘 / 黑=锁定；facefix=1 走内置裁脸放大
重绘贴回。本节点透传参数并把对象引用转成服务端对象引用。

**1.1.0 起只做「提交 + 轮询 + 取结果」**：提示词/规格/采样/遮罩参数/参考
全部由上游编排节点提供（tela-prompt / tela-size / tela-sampling /
tela-edit-mask / tela-edit-refs / tela-upscale），核心参数不再内置默认值。
"""
import time

from flowx_client import (emit, ensure_plugin, param, ref, submit_job, token,
                          wait_job)


def _opt(p):
    v = param(p, "")
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    return v


def _require(name, source, cast=str):
    """必填参数：1.1.0 起不再内置默认值，缺失即点名该接哪个编排节点。"""
    v = param(name, "")
    if v is None or (isinstance(v, str) and not v.strip()):
        raise SystemExit(
            "[error] tela-edit: 缺少参数 %s —— 请接 %s 节点（1.1.0 起不再内置默认值）"
            % (name, source))
    try:
        return cast(v)
    except (TypeError, ValueError):
        raise SystemExit("[error] tela-edit: 参数 %s=%r 类型不合法（应为 %s）"
                         % (name, v, cast.__name__))


def main():
    url = _require("service_url", "参数层（推理服务地址）").rstrip("/")
    tok = token()
    ensure_plugin(url, "tela.edit", tok=tok)

    inputs = {
        "prompt": _require("prompt", "tela-prompt"),
        "denoise": _require("denoise", "tela-edit-mask", float),
        "size": _require("size", "tela-size"),
        "frames": _require("frames", "tela-size", int),
        "seed": _require("seed", "tela-sampling", int),
        "sampler": _require("sampler", "tela-sampling"),
        "steps": _require("steps", "tela-sampling", int),
        "cfg": _require("cfg", "tela-sampling", float),
        "crf": _require("crf", "tela-sampling", int),
        "facefix": _require("facefix", "tela-edit-mask", int),
        "mask_invert": _require("mask_invert", "tela-edit-mask", int),
        "mask_grow": _require("mask_grow", "tela-edit-mask", int),
        "mask_feather": _require("mask_feather", "tela-edit-mask", int),
        "diff_diffusion": _require("diff_diffusion", "tela-edit-mask", str),
        "ref_mp": _require("ref_mp", "tela-edit-refs", float),
        "render_timeout": param("render_timeout", 3600, int),
    }
    _neg = _opt("prompt_neg")
    if _neg is not None:
        inputs["prompt_neg"] = _neg
    for key in ("video", "image", "mask_video", "mask_image", "ref_image"):
        v = _opt(key)
        if v is not None:
            inputs[key] = ref(v)
    for key, cast in (("audio_mode", str), ("shift", str),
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

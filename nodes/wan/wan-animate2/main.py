"""wan-animate2：Wan-Animate-2 角色动画/替换（**不需要 face_video**）。

与 v1 的差别：v1 要 pose_video + face_video 两个预处理产物；Animate-2 只要
**角色图 + 动作视频（骨架）**，链路短一半。

推荐编排（真机教训：RGB 直接喂是「软条件」，画面会跳）：
  load-video ──→ video-control-preprocess(mode=pose) ──→ wan-animate2
  load-image(角色图) ────────────────────────────────┘
"""
import time

from flowx_client import (emit, emit_preview, ensure_plugin, host_base, param,
                          ref, submit_job, wait_job, token)


def _require(name, source, cast=str):
    """必填参数：1.1.0 起不再内置默认值，缺失即点名该接哪个编排节点。"""
    v = param(name, "")
    if v is None or (isinstance(v, str) and not v.strip()):
        raise SystemExit(
            "[error] wan-animate2: 缺少参数 %s —— 请接 %s 节点（1.1.0 起不再内置默认值）"
            % (name, source))
    try:
        return cast(v)
    except (TypeError, ValueError):
        raise SystemExit("[error] wan-animate2: 参数 %s=%r 类型不合法（应为 %s）"
                         % (name, v, cast.__name__))


def _opt(name):
    v = param(name, "")
    v = (v or "").strip() if isinstance(v, str) else v
    return v or None


def main():
    url = _require("service_url", "参数层（推理服务地址）").rstrip("/")
    pbase = host_base(url)
    tok = token()
    # F1 设计：返回实际算子名（<基名>@<内容hash>）——必须用它提交 job，
    # 否则裸名会被服务端解析到旧版本注册（2026-11-17 latent_inpaint 丢失
    # 根因：裸名解析到 9a21bcec 旧版，新参数被当未声明丢弃）
    actual_op = ensure_plugin(url, "wan.animate2", tok=tok)

    model_id = param("model", "")
    image_id = param("image", "")
    pose_id = param("pose_video", "")
    # **model 可省略（2026-11-16 简化流水线）**：独立装配模式下算子内部
    # 自己 from_pretrained 全套组件，不再需要上游 wan-pipe。留空即走独立装配，
    # 让整条链缩成 LoadVideo→Pose→Mask→Animate→Save 五个节点。
    # 仍兼容旧图：给了 model 就透传（服务端 WAN_STANDALONE=0 时才会真正用到）。
    if not image_id:
        raise RuntimeError("wan-animate2: image（角色参考图）必填")
    if not pose_id:
        raise RuntimeError(
            "wan-animate2: pose_video 必填（建议 video-control-preprocess mode=pose）")

    # replace 模式（人物替换）：给 background_video + mask_video 即启用，
    # 保留原视频背景只换人（bg×(1-mask) 抹除在服务端算子里做）
    bg_id = param("background_video", "")
    mask_id = param("mask_video", "")
    inputs = {
        "image": ref(image_id),
        "pose_video": ref(pose_id),
        "mode": _require("mode", "wan-animate2-mode", str),
        "inpaint_fill": _require("inpaint_fill", "wan-animate2-inpaint", str),
        "inpaint_erode": _require("inpaint_erode", "wan-animate2-inpaint", int),
        "inpaint_expand": _require("inpaint_expand", "wan-animate2-inpaint", int),
        "inpaint_telea_radius": _require("inpaint_telea_radius", "wan-animate2-inpaint", int),
        "inpaint_ring_width": _require("inpaint_ring_width", "wan-animate2-inpaint", int),
        "fps": _require("fps", "wan-animate2-sampling", int),
        "composite": bool(_require("composite", "wan-animate2-composite", int)),
        "composite_expand": _require("composite_expand", "wan-animate2-composite", int),
        "composite_feather": _require("composite_feather", "wan-animate2-composite", int),
        "composite_gain": _require("composite_gain", "wan-animate2-composite", float),
        "composite_dehaze": bool(_require("composite_dehaze", "wan-animate2-composite", int)),
        "composite_dehaze_strength": _require("composite_dehaze_strength", "wan-animate2-composite", float),
        "composite_fill_black": _require("composite_fill_black", "wan-animate2-composite", float),
        "composite_edge_clean": _require("composite_edge_clean", "wan-animate2-composite", int),
        "mask_invert": _require("mask_invert", "wan-animate2-inpaint", int),
        "scheduler": _require("scheduler", "wan-animate2-sampling", str),
        "flow_shift": _require("flow_shift", "wan-animate2-sampling", float),
        "latent_inpaint": _require("latent_inpaint", "wan-animate2-inpaint", int),
        "inpaint_dim": _require("inpaint_dim", "wan-animate2-inpaint", float),
        "dim_shrink": _require("dim_shrink", "wan-animate2-inpaint", int),
        "dim_feather": _require("dim_feather", "wan-animate2-inpaint", float),
        "face_from_ref": _require("face_from_ref", "wan-animate2-mode", int),
        "composite_unpremul": _require("composite_unpremul", "wan-animate2-composite", float),
        "prompt": _require("prompt", "wan-animate2-prompt", str),
        "negative_prompt": _opt("negative_prompt") or "",
        "pose_strength": _require("pose_strength", "wan-animate2-pose", float),
        "pose_start_percent": _require("pose_start_percent", "wan-animate2-pose", float),
        "pose_end_percent": _require("pose_end_percent", "wan-animate2-pose", float),
        "reference_image_strength": _require("reference_image_strength", "wan-animate2-pose", float),
        "segment_frame_length": _require("segment_frame_length", "wan-animate2-pose", int),
        "height": _require("height", "wan-animate2-sampling", int),
        "width": _require("width", "wan-animate2-sampling", int),
        "steps": _require("steps", "wan-animate2-sampling", int),
        "guidance_scale": _require("guidance_scale", "wan-animate2-sampling", float),
        "seed": _require("seed", "wan-animate2-sampling", int),
    }
    if model_id:
        inputs["model"] = ref(model_id)
    _pb = param("pullback_mask", "")
    if _pb:
        inputs["pullback_mask"] = ref(_pb)
    _face = param("face_video", "")
    if _face:
        inputs["face_video"] = ref(_face)
    # **LoRA / 打光 / 预计算文本向量（2026-11-16）**
    for _k in ("lora", "relight_lora", "prompt_embeds_path",
               "negative_embeds_path"):
        _v = _opt(_k)
        if _v:
            inputs[_k] = _v
    inputs["relight_scale"] = _require("relight_scale", "wan-animate2-lora", float)
    _fbc = _opt("fbc_threshold")
    if _fbc:
        inputs["fbc_threshold"] = _fbc
    if bg_id:
        inputs["background_video"] = ref(bg_id)
    if mask_id:
        inputs["mask_video"] = ref(mask_id)

    t0 = time.time()
    jid = submit_job(url, {"name": actual_op, "inputs": inputs}, tok)
    emit_preview(f"{pbase}/preview/{jid}", 0.0, tok, base=pbase, job_id=jid)
    print(f"[wan-animate2] job={jid} steps={inputs['steps']} "
          f"pose_str={inputs['pose_strength']} ref_str="
          f"{inputs['reference_image_strength']} "
          f"latent_inpaint={inputs['latent_inpaint']} "
          f"fill={inputs['inpaint_fill']}", flush=True)
    result = wait_job(url, jid, tok,
                      timeout=param("job_timeout", 3600, int),
                      poll=param("poll_interval", 5, int))
    out = {k: m.get("id", m.get("value"))
           for k, m in result.get("outputs", {}).items()}
    fps = out.get("fps") or 16
    print(f"[wan-animate2] -> video={out['video']} seed={out['seed']} fps={fps} "
          f"({time.time()-t0:.1f}s)", flush=True)
    emit(video=out["video"], seed=out["seed"], fps=fps,
         bg_video_out=out.get("bg_video_out"))


if __name__ == "__main__":
    main()

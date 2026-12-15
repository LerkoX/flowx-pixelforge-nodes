"""minimax-h3-sample：MiniMax-H3 采样（gen 的拆分段，编码条件 → 联合 LATENT）。

cond 必填（接 h3-text-encode）——职责拆分：编码=encode，采样=本节点，
解码=minimax-h3-decode。fl2va / t2va / ref2va / inpaint 全部支持
（参数口径与 minimax-h3-gen 一致）。分钟级任务走异步 /jobs+轮询。
"""
import json
import time

from flowx_client import (emit, emit_preview, ensure_plugin, host_base,
                          param, ref, submit_job, wait_job, token)


def main():
    url = param("service_url").rstrip("/")
    pbase = host_base(url)
    tok = token()

    ensure_plugin(url, "minimax.h3.sample", tok=tok)

    preview_every = param("preview_every", 1, int)
    inputs = {
        "model": ref(param("model_ref")),
        "num_frames": param("num_frames", 125, int),
        "seed": param("seed", -1, int),
        "steps": param("steps", 5, int),
        "preview_every": preview_every,
    }
    cond_id = param("cond", "")
    if not cond_id:
        raise RuntimeError(
            "minimax-h3-sample: cond 必填（接 h3-text-encode 的 cond 输出）")
    inputs["cond"] = ref(cond_id)
    h = param("height", 0, int)
    w = param("width", 0, int)
    if h > 0:
        inputs["height"] = h
    if w > 0:
        inputs["width"] = w
    image_id = param("image", "")
    if image_id:
        inputs["image"] = ref(image_id)
    last_id = param("last_image", "")
    if last_id:
        inputs["last_image"] = ref(last_id)
    refs = param("references", "")
    ref_img = param("reference_image", "")
    ref_img2 = param("reference_image_2", "")
    if not refs.strip() and (ref_img.strip() or ref_img2.strip()):
        refs = json.dumps([{"type": "image", "id": x.strip()}
                           for x in (ref_img, ref_img2) if x.strip()])
        print(f"[minimax-h3-sample] reference_image(+_2) -> references: {refs}",
              flush=True)
    if refs.strip():
        inputs["references"] = refs
    guide_id = param("guide_video", "")
    if guide_id:
        # Add Guide 长视频续写：上一段尾 22 帧+音轨锚定到本段 frame_idx
        if refs.strip():
            raise RuntimeError("guide_video 与 references 互斥（ref2va 链无引导布局）")
        inputs["guide_video"] = ref(guide_id)
        inputs["guide_frame_idx"] = param("guide_frame_idx", 0, int)
    ipv = param("inpaint_video", "")
    ilv = param("inpaint_latent", "")
    ipm = param("inpaint_mask", "")
    if ilv:
        # LATENT 直连二采（社区实践）：一采 latent 直接进 img2img 通路
        inputs["inpaint_latent"] = ref(ilv)
        inputs["inpaint_mode"] = "img2img"
        # latent 直连分支也走 img2img 全套参数（放大/音频/soft 等）
        inputs["inpaint_soft"] = float(param("inpaint_soft", "1") or "1")
        inputs["img2img_audio"] = param("img2img_audio", 1, int)
        inputs["img2img_upscale"] = float(param("img2img_upscale", "0") or "0")
        inputs["img2img_upscale_tier"] = param("img2img_upscale_tier", 2, int)
    if ipv or ipm:
        if ipm and not ipv:
            raise RuntimeError("inpaint_mask 必须配合 inpaint_video 接线")
        inputs["inpaint_video"] = ref(ipv)
        if ipm:
            inputs["inpaint_mask"] = ref(ipm)
        inputs["inpaint_soft"] = float(param("inpaint_soft", "1") or "1")
        inputs["inpaint_lock"] = float(param("inpaint_lock", "0") or "0")
        inputs["inpaint_aug"] = float(param("inpaint_aug", "0.999") or "0.999")
        inputs["inpaint_native"] = param("inpaint_native", 0, int)
        inputs["inpaint_init"] = param("inpaint_init", 1.0, float)
        inputs["mask_schedule"] = param("mask_schedule", "linear")
        inputs["window_start"] = float(param("window_start", "0") or "0")
        inputs["window_end"] = float(param("window_end", "1") or "1")
        inputs["mask_threshold"] = float(param("mask_threshold", "0.5") or "0.5")
        inputs["mask_smooth"] = int(param("mask_smooth", "3") or "3")
        inputs["mask_feather"] = int(param("mask_feather", "0") or "0")
        # 二次采样语义：mix=旧逐行混合（每步掺源，会崩塌）/ img2img=真重采样
        inputs["inpaint_mode"] = (param("inpaint_mode", "mix") or "mix").strip()
        inputs["img2img_audio"] = param("img2img_audio", 1, int)
        # latent 直连内的神经放大（0=关；>1 时画布须显式给大图尺寸）
        inputs["img2img_upscale"] = float(param("img2img_upscale", "0") or "0")
        inputs["img2img_upscale_tier"] = param("img2img_upscale_tier", 2, int)
    inputs["ref_short_edge"] = param("ref_short_edge", 0, int)
    # Fun ControlNet-Union 控制视频（Depth/Canny/Pose 等 8 种，灰度逐帧硬对齐）
    cv_id = param("control_video", "")
    if cv_id:
        inputs["control_video"] = ref(cv_id)
        inputs["fun_strength"] = float(param("fun_strength", "1.0") or "1.0")
        inputs["fun_start"] = float(param("fun_start", "0.0") or "0.0")
        inputs["fun_end"] = float(param("fun_end", "1.0") or "1.0")
        mode_fun = "fun-control"
    else:
        mode_fun = ""
    inputs["sampler"] = param("sampler", "euler")
    inputs["eta"] = float(param("eta", "1.0") or "1.0")
    mode = ("inpaint" if (ipv and ipm)
            else "img2img" if (ipv and inputs.get("inpaint_mode") == "img2img")
            else "v2v(mix)" if ipv
            else "ref2va" if refs.strip()
            else "guide" if guide_id
            else ("fl2va" if (image_id or last_id) else "t2va"))
    if mode_fun:
        mode += "+" + mode_fun
    print(f"[minimax-h3-sample] mode={mode} frames={inputs['num_frames']} "
          f"steps={inputs['steps']} seed={inputs['seed']}"
          + (f" guide@{inputs.get('guide_frame_idx', 0)}" if guide_id else ""),
          flush=True)

    t0 = time.time()
    jid = submit_job(url, {"name": "minimax.h3.sample", "inputs": inputs}, tok)
    emit_preview(f"{pbase}/preview/{jid}", 0.0, tok, base=pbase, job_id=jid)
    print(f"[minimax-h3-sample] job={jid} submitted"
          + (f" preview_every={preview_every}" if preview_every > 0 else ""),
          flush=True)

    def on_poll(view):
        # 进度/进度卡片刷新（同 video-gen）：服务端每步 set_progress +
        # PreviewBuffer 写卡片，这里把最新进度经 FLOWX_PREVIEW 推给画布。
        if preview_every <= 0:
            return
        p = view.get("progress") or {}
        cur, tot = p.get("current", 0), p.get("total", 0)
        if cur > 0 and tot > 0:
            emit_preview(f"{pbase}/preview/{jid}", cur / tot, tok,
                         base=pbase, job_id=jid)

    result = wait_job(url, jid, tok,
                      timeout=param("job_timeout", 7200, int),
                      poll=param("poll_interval", 5, int),
                      on_poll=on_poll)
    outs = result["outputs"]
    seed = outs["seed"].get("value")
    latent_id = outs["latent"].get("id")
    print(f"[minimax-h3-sample] done in {time.time()-t0:.1f}s "
          f"-> latent={latent_id} seed={seed}", flush=True)
    emit(latent=latent_id, seed=seed)


if __name__ == "__main__":
    main()

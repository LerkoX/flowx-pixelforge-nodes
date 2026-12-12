"""sd3 族：SD3.5 链路算子（clip/latent/sample/vae）。

成员节点：sd3-clip-encode / sd3-empty-latent / sd3-sampler /
sd3-vae-decode / sd3-vae-encode。
2026-12-12 从节点裸名 server_op.py 收编为族文件（服务端双重守卫要求）。
"""


# --- F1 族版本化（dev-plan §47）：算子身份 = 实现内容 ------------------------
# 注册名统一改写为 "<基名>@<OP_VERSION>"（族内 register() 调用不用改），
# OP_VERSION 由 nodes/_tools/sync-common.py 依本文件内容自动改写（幂等），禁止手改。
OP_VERSION = "8fcc763c35ad"
OP_FAMILY = "sd3"  # 必须等于本文件 stem（gate J 校验）；落盘名 <OP_FAMILY>_<OP_VERSION>.py


class _VersionedRegistry:
    """包装注册表：族内注册名一律带上版本后缀。"""

    def __init__(self, inner, version):
        self._inner = inner
        self._version = version

    def register(self, name, inputs, outputs, description=""):
        return self._inner.register(f"{name}@{self._version}", inputs, outputs,
                                    description)
# ---------------------------------------------------------------------------


import torch
from app import ops
import random
import time
from app import execution, ops, preview


SD3_CLASS = "StableDiffusion3Pipeline"


SD3_LATENT_CHANNELS = 16


def _register_sd3_clip_encode(registry):
    @registry.register(
        "sd3.clip.encode",
        inputs={"clip": "CLIP", "text": "STRING"},
        outputs={"cond": "COND", "info": "STRING"},
        description="SD3.5 CLIP Text Encode：文本 → conditioning（双 CLIP-L/G + pooled；"
                    "T5 弃用时自动零填充）。正向/反向各用一个节点实例；"
                    "info 输出 embed 形状/范数统计供画布观察")
    def _op_sd3_clip_encode(clip, text=""):
        pipe, _ = ops.resolve_pipe(clip)
        cls_name = type(pipe).__name__
        if cls_name != SD3_CLASS:
            raise ValueError(
                f"sd3.clip.encode 只接受 {SD3_CLASS} 的 CLIP 视图（当前 {cls_name}）")
        device = ops.exec_device_of(pipe)
        with torch.no_grad():
            embeds, _neg, pooled, _neg_pooled = pipe.encode_prompt(
                prompt=text, prompt_2=None, prompt_3=None,
                do_classifier_free_guidance=False, device=device)
        cond = {"embeds": embeds, "pooled": pooled}
        info = (f"embeds={tuple(embeds.shape)} norm={embeds.float().norm():.2f} | "
                f"pooled={tuple(pooled.shape)} norm={pooled.float().norm():.2f} | "
                f"len={len(text)}")
        print(f"[sd3.clip.encode] {info}", flush=True)
        return {"cond": cond, "info": info}


def _register_sd3_empty_latent(registry):
    @registry.register(
        "sd3.latent.empty",
        inputs={"width": "INT", "height": "INT", "batch_size": "INT"},
        outputs={"latent": "LATENT", "info": "STRING"},
        description="SD3.5 Empty Latent：按宽高/batch 创建 16 通道零 latent"
                    "（默认 512x512x1；宽高须 16 的倍数）")
    def _op_sd3_latent_empty(width=512, height=512, batch_size=1):
        if width % 16 or height % 16:
            raise ValueError(
                "SD3 要求 width/height 为 16 的倍数（VAE 8x + patchify 2x）")
        latent = torch.zeros((batch_size, SD3_LATENT_CHANNELS,
                              height // 8, width // 8),
                             dtype=torch.float16, device="cuda")
        info = f"latent={tuple(latent.shape)} dtype=fp16"
        print(f"[sd3.latent.empty] {info}", flush=True)
        return {"latent": latent, "info": info}


def _register_sd3_sampler(registry):
    @registry.register(
        "sd3.sample",
        inputs={"model": "MODEL", "pos": "COND", "neg": "COND", "latent": "LATENT",
                "seed": "INT", "steps": "INT", "cfg": "FLOAT", "denoise": "FLOAT",
                "preview_every": "INT"},
        outputs={"latent": "LATENT", "seed": "INT"},
        description="SD3.5 Sampler：flow matching 采样循环；denoise=1 文生图 / "
                    "denoise<1 图生图；preview_every>0 时进度卡片帧留在 "
                    "GET /preview/{job_id}；/interrupt 可取消")
    def _op_sd3_sample(model, pos, neg, latent, seed=-1, steps=28, cfg=4.5,
                       denoise=1.0, preview_every=1):
        pipe, patches = ops.resolve_pipe(model)
        cls_name = type(pipe).__name__
        if cls_name != SD3_CLASS:
            raise ValueError(
                f"sd3.sample 只接受 {SD3_CLASS} 模型（当前 {cls_name}）")
        if patches:
            raise ValueError("SD3 LoRA 本期不支持（MVP 边界），请直连未打补丁的 MODEL")
    
        from diffusers import FlowMatchEulerDiscreteScheduler
    
        device = ops.exec_device_of(pipe)
        seed = seed if seed >= 0 else random.randint(0, 2**32 - 1)
        gen = torch.Generator(device=device).manual_seed(seed)
    
        # 调度器新建实例（from_config），不污染常驻管道的共享 scheduler 状态
        sched = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)
        sched.set_timesteps(steps, device=device)
        timesteps = sched.timesteps
    
        # 起步 latent：denoise>=1 注入纯噪声（输入 latent 仅作形状占位，
        # flow matching 的 init 即标准正态）；denoise<1 图生图部分加噪起步
        noise = torch.randn(latent.shape, generator=gen, device=device,
                            dtype=latent.dtype)
        if denoise >= 0.999:
            latents = noise
            ts = timesteps
        else:
            start = min(int(round(steps * (1 - denoise))), steps - 1)
            ts = timesteps[start:]
            latents = sched.scale_noise(latent, timesteps[start:start + 1], noise)
            print(f"[sd3.sample] denoise={denoise} -> skip first {start} steps",
                  flush=True)
        latents = latents.to(device=device, dtype=torch.float16)
    
        # COND 解包：{"embeds": (b,154,4096), "pooled": (b,2048)}
        pos_emb, pos_pooled = pos["embeds"], pos["pooled"]
        neg_emb, neg_pooled = neg["embeds"], neg["pooled"]
        do_cfg = cfg > 1.0
        b = latents.shape[0]
    
        def on_step(i, total):
            execution.check_cancelled()  # 抛 JobCancelled 即中断
            job = execution.current()
            if job is not None:
                job.set_progress(i + 1, total)
                if preview_every > 0:
                    try:
                        rec = preview.recorder_for(job.id, preview_every)
                        if rec.want(i, total):
                            rec.push_pil(preview.progress_card(i + 1, total),
                                         (i + 1) / total)
                    except Exception as e:
                        print(f"[sd3.sample] preview failed (ignored): {e}",
                              flush=True)
    
        t0 = time.time()
        with torch.no_grad():
            for i, t in enumerate(ts):
                inp = torch.cat([latents] * 2) if do_cfg else latents
                timestep = t.expand(inp.shape[0])
                enc = (torch.cat([neg_emb.expand(b, -1, -1),
                                  pos_emb.expand(b, -1, -1)])
                       if do_cfg else pos_emb)
                pooled = (torch.cat([neg_pooled.expand(b, -1),
                                     pos_pooled.expand(b, -1)])
                          if do_cfg else pos_pooled)
                noise_pred = pipe.transformer(
                    hidden_states=inp, timestep=timestep,
                    encoder_hidden_states=enc, pooled_projections=pooled,
                    return_dict=False)[0]
                if do_cfg:
                    noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + cfg * (
                        noise_pred_cond - noise_pred_uncond)
                latents = sched.step(noise_pred, t, latents,
                                     return_dict=False)[0]
                print(f"[sd3.sample] step {i+1}/{len(ts)}", flush=True)
                on_step(i, len(ts))
    
        print(f"[sd3.sample] done in {time.time()-t0:.1f}s seed={seed}", flush=True)
        return {"latent": latents, "seed": seed}


def _register_sd3_vae_decode(registry):
    @registry.register(
        "sd3.vae.decode",
        inputs={"vae": "VAE", "latent": "LATENT"},
        outputs={"image": "IMAGE"},
        description="SD3.5 VAE Decode：16ch latent → PIL 图像"
                    "（(latents/scaling)+shift，供 sd3.sample 下游）")
    def _op_sd3_vae_decode(vae, latent):
        pipe, _ = ops.resolve_pipe(vae)
        cls_name = type(pipe).__name__
        if cls_name != SD3_CLASS:
            raise ValueError(
                f"sd3.vae.decode 只接受 {SD3_CLASS} 的 VAE 视图（当前 {cls_name}）")
        latents = (latent / pipe.vae.config.scaling_factor
                   + pipe.vae.config.shift_factor)
        with torch.no_grad():
            img = pipe.vae.decode(latents.to(dtype=pipe.vae.dtype),
                                  return_dict=False)[0]
        pil = pipe.image_processor.postprocess(img, output_type="pil")
        return {"image": pil[0] if len(pil) == 1 else pil}


def _register_sd3_vae_encode(registry):
    @registry.register(
        "sd3.vae.encode",
        inputs={"vae": "VAE", "image": "IMAGE"},
        outputs={"latent": "LATENT"},
        description="SD3.5 VAE Encode：PIL 图像 → 16ch latent"
                    "（(latents-shift)*scaling，配 sd3.sample denoise<1 使用）")
    def _op_sd3_vae_encode(vae, image):
        pipe, _ = ops.resolve_pipe(vae)
        cls_name = type(pipe).__name__
        if cls_name != SD3_CLASS:
            raise ValueError(
                f"sd3.vae.encode 只接受 {SD3_CLASS} 的 VAE 视图（当前 {cls_name}）")
        images = image if isinstance(image, list) else [image]
        tensors = [pipe.image_processor.preprocess(img) for img in images]
        img_t = torch.cat(tensors).to(device=ops.exec_device_of(pipe),
                                      dtype=pipe.vae.dtype)
        with torch.no_grad():
            latents = pipe.vae.encode(img_t).latent_dist.sample()
        latents = (latents - pipe.vae.config.shift_factor) \
            * pipe.vae.config.scaling_factor
        return {"latent": latents}


def register(registry):
    registry = _VersionedRegistry(registry, OP_VERSION)
    _register_sd3_clip_encode(registry)
    _register_sd3_empty_latent(registry)
    _register_sd3_sampler(registry)
    _register_sd3_vae_decode(registry)
    _register_sd3_vae_encode(registry)

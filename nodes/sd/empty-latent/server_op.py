"""sd 族：SD1.x/SDXL 核心链路算子（checkpoint/clip/latent/sample/vae/lora/embedding/controlnet/detail-refine/motion）。

成员节点：checkpoint-loader / checkpoint-loader-inpaint / clip-text-encode /
controlnet-load / detail-refine / embedding-load / empty-latent / ksampler /
ksampler-inpaint / lora-loader / motion-loader / vae-load / vae-encode /
vae-decode / vae-decode-video / vae-encode-inpaint-masked。
2026-12-12 从节点裸名 server_op.py 收编为族文件——新版服务端双重守卫
（裸名 403 / 同族旧版 409）要求所有插件带 OP_FAMILY/OP_VERSION 版本戳。

依赖纪律：app.* 一律函数内延迟 import（插件模块在非服务端环境被 import
时不因缺 app 包炸掉）。
"""


# --- F1 族版本化（dev-plan §47）：算子身份 = 实现内容 ------------------------
# 注册名统一改写为 "<基名>@<OP_VERSION>"（族内 register() 调用不用改），
# OP_VERSION 由 nodes/_tools/sync-common.py 依本文件内容自动改写（幂等），禁止手改。
OP_VERSION = "98b61fdbdda8"
OP_FAMILY = "sd"  # 必须等于本文件 stem（gate J 校验）；落盘名 <OP_FAMILY>_<OP_VERSION>.py


class _VersionedRegistry:
    """包装注册表：族内注册名一律带上版本后缀。"""

    def __init__(self, inner, version):
        self._inner = inner
        self._version = version

    def register(self, name, inputs, outputs, description=""):
        return self._inner.register(f"{name}@{self._version}", inputs, outputs,
                                    description)
# ---------------------------------------------------------------------------


from app import ops
import os
from app import ops, sniff
import glob
from PIL import Image, ImageDraw, ImageFilter
from app import execution, ops, preview
import torch


_MAP = {
    "StableDiffusionPipeline": "StableDiffusionInpaintPipeline",
    "StableDiffusionXLPipeline": "StableDiffusionXLInpaintPipeline",
}


DETECTOR_DIR = os.environ.get("DETECTOR_DIR", "/models/detectors")


_DETECTOR_CACHE = {}


def _detector(name):
    """YOLO 检测器缓存（ultralytics 惰性导入，未装时报错提示）。"""
    if name not in _DETECTOR_CACHE:
        # 精确 <name>.pt，否则前缀匹配 <name>*.pt（如 face → face_yolov8n.pt）
        path = os.path.join(DETECTOR_DIR, name + ".pt")
        if not os.path.isfile(path):
            hits = sorted(glob.glob(os.path.join(DETECTOR_DIR, name + "*.pt")))
            if hits:
                path = hits[0]
        if not os.path.isfile(path):
            available = (sorted(os.listdir(DETECTOR_DIR))
                         if os.path.isdir(DETECTOR_DIR) else [])
            raise FileNotFoundError(
                f"detector '{name}' not found: {path}; "
                f"available: {available or '(empty)'}")
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise RuntimeError(
                "detail.refine 需要 ultralytics（容器内 pip install ultralytics）") from e
        _DETECTOR_CACHE[name] = YOLO(path)
    return _DETECTOR_CACHE[name]


EMBEDDINGS_DIR = os.environ.get("EMBEDDINGS_DIR", "/models/embeddings")


def _match_batch(x, batch):
    if x.shape[0] == batch:
        return x
    if x.shape[0] == 1 or batch % x.shape[0] == 0:
        n = batch // x.shape[0]
        return x.repeat(n, *([1] * (x.dim() - 1)))
    raise ValueError(f"inpaint 条件 batch 无法对齐: {tuple(x.shape)} -> {batch}")


def _call_sample(model, pos, neg, latent, seed, steps, cfg, sampler_name,
                 scheduler, denoise, start_at_step, end_at_step, add_noise,
                 control, on_step):
    return ops.sample(model, pos, neg, latent, seed, steps, cfg,
                      sampler_name, scheduler, denoise, start_at_step,
                      end_at_step, add_noise, control=control,
                      preview_cb=on_step,
                      interrupt_check=execution.check_cancelled)


def _register_checkpoint_loader(registry):
    @registry.register(
        "sd.checkpoint.load",
        inputs={"ckpt": "STRING", "dtype": "STRING", "offload": "STRING",
                "use_t5": "STRING"},
        outputs={"model": "MODEL", "clip": "CLIP", "vae": "VAE"},
        description="加载 checkpoint 到显存（幂等），输出 model/clip/vae 三个对象。"
                    "性能旋钮（dev-plan 9.6 纪律 #3）：dtype=auto/fp16/bf16/fp32、"
                    "offload=auto/none/model/sequential、use_t5=auto/on/off（仅 SD3 生效，"
                    "auto 继承 SD3_USE_T5 环境变量，默认弃用 T5-XXL）；auto 继承服务端环境变量，"
                    "不同旋钮组合是独立常驻条目（同一 LRU 管理）")
    def _op_checkpoint_load(ckpt, dtype="auto", offload="auto", use_t5="auto"):
        from app.main import models  # 惰性导入：插件扫描时 app.main 尚在初始化
        return ops.checkpoint_load(models, ckpt, dtype, offload, use_t5)


def _register_checkpoint_loader_inpaint(registry):
    @registry.register(
        "sd.checkpoint.load_inpaint",
        inputs={"ckpt": "STRING", "dtype": "STRING", "offload": "STRING",
                "use_t5": "STRING"},
        outputs={"model": "MODEL", "clip": "CLIP", "vae": "VAE"},
        description="加载 Inpainting checkpoint（9 通道 UNet，SD1.x/SDXL），输出 "
                    "model/clip/vae 三视图；路径（文件名或 diffusers 目录名）需包含 "
                    "inpaint/inpainting，"
                    "其余语义与 sd.checkpoint.load 一致")
    def _op_checkpoint_load_inpaint(ckpt, dtype="auto", offload="auto",
                                    use_t5="auto"):
        from app.main import models  # 惰性导入：插件扫描时 app.main 尚在初始化
    
        orig = sniff.sniff_arch
    
        def patched(path):
            loader, cls_name = orig(path)
            base = os.path.basename(str(path).rstrip("/")).lower()
            if "inpaint" in base and cls_name in _MAP:
                print(f"[checkpoint-load-inpaint] {base} : {cls_name} -> "
                      f"{_MAP[cls_name]}", flush=True)
                return loader, _MAP[cls_name]
            return loader, cls_name
    
        sniff.sniff_arch = patched
        try:
            return ops.checkpoint_load(models, ckpt, dtype, offload, use_t5)
        finally:
            sniff.sniff_arch = orig


def _register_clip_text_encode(registry):
    @registry.register(
        "sd.clip.encode",
        inputs={"clip": "CLIP", "text": "STRING", "width": "INT",
                "height": "INT", "clip_skip": "INT"},
        outputs={"cond": "COND"},
        description="CLIP Text Encode：文本 → conditioning。按底模架构分派（M5）："
                    "SD1.x 单 text_encoder → 张量 COND；SDXL 双 text encoder → "
                    "SDXLCond（embeds + pooled），采样时自动注入 added_cond_kwargs"
                    "（text_embeds/time_ids）。width/height 仅 SDXL 有意义："
                    "原始尺寸（0=auto，由采样 latent 推导，影响 time_ids）；"
                    "clip_skip 负值跳过末 n 层（SDXL 常用 -2），0=默认")
    def _op_clip_encode(clip, text, width=0, height=0, clip_skip=0):
        return ops.clip_encode(clip, text, width, height, clip_skip)


def _register_controlnet_load(registry):
    @registry.register(
        "sd.controlnet.load",
        inputs={"name": "STRING", "dtype": "STRING"},
        outputs={"control_net": "CONTROL_NET"},
        description="ControlNet Loader：单独加载 ControlNet 组件（MODELS_DIR 下 "
                    "control_v11* 等 safetensors 单文件或 diffusers 组件目录），"
                    "dtype=auto/fp16/bf16/fp32，auto 默认 fp16；进同一 LRU 常驻管理。"
                    "输出经 sd.controlnet.apply 捆绑 hint 图后喂 sd.sample 的 control 端口")
    def _op_controlnet_load(name, dtype="auto"):
        from app.main import models  # 惰性导入：插件扫描时 app.main 尚在初始化
        key, _newly = models.load_controlnet(name, dtype)
        return {"control_net": models.get(key)}


def _register_detail_refine(registry):
    @registry.register(
        "detail.refine",
        inputs={"model": "MODEL", "pos": "COND", "neg": "COND", "image": "IMAGE",
                "detector": "STRING", "conf": "FLOAT", "padding": "FLOAT",
                "denoise": "FLOAT", "steps": "INT", "cfg": "FLOAT",
                "sampler_name": "STRING", "scheduler": "STRING", "seed": "INT",
                "guide_size": "INT", "max_targets": "INT", "feather": "INT",
                "bbox": "STRING"},
        outputs={"image": "IMAGE", "count": "INT"},
        description="ADetailer 式局部重绘：YOLO 检测（detector=face/hand，模型在 "
                    "DETECTOR_DIR）→ 裁剪外扩 padding → 放大到 guide_size → "
                    "img2img 重绘(denoise) → 羽化贴回原图。修脸/修手专用；"
                    "conditioning 复用主管线，负面 embedding 同样生效。"
                    "bbox 可选（'x1,y1,x2,y2'，多个用 ';' 分隔）：非空时跳过检测、"
                    "直接精修指定区域——检测器认不出已变形目标的兜底手段")
    def _op_detail_refine(model, pos, neg, image, detector="face", conf=0.3,
                          padding=0.4, denoise=0.4, steps=20, cfg=7.0,
                          sampler_name=ops.DEFAULT_SAMPLER, scheduler="normal",
                          seed=-1, guide_size=512, max_targets=4, feather=16,
                          bbox=""):
        bbox = str(bbox or "").strip()
        if bbox:
            # 手动框：跳过检测（检测器认不出已变形目标时的兜底路径）
            xyxy, confs = [], []
            for seg in bbox.split(";"):
                vals = [float(v) for v in seg.split(",") if v.strip()]
                if len(vals) == 4:
                    xyxy.append(vals)
                    confs.append(1.0)
            if not xyxy:
                print(f"[detail.refine] bbox 解析失败: {bbox!r}", flush=True)
                return {"image": image, "count": 0}
            print(f"[detail.refine] 手动 bbox ×{len(xyxy)}（跳过检测）", flush=True)
        else:
            yolo = _detector(detector)
            results = yolo.predict(image, conf=conf, verbose=False)
            boxes = results[0].boxes
            if boxes is None or len(boxes) == 0:
                print(f"[detail.refine] {detector}: no target detected", flush=True)
                return {"image": image, "count": 0}
            xyxy = boxes.xyxy.tolist()
            confs = boxes.conf.tolist()
        order = sorted(range(len(xyxy)), key=lambda i: -confs[i])[:max_targets]
    
        pipe, _ = ops.resolve_pipe(model)
        img = image.copy()
        W, H = img.size
        n = 0
        for i in order:
            x1, y1, x2, y2 = xyxy[i]
            bw, bh = x2 - x1, y2 - y1
            px, py = bw * padding, bh * padding
            cx1, cy1 = max(0, int(x1 - px)), max(0, int(y1 - py))
            cx2, cy2 = min(W, int(x2 + px)), min(H, int(y2 + py))
            if cx2 - cx1 < 32 or cy2 - cy1 < 32:
                continue
            crop = img.crop((cx1, cy1, cx2, cy2))
            # 短边放大到 guide_size，对齐 8（VAE 要求）
            scale = guide_size / min(crop.size)
            tw = max(64, round(crop.width * scale) // 8 * 8)
            th = max(64, round(crop.height * scale) // 8 * 8)
            crop_big = crop.resize((tw, th), Image.Resampling.LANCZOS)
            # img2img 重绘
            lat = ops.vae_encode(pipe, crop_big)["latent"]
            out = ops.sample(model, pos, neg, lat, seed=seed, steps=steps,
                             cfg=cfg, sampler_name=sampler_name,
                             scheduler=scheduler, denoise=denoise)
            refined = ops.vae_decode(pipe, out["latent"])["image"]
            refined = refined.resize(crop.size, Image.Resampling.LANCZOS)
            # 羽化 mask 贴回（边缘渐变避免拼接痕）
            mask = Image.new("L", crop.size, 0)
            ImageDraw.Draw(mask).rectangle(
                [feather, feather, crop.width - feather, crop.height - feather],
                fill=255)
            mask = mask.filter(ImageFilter.GaussianBlur(feather / 2))
            img.paste(refined, (cx1, cy1), mask)
            n += 1
            print(f"[detail.refine] {detector}#{n} conf={confs[i]:.2f} "
                  f"box=({cx1},{cy1},{cx2},{cy2}) -> {tw}x{th} redraw",
                  flush=True)
        return {"image": img, "count": n}


def _register_embedding_load(registry):
    @registry.register(
        "sd.embedding.load",
        inputs={"clip": "CLIP", "names": "STRING"},
        outputs={"clip": "CLIP"},
        description="Textual Inversion 加载：把 EMBEDDINGS_DIR 下的 embedding（逗号分隔，"
                    "如 badhandv4,EasyNegative）载进 CLIP 文本编码器；之后正/反提示词里直接写"
                    "该词生效（常用于负面压制缺陷）。幂等，已加载自动跳过")
    def _op_embedding_load(clip, names):
        return ops.embedding_load(clip, EMBEDDINGS_DIR, names)


def _register_empty_latent(registry):
    @registry.register(
        "sd.latent.empty",
        inputs={"width": "INT", "height": "INT", "batch_size": "INT"},
        outputs={"latent": "LATENT"},
        description="Empty Latent Image：按宽高/batch 创建零 latent（均可省略，默认 512x512x1）")
    def _op_latent_empty(width=512, height=512, batch_size=1):
        return ops.latent_empty(width, height, batch_size)


def _register_ksampler(registry):
    @registry.register(
        "sd.sample",
        inputs={"model": "MODEL", "pos": "COND", "neg": "COND", "latent": "LATENT",
                "seed": "INT", "steps": "INT", "cfg": "FLOAT",
                "sampler_name": "STRING", "scheduler": "STRING", "denoise": "FLOAT",
                "start_at_step": "INT", "end_at_step": "INT", "add_noise": "BOOL",
                "control": "CONTROL", "preview_every": "INT"},
        outputs={"latent": "LATENT", "seed": "INT"},
        description="KSampler：sampler_name（更新公式：euler/euler_a/ddim/lms/dpmpp_2m/"
                    "dpmpp_2m_sde/uni_pc）× scheduler（sigma 曲线：normal/karras/"
                    "exponential/beta）自由组合，组合支持性按 sampler 类能力校验；"
                    "seed/steps/cfg/sampler_name/scheduler/denoise 均有默认值；"
                    "兼容旧一体名 dpmpp_2m_karras；"
                    "分段采样（KSampler Advanced）：start_at_step>0 从该步开始（优先于 "
                    "denoise），end_at_step>0 提前停（latent 带残余噪声可接力），"
                    "add_noise=false 不加噪直接接力上一段输出；"
                    "control 可选（controlnet.apply 产物）：ControlNet 残差注入，"
                    "正/负等长时按 CFG 拼批单次前向；"
                    "COND 支持 cond.set_area 分段（区域条件混合）；"
                    "latent 支持 latent.set_noise_mask 包裹（局部重绘，mask 外混回原图）；"
                    "异步 job 执行且 preview_every>0 时，逐步把 latent 预览帧（JPEG）"
                    "留在 GET /preview/{job_id}（只留最新一帧），供 Studio 中转拉取")
    def _op_sample(model, pos, neg, latent, seed=-1, steps=20, cfg=7.0,
                   sampler_name="euler", scheduler="normal", denoise=1.0,
                   start_at_step=0, end_at_step=0, add_noise=True,
                   control=None, preview_every=1):
        hint = "sd15"
        if preview_every > 0:
            pipe, _ = ops.resolve_pipe(model)
            hint = preview.model_hint_of(pipe)
    
        def on_step(latents, i, total):
            job = execution.current()
            if job is None:
                return  # 同步 /op 调用无 job 上下文：不录预览（预览走异步 job 通道）
            job.set_progress(i + 1, total)  # 异步 job 进度（无需预览也上报）
            if preview_every > 0:
                rec = preview.recorder_for(job.id, preview_every, hint)
                if rec.want(i, total):
                    rec.push(latents, (i + 1) / total)
    
        return ops.sample(model, pos, neg, latent, seed, steps, cfg,
                          sampler_name, scheduler, denoise, start_at_step,
                          end_at_step, add_noise, control=control,
                          preview_cb=on_step,
                          interrupt_check=execution.check_cancelled)


def _register_ksampler_inpaint(registry):
    @registry.register(
        "sd.sample_inpaint",
        inputs={"model": "MODEL", "pos": "COND", "neg": "COND", "latent": "LATENT",
                "masked_latent": "LATENT",
                "seed": "INT", "steps": "INT", "cfg": "FLOAT",
                "sampler_name": "STRING", "scheduler": "STRING", "denoise": "FLOAT",
                "start_at_step": "INT", "end_at_step": "INT", "add_noise": "BOOL",
                "control": "CONTROL", "preview_every": "INT"},
        outputs={"latent": "LATENT", "seed": "INT"},
        description="SD1.x Inpaint KSampler：要求 latent 带 noise_mask；9 通道 UNet "
                    "按 diffusers 原生语义先在像素空间置黑 mask 区、再 VAE 编码 "
                    "masked_image_latents，其余语义同 sd.sample")
    def _op_sample_inpaint(model, pos, neg, latent, masked_latent, seed=-1, steps=20, cfg=7.0,
                           sampler_name="euler", scheduler="normal", denoise=1.0,
                           start_at_step=0, end_at_step=0, add_noise=True,
                           control=None, preview_every=1):
        pipe, _patches = ops.resolve_pipe(model)
        hint = "sd15"
        if preview_every > 0:
            hint = preview.model_hint_of(pipe)
    
        def on_step(latents, i, total):
            job = execution.current()
            if job is None:
                return
            job.set_progress(i + 1, total)
            if preview_every > 0:
                rec = preview.recorder_for(job.id, preview_every, hint)
                if rec.want(i, total):
                    rec.push(latents, (i + 1) / total)
    
        in_ch = int(getattr(pipe.unet.config, "in_channels", 4) or 4)
        if in_ch != 9:
            print(f"[sample-inpaint] unet.in_channels={in_ch}，退回普通 sd.sample",
                  flush=True)
            return _call_sample(model, pos, neg, latent, seed, steps, cfg,
                                sampler_name, scheduler, denoise, start_at_step,
                                end_at_step, add_noise, control, on_step)
    
        base_samples, noise_mask = ops.resolve_latent(latent)
        if noise_mask is None:
            raise ValueError(
                "sd.sample_inpaint: 9 通道 inpaint UNet 需要 latent.set_noise_mask "
                "提供 mask（白=重绘区域）")
        device = ops.exec_device_of(pipe)
        base_samples = base_samples.to(device=device, dtype=pipe.unet.dtype)
        noise_mask = noise_mask.to(device=device, dtype=pipe.unet.dtype)
    
        # masked_image_latents 必须由 vae-encode-inpaint-masked 提前计算：
        # 先在线图像素空间置黑 mask 区，再 VAE 编码。这里直接消费对象，避免在
        # KSampler 阶段（UNet/CN 已常驻）再做一次高分辨率 VAE encode 顶爆显存。
        masked_image_latents, extra_mask = ops.resolve_latent(masked_latent)
        if extra_mask is not None:
            raise ValueError("masked_latent 必须是裸 latent，不能带 noise_mask")
        masked_image_latents = masked_image_latents.to(device=device,
                                                       dtype=pipe.unet.dtype)
        if masked_image_latents.shape != base_samples.shape:
            raise ValueError(
                f"masked_latent 尺寸 {tuple(masked_image_latents.shape)} 与 "
                f"输入 latent {tuple(base_samples.shape)} 不符")
        print("[sample-inpaint] 9ch UNet: concat latent + mask + "
              "masked_image_latents（前置像素置黑 VAE 编码）", flush=True)
    
        orig_forward = pipe.unet.forward
    
        def inpaint_forward(sample, timestep, encoder_hidden_states=None, **kwargs):
            b = sample.shape[0]
            m = _match_batch(noise_mask, b).to(device=sample.device,
                                             dtype=sample.dtype)
            mi = _match_batch(masked_image_latents, b).to(device=sample.device,
                                                          dtype=sample.dtype)
            if m.shape[-2:] != sample.shape[-2:] or mi.shape[-2:] != sample.shape[-2:]:
                raise ValueError(
                    f"inpaint 条件尺寸不符: latent={tuple(sample.shape)} "
                    f"mask={tuple(m.shape)} masked={tuple(mi.shape)}")
            return orig_forward(torch.cat([sample, m, mi], dim=1), timestep,
                                encoder_hidden_states=encoder_hidden_states,
                                **kwargs)
    
        pipe.unet.forward = inpaint_forward
        try:
            return _call_sample(model, pos, neg, latent, seed, steps, cfg,
                                sampler_name, scheduler, denoise, start_at_step,
                                end_at_step, add_noise, control, on_step)
        finally:
            pipe.unet.forward = orig_forward


def _register_lora_loader(registry):
    @registry.register(
        "sd.lora.apply",
        inputs={"model": "MODEL", "lora": "STRING", "strength": "FLOAT"},
        outputs={"model": "MODEL", "clip": "CLIP"},
        description="LoRA 加载：给 MODEL 挂增量补丁（可多个串联叠加），strength 默认 1.0；"
                    "lora 为 LORAS_DIR 下文件名（可省略扩展名）")
    def _op_lora_apply(model, lora, strength=1.0):
        from app.main import models  # 惰性导入：插件扫描时 app.main 尚在初始化
        return ops.lora_apply(models, model, lora, strength)


def _register_motion_loader(registry):
    @registry.register(
        "sd.motion.load",
        inputs={"ckpt": "STRING", "motion": "STRING",
                "dtype": "STRING", "offload": "STRING"},
        outputs={"model": "MODEL", "clip": "CLIP", "vae": "VAE"},
        description="Motion 加载：SD1.x checkpoint + MotionAdapter → AnimateDiffPipeline（文生视频）。"
                    "ckpt 为 MODELS_DIR 下底模名（同 sd.checkpoint.load）；motion 为 MODELS_DIR/motion/ 下的"
                    " diffusers 目录名或 safetensors 文件名（可省略扩展名）。直接收底模名而非 MODEL 引用："
                    "组合需全新实例化底模，预先 sd.checkpoint.load 会白占一份内存。"
                    "dtype（auto/fp16/bf16/fp32）与 offload（auto/none/model/sequential）为加载旋钮，"
                    "auto 继承进程级默认；显式指定时同模型不同旋钮独立常驻（缓存键区分）")
    def _op_motion_load(ckpt, motion, dtype="auto", offload="auto"):
        from app.main import models  # 惰性导入：插件扫描时 app.main 尚在初始化
        return ops.motion_load(models, ckpt, motion,
                               dtype=dtype, offload=offload)


def _register_vae_load(registry):
    @registry.register(
        "sd.vae.load",
        inputs={"name": "STRING", "dtype": "STRING"},
        outputs={"vae": "VAE"},
        description="Load VAE：单独加载 VAE 组件（MODELS_DIR 下 safetensors 单文件或 "
                    "diffusers 组件目录），输出可直接喂 sd.vae.decode/sd.vae.encode 替代管道内置 "
                    "VAE（外挂 vae-ft-mse 等提升解码质量）。dtype=auto/fp16/fp32，auto "
                    "默认 fp32（外挂 VAE 的意义即解码质量）；进同一 LRU 常驻管理")
    def _op_vae_load(name, dtype="auto"):
        from app.main import models  # 惰性导入：插件扫描时 app.main 尚在初始化
        key, _newly = models.load_vae(name, dtype)
        return {"vae": models.get(key)}


def _register_vae_encode(registry):
    @registry.register(
        "sd.vae.encode",
        inputs={"vae": "VAE", "image": "IMAGE"},
        outputs={"latent": "LATENT"},
        description="VAE Encode：PIL 图像 → latent（图生图入口，配 sd.sample 的 denoise<1 使用）")
    def _op_vae_encode(vae, image):
        return ops.vae_encode(vae, image)


def _register_vae_decode(registry):
    @registry.register(
        "sd.vae.decode",
        inputs={"vae": "VAE", "latent": "LATENT"},
        outputs={"image": "IMAGE"},
        description="VAE Decode：latent → PIL 图像")
    def _op_vae_decode(vae, latent):
        return ops.vae_decode(vae, latent)


def _register_vae_decode_video(registry):
    @registry.register(
        "video.vae.decode",
        inputs={"vae": "VAE", "latents": "LATENT", "num_frames": "INT",
                "decode_chunk_size": "INT", "force_fp32": "BOOL", "fps": "INT"},
        outputs={"video": "VIDEO"},
        description="VAE Decode（视频）：3D latent → VIDEO。force_fp32 防 Pascal fp16 "
                    "解码过曝/亮度漂移；decode_chunk_size 分块控制显存峰值（SVD 有效）")
    def _op_vae_decode_video(vae, latents, num_frames=0, decode_chunk_size=14,
                             force_fp32=True, fps=24):
        return ops.vae_decode_video(vae, latents, num_frames, decode_chunk_size,
                                    force_fp32, fps)


def _register_vae_encode_inpaint_masked(registry):
    @registry.register(
        "sd.vae.encode_inpaint_masked",
        inputs={"vae": "VAE", "image": "IMAGE", "mask": "IMAGE"},
        outputs={"latent": "LATENT"},
        description="Inpaint masked VAE Encode：先像素空间置黑 mask 区，再编码 latent")
    def _op_vae_encode_inpaint_masked(vae, image, mask):
        pipe, _ = ops.resolve_pipe(vae)
        if getattr(pipe, "mask_processor", None) is None:
            raise ValueError("sd.vae.encode_inpaint_masked 需要 inpaint 管道（缺 mask_processor）")
    
        width, height = image.size
        init_image = pipe.image_processor.preprocess(image, height=height, width=width)
        mask_condition = pipe.mask_processor.preprocess(mask, height=height, width=width)
        masked_image = init_image * (mask_condition < 0.5)
    
        device = ops.exec_device_of(pipe)
        masked_image = masked_image.to(device=device, dtype=pipe.vae.dtype)
        gen = torch.Generator(device=device).manual_seed(0)
        pipe.vae.enable_tiling()
        try:
            with torch.no_grad():
                if hasattr(pipe, "_encode_vae_image"):
                    latents = pipe._encode_vae_image(masked_image, generator=gen)
                else:
                    latents = (pipe.vae.encode(masked_image).latent_dist.sample(generator=gen)
                               * pipe.vae.config.scaling_factor)
        finally:
            pipe.vae.disable_tiling()
        latents = latents.to(dtype=torch.float16)
        print(f"[vae.encode-inpaint-masked] image={width}x{height} -> "
              f"latent={tuple(latents.shape)} mean={latents.float().mean().item():.4f}",
              flush=True)
        return {"latent": latents}


def register(registry):
    registry = _VersionedRegistry(registry, OP_VERSION)
    _register_checkpoint_loader(registry)
    _register_checkpoint_loader_inpaint(registry)
    _register_clip_text_encode(registry)
    _register_controlnet_load(registry)
    _register_detail_refine(registry)
    _register_embedding_load(registry)
    _register_empty_latent(registry)
    _register_ksampler(registry)
    _register_ksampler_inpaint(registry)
    _register_lora_loader(registry)
    _register_motion_loader(registry)
    _register_vae_load(registry)
    _register_vae_encode(registry)
    _register_vae_decode(registry)
    _register_vae_decode_video(registry)
    _register_vae_encode_inpaint_masked(registry)

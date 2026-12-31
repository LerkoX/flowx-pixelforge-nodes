#!/usr/bin/env python3
"""sync-common.py：把 _common/ 下的共享件分发到各节点目录（单一事实源）。

为什么需要：`flowx_client.py` 曾分裂成 3 个变体（有无 ensure_plugin、emit_preview
新旧签名），改协议字段时要逐目录改、极易漂移。现在唯一事实源放在 `_common/`，
各节点目录里的副本由本脚本生成；`check-bundle.py` 会校验"副本 == _common 版本"，
漂移即发布失败。

用法：
  python3 _tools/sync-common.py          # 分发（写各节点目录）
  python3 _tools/sync-common.py --check  # 只校验，不改文件（check-bundle 会调用）
"""
import hashlib
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

# ---------- F1 族版本戳（dev-plan §47）----------
# 算子身份 = 实现内容：族文件注册名统一加 "@<版本>" 后缀，版本 = 本文件内容 hash 前 12 位
# （计算时把 stamp 行归零，避免自引用；幂等，重复执行结果相同）。
# 效果：改过实现的族换名换文件 ⇒ 新旧版本在服务端并存、互不顶替；未改动的族跨版本同名。
STAMP_RE = re.compile(r'^OP_VERSION\s*=\s*"[0-9a-f]*"', re.M)
STAMP_ZERO = 'OP_VERSION = "000000000000"'


INLINE_RE = re.compile(
    r"# --- sync-common 内联点：[^\n]*\n"
    r"from (\w+) import \([^)]*\)\n"
    r"# --- 内联点结束 ---")

FAM_DIR = pathlib.Path(__file__).resolve().parent.parent / "_common" / "server_ops"


def inline_deps(text: str) -> str:
    """把族文件的 <dep> 内联标记展开为 dep 全文（与分发时完全一致）。

    供 check-ops 复用：版本戳是按**拼接后**文本算的，校验也必须拼后再算，
    否则有内联依赖的族会被误报「版本戳 ≠ 内容 hash」。
    """
    m = INLINE_RE.search(text)
    if not m:
        return text
    dep_name = m.group(1)
    dep_file = FAM_DIR / f"{dep_name}.py"
    if not dep_file.exists():
        raise SystemExit(
            f"✗ 内联依赖 {dep_name}.py 不存在于 _common/server_ops/")
    dep = dep_file.read_text()
    return (text[:m.start()]
            + f"# --- 以下为 {dep_name}.py 内联（sync-common 自动生成，勿改）---\n"
            + dep
            + "\n# --- 内联结束 ---\n"
            + text[m.end():])


def family_version(text: str) -> str:
    """由族文件内容算版本（stamp 行归零后取 sha256 前 12 位）。"""
    probe = STAMP_RE.sub(STAMP_ZERO, text, count=1)
    return hashlib.sha256(probe.encode("utf-8")).hexdigest()[:12]


def stamp_family(text: str, fam: str):
    """写回族版本戳。返回 (新文本, 版本)；缺 stamp 行则报错（F1 合同）。"""
    if not STAMP_RE.search(text):
        raise SystemExit(
            f"✗ 族文件 {fam} 缺 `OP_VERSION = \"...\"` 行（F1 合同，见 dev-plan §47）")
    ver = family_version(text)
    return STAMP_RE.sub(f'OP_VERSION = "{ver}"', text, count=1), ver

# 共享件 → 分发到的节点目录判定
def targets(name, node_dir):
    main = node_dir / "main.py"
    body = main.read_text() if main.exists() else ""
    if name == "flowx_client.py":
        return True                      # 所有节点都调推理服务/emit
    if name == "executor_base.py":
        return "executor_base" in body   # 只有声明用它的节点需要
    if name == "image_filters.py":
        return "image_filters" in body   # 只有 G5 滤镜族节点需要
    if name == "image_batch.py":
        return "image_batch" in body     # 批量 I/O 族（B5/52.2）
    if name == "image_montage.py":
        return "image_montage" in body   # 拼图节点（B5/52.2）
    if name == "minimax_api.py":
        return node_dir.name.startswith("mm-")  # MiniMax 云 API SDK 内核（原 flowx-minimax-nodes lib/）
    if name == "mm_image_probe.py":
        return "mm_image_probe" in body  # 云端图片素材探测（mm-image-load / mm-video-frames 共用）
    if name == "ark_api.py":
        # 火山方舟云 API SDK 内核（Seedance 视频 / Seedream 图片 / Seed Audio 音频）
        return node_dir.name.startswith(("seedance-", "seedream-", "seed-audio-", "ark-"))
    return False


# 节点目录发现（2026-12 起为 nodes/<分类>/<节点>/ 两层结构）。
# 节点身份 = flowx.json 的 name，与分类目录无关；分类只是物理归组。
def node_dirs():
    """返回 {节点目录名: 节点目录路径}（目录名 == flowx.json name）。"""
    out = {}
    for fj in sorted(ROOT.glob("nodes/*/*/flowx.json")):
        d = fj.parent
        if d.name in out:
            raise SystemExit(f"✗ 节点目录重名：{out[d.name]} 与 {d}（目录名必须全局唯一）")
        out[d.name] = d
    return out


# 算子族文件（_common/server_ops/<族>.py）→ 成员节点的 server_op.py。
# 同族多算子共享 helper，单文件上传机制下同族同文件可避免跨文件重名 409；
# 集中放 _common 由本脚本分发，防多副本漂移（同 flowx_client 教训）。
OP_FAMILIES = {
    "cond_latent.py": ["cond-average", "cond-combine", "cond-set-area",
                       "latent-composite", "latent-set-noise-mask",
                       "latent-upscale", "cond-timestep-range",
                       "cond-pack", "cond-concat"],
    # 四算子族（canny/depth/openpose/face）：与历史服务端已上传的 preprocess_canny.py
    # 同内容 ⇒ hash 命中不重传
    "preprocess.py": ["preprocess-canny", "preprocess-depth",
                      "preprocess-openpose", "preprocess-face"],
    "flashvsr.py": ["video-flashvsr"],
    # MiniMax-H3-Image（图像版：T2I + 多图编辑，33.1B DiT 6 步 PDD 蒸馏）
    "minimax_h3_image.py": ["h3img-transformer-load", "h3img-te-load",
                            "h3img-vae-load", "h3img-pipe", "h3img-gen"],
    # 本地 TTS（CosyVoice3，零云 API）：文本→语音
    "local_tts.py": ["local-tts"],
    # 驱动视频规格修整（H3/Viggle 硬约束：17n+5 / 5~15s / 精确宽高比）
    "image_io.py": ["load-image"],
    "video_trim.py": ["video-trim"],
    # G7 预处理器族（7 算子）：独立文件 ⇒ 上传名 preprocess_<op>.py 不与三算子族撞车
    "preprocess_g7.py": ["preprocess-anyline", "preprocess-lineart",
                         "preprocess-softedge", "preprocess-scribble",
                         "preprocess-mlsd", "preprocess-normal",
                         "preprocess-shuffle"],
    "ipadapter.py": ["ipadapter-load", "ipadapter-apply", "clip-vision-load"],
    "flux.py": ["flux-clip-encode", "flux-detail-refine", "flux-dual-clip-load",
                "flux-empty-latent", "flux-sampler", "flux-unet-load",
                "flux-vae-decode", "flux-vae-encode", "flux-vae-load", "flux-kontext-edit"],
    "instantid.py": ["instantid-apply", "instantid-face-analyze",
                     "face-mask", "face-similarity"],
    "upscale.py": ["upscale-model-load", "upscale-model-apply"],
    # H3 latent 神经放大（LBH-123 2D）：一采 latent → 空间放大 → 二采直连
    "h3_upscaler.py": ["h3-latent-upscale"],
    # SD1.x/SDXL 核心链路族（16 节点，2026-12-12 从裸名插件收编）
    "sd.py": ["checkpoint-loader", "checkpoint-loader-inpaint",
              "clip-text-encode", "controlnet-load", "detail-refine",
              "embedding-load", "empty-latent", "ksampler",
              "ksampler-inpaint", "lora-loader", "motion-loader",
              "vae-load", "vae-encode", "vae-decode", "vae-decode-video",
              "vae-encode-inpaint-masked"],
    # SD3.5 链路族（5 节点，同上收编）
    "sd3.py": ["sd3-clip-encode", "sd3-empty-latent", "sd3-sampler",
               "sd3-vae-decode", "sd3-vae-encode"],
    # FLUX 扩展族（5 节点；主链路仍在 flux.py）
    "flux_extra.py": ["flux-controlnet-load", "flux-lora-load",
                      "flux-mask-refine", "flux-pulid-face", "flux-redux-apply"],
    "pose_gate.py": ["pose-gate"],
    "tripo_sr.py": ["tripo-sr"],
    "zero123.py": ["zero123"],
    "video_enhance.py": ["video-enhance"],
    # 光斑投影族（gobo）：底图+受光区+图案 → 叠加光斑（PIL+numpy，无需 GPU）
    "light_project.py": ["light-project"],
    # G1 抠图族（B2，dev-plan §48）：BiRefNet 抠图（变换沿 refine/composite 走节点侧 PIL）
    "matting.py": ["matting-birefnet"],
    # G6 人脸修复族（B2，dev-plan §48）：spandrel GFPGAN/RestoreFormer + insightface 检测
    "face_restore.py": ["face-restore"],
    # G2 分割族（B3，dev-plan §49）：SAM1 点/框/自动分割 + GroundingDINO 文本检测
    "seg.py": ["sam-load", "sam-segment", "sam-auto-segment",
               "grounding-dino-load", "grounding-detect", "mask-ops",
               "image-person-mask"],
    # G4 分块重绘超分族（B3，dev-plan §49）：切片规划（纯计算）+ 逐块重绘与接缝融合
    "tiled.py": ["tiled-upscale-plan", "tiled-upscale-apply"],
    # G8 上色族（B4，dev-plan §50）：DDColor（装载预热 + 上色推理）
    "colorize.py": ["colorize-load", "colorize"],
    # G9 重打光族（B4，dev-plan §50）：IC-Light（装载预热 + 重打光推理）
    "iclight.py": ["iclight-load", "iclight"],
    # G11 换装族（B6，dev-plan §52）：CatVTON（装载 + 真换装推理；FLUX/Redux 那条路
    # 只能融合旧衣服与参考图，见 §52 实测）
    "vton.py": ["catvton-load", "catvton-tryon"],
    # 人像美化族（九宫格 v2）：裁方 + 美白磨皮 + 大眼瘦脸（68 关键点 + IDW 位移场）
    "beautify.py": ["beautify-batch", "grid-picker"],
    "video_sample.py": ["video-gen", "video-sample-latent"],
    # MiniMax-H3 联合视频+音频：组件装配四节点 + 文本编码 + 生成，共享同族文件
    "minimax_h3.py": ["minimax-h3-sample",
                      "minimax-h3-decode", "h3-text-encode",
                      "minimax-h3-transformer-load", "minimax-h3-te-load",
                      "minimax-h3-vae-load", "minimax-h3-pipe",
                      "minimax-h3-lora-load",
                      "minimax-h3-fun-control-load",
                      "minimax-h3-fun-control-apply"],
    # G12 视频流（P2 视频到视频）：视频 I/O（load/to_frames/encode）+ v2v
    # （repaint 逐帧重绘 / sample_v2v 原生 v2v）。五节点共享同族文件：
    # 解码 helper 只有一份，都注册同 5 个算子（同内容=同文件=幂等上传）。
    "video_flow.py": ["load-video", "video-to-frames", "frames-to-video",
                      "video-repaint", "video-v2v"],
    # SAM3 视频人物遮罩（文本检测+全片追踪）：人物替换 inpaint_mask 选区件
    "video_mask.py": ["video-person-mask", "video-depth",
                      "video-pose-mask", "video-bg-erase"],
    # 视频级 SD 修脸（FaceDetailer 式）：逐帧 YOLO 检测 + 低 denoise img2img
    # + 检测框时序平滑 + 可选 ControlNet tile 锁轮廓
    "sd_face.py": ["video-face-detail"],
    # H3 脸部修复（PixelAI FaceFix 路线）：脸部追踪裁切放大 → H3 ref2va
    # 裁片重绘（走 minimax.h3.gen inpaint）→ 羽化回贴（音轨透传）
    "video_face.py": ["video-face-crop", "video-face-stitch", "video-flow-lock"],
    # BrushNet / PowerPaint 族（SD1.x 局部重绘）：vendor BrushNetModel +
    # hook 块内注入（纯插件层），task prompt 文本编码
    "brushnet.py": ["brushnet-load", "brushnet-apply", "ksampler-brushnet",
                    "clip-text-encode-task"],
    # Wan 视频族（通义万相）：组件装配 + 文本编码 + 生成 + animate/vace
    "wan.py": ["wan-gen", "wan-text-encode", "wan-animate", "wan-animate2",
               "wan-vace",
               "wan-vace-standalone",
               "wan-transformer-load", "wan-te-load", "wan-vae-load",
               "wan-image-encoder-load", "wan-pipe",
               "wan-lora-load", "wan-te-cache",
           ],
    # Qwen-Image 图像族（通义千问 20B T2I）：组件装配 + 生成
    "qwen_image.py": ["qwen-image-transformer-load", "qwen-image-te-load",
                      "qwen-image-vae-load", "qwen-image-pipe",
                      "qwen-image-gen"],
    # MOSS-Image 图像族（OpenMOSS 5B 单流 DiT：T2I + i2i + Edit LoRA）：组件装配 + 生成
    "moss_image.py": ["moss-image-transformer-load", "moss-image-te-load",
                      "moss-image-vae-load", "moss-image-pipe",
                      "moss-image-gen"],
    # tela 族（sfumato-ai/tela 裸金属 C++/CUDA H3 引擎 sidecar）：serve 生命周期
    # 管理 + 生成 + 编辑 + RefMod + 超分 + 显存释放，六节点共享同族文件
    "tela.py": ["tela-load", "tela-gen", "tela-free", "tela-refmod",
                "tela-upscale", "tela-edit", "tela-stop"],
    # MAGI-2 音视频模型族（sidecar + 外部引擎账本）：load / gen / free / stop
    "magi2.py": ["magi2-load", "magi2-gen", "magi2-free", "magi2-stop"],
}


def main():
    check = "--check" in sys.argv
    drift, wrote = [], 0
    sources = sorted(p for p in (ROOT / "_common").glob("*.py"))
    node_index = node_dirs()
    nodes = sorted(node_index.values())
    for src in sources:
        want = src.read_text()
        for node in nodes:
            if not targets(src.name, node):
                continue
            dst = node / src.name
            if not dst.exists() or dst.read_text() != want:
                if check:
                    drift.append(str(dst.relative_to(ROOT)))
                else:
                    dst.write_text(want)
                    wrote += 1
    # 算子族分发：_common/server_ops/<族>.py → 成员节点 server_op.py
    # 分发前先按内容打版本戳（F1：算子名 = <基名>@<族内容 hash12>）
    #
    # 依赖内联（2026-11-08 起）：族文件可写
    #   # --- sync-common 内联点：<dep> 通用件（分发时拼接，勿手动复制）---
    #   from <dep> import (...)
    #   # --- 内联点结束 ---
    # <dep>.py 须存在于 _common/server_ops/（如 comfy_quant.py——ComfyUI 量化
    # 格式通用适配层，非算子族不进 OP_FAMILIES）。分发时把 <dep> 全文内联到
    # 标记处（插件上传是单文件机制），版本戳按**拼接后**文本计算；源文件保留
    # import 标记保持可编辑，只同步 OP_VERSION 行。
    fam_dir = ROOT / "_common" / "server_ops"

    versions = {}
    for fam in sorted(OP_FAMILIES):
        src = fam_dir / fam
        text = src.read_text()
        inlined = inline_deps(text)
        stamped, ver = stamp_family(inlined, fam)
        versions[fam] = ver
        # 源文件只同步版本戳行（保留 import 标记）
        stamped_src = STAMP_RE.sub(f'OP_VERSION = "{ver}"', text, count=1)
        if stamped_src != text:
            if check:
                drift.append(f"_common/server_ops/{fam}（版本戳过期"
                             f"：应为 {ver}）")
            else:
                src.write_text(stamped_src)
                wrote += 1
    for fam, members in sorted(OP_FAMILIES.items()):
        src = fam_dir / fam
        want = inline_deps(src.read_text())
        for member in members:
            if member not in node_index:
                raise SystemExit(f"✗ OP_FAMILIES[{fam}] 成员 {member} 找不到节点目录")
            dst = node_index[member] / "server_op.py"
            if not dst.exists() or dst.read_text() != want:
                if check:
                    drift.append(str(dst.relative_to(ROOT)))
                else:
                    dst.write_text(want)
                    wrote += 1
    if check:
        if drift:
            print(f"✗ 共享件漂移（{len(drift)} 个）：{drift[:5]}"
                  f"{' ...' if len(drift) > 5 else ''}")
            print("  修复：python3 _tools/sync-common.py")
            return 1
        print("✓ 共享件一致（_common → 各节点目录）")
        return 0
    print(f"✓ 已同步共享件：写入 {wrote} 个文件（源：{', '.join(p.name for p in sources)}"
          f" + server_ops 族文件 {len(OP_FAMILIES)} 个）")
    print("  族版本戳：" + ", ".join(f"{k}@{v}" for k, v in sorted(versions.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())

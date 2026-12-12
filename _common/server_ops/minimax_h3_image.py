"""MiniMax-H3-Image 算子族：MiniMax H3 家族图像生成/编辑（33.1B DiT）。

随节点包自注册（与 minimax_h3 / qwen_image / wan 同款模式）。

模型事实（对拍 diffusers 0.43.0 modular_pipelines/minimax_h3_image +
Comfy-Org/MiniMax-H3-Image safetensors header + MiniMaxAI 官方 README）：
- DiT 33.1B：H3 架构去音频支路，50 层 / hidden 5376 / 56 头 / FFN 14336 /
  3D RoPE / token_refiner 2 层；**6 步 PDD 蒸馏**（pdd_proj_out 6 个输出头，
  固定 sigma 网格 1.0→0.232，无 CFG 无 negative prompt）
- 图像 VAE：CNN 编码器（H3 视频编码器跑单帧）+ 2D ViT 解码器（24 层），
  16× 空间压缩 / 24 latent 通道 / patch 2 → 宽高须 32 的倍数；
  ImageNet 归一化像素约定（不是 [-1,1]）；**tiling 默认开**（16MP 解码靠它）
- TE = H3 视频同款 Qwen3-VL 截断版（读 hidden_states[50]，与视频同一
  权重文件，本族复用视频的 int8 加载口径）
- 原生 ~16MP（4096×4096，有效 4~20MP）；min_generation_area 默认 4MP
  （小图自动放大画布生成再缩回）；编辑模式最多 16 张参考图（<Picture N>）

权重路线（24GB 卡 + 64GB 内存的唯一可行解）：
- Comfy-Org `minimax_h3_image_pruned_int8_convrot.safetensors`（20.98GB）
  ——int8_convrot 动态推理（comfy_quant 通用件，Hadamard 逆旋转已内置）
- **pruned = adaln curves**：adaln_t_table [1025,8] 查找表替代 time_embedder，
  所有 adaln_proj 是 8 维输入且**不过 SiLU**（与 H3 视频 pruned 同构，
  `_enable_adaln_curves` 从视频族移植，逐字对齐 ComfyUI use_adaln_curves）
- PDD 头：checkpoint 里 `final_layer.video_out` [576,5376] 是 6 头堆叠
  （96×6），加载时拆成 diffusers 的 pdd_proj_out.0~5（fp32 岛，官方
  `_keep_in_fp32_modules` 含 pdd_proj_out）
- VAE：Comfy fp16 单文件（1.17GB）→ LDM→diffusers 键映射（encoder.down.
  N.block.M→down_blocks.N.resnets.M、nin_shortcut→conv_shortcut、to_qkv
  拆分、ff.w1 [gate;value]→[value;gate] 交换进 ff.net.0.proj、
  x_embedder→proj_in；decoder.mask_token 是 Comfy 私货，丢弃）
- TE：复用 `/models/minimax-h3/text_encoders/qwen3vl_32b_minimax_h3_
  int8_convrot.safetensors`（与视频同文件，已验证）

内存/显存相位（3090 24GB + 64GB 实测预算）：
- transformer int8 ≈21GB + TE int8 ≈27GB + VAE fp32 ≈2.3GB ≈ 50GB RAM
  （sequential offload 后显存仅单层+激活数 GB）
- 默认出图 2048×2048（4MP，ComfyUI 官方给小卡的建议档）；16MP 序列
  16k+ token 激活巨大，24GB 需实测（画布 32 对齐）

算子（拆分式，与 H3 视频拆分版同粒度）：
- minimax.h3img.transformer_load / te_load / vae_load → 组件对象
- minimax.h3img.pipe(transformer, text_encoder, vae) → MODEL
  （MiniMaxH3ImageModularPipeline，sample_sigmas 自动带 PDD 网格）
- minimax.h3img.gen(model, prompt, image/images, width, height, seed)
  → IMAGE + seed。不给参考图 = T2I；给 1~16 张 = 编辑（prompt 里
  用 <Picture 1> <Picture 2> ... 引用，顺序即编号）

权重布局（H3IMG_DIR，默认 /models/minimax-h3-image；全部共享盘软链）：
- diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors
- text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors
- vae/minimax_h3_image_vae_fp16.safetensors
- processor/ tokenizer/（官方 Qwen3-VL 小件）
- config/{transformer,vae,scheduler}/config.json（官方 diffusers 口径）
"""

import os
import time

# --- sync-common 内联点：comfy_quant 通用件（分发时拼接，勿手动复制）---
from comfy_quant import (_materialize_mixed, _sequential_offload,
                         _split_quant_sd)
# --- 内联点结束 ---

OP_VERSION = "8633fcdfc40a"
OP_FAMILY = "minimax_h3_image"  # 必须等于本文件 stem（gate J 校验）

H3IMG_DIR = os.environ.get("MINIMAX_H3_IMAGE_DIR", "/models/minimax-h3-image")
H3IMG_CONFIG_DIR = os.environ.get(
    "MINIMAX_H3_IMAGE_CONFIG_DIR", os.path.join(H3IMG_DIR, "config"))
# TE 的 Qwen3VL config 复用 H3 视频版（同一截断版 checkpoint，config 相同）
H3_CONFIG_DIR = os.environ.get(
    "MINIMAX_H3_CONFIG_DIR", "/var/lib/flowx-inference/models/minimax-h3-config")

# PDD 网格兜底（checkpoint __metadata__.config.transformer.pdd_sigmas
# 是权威来源；读不到时用官方发布值——与 pdd_config.json 逐位一致）
_PDD_SIGMAS_DEFAULT = [1.0, 0.9675236940383911, 0.8875485062599182, 0.75,
                       0.5327739119529724, 0.23200887441635132, 0.0]


class _VersionedRegistry:
    """包装注册表：族内注册名一律带上版本后缀。"""

    def __init__(self, inner, version):
        self._inner = inner
        self._version = version

    def register(self, name, inputs, outputs, description=""):
        return self._inner.register(f"{name}@{self._version}", inputs, outputs,
                                    description)


# ---------------------------------------------------------------------------
# 公共 helper（与其他族同款语义，保持各族一致）
# ---------------------------------------------------------------------------

def _models():
    from app.main import models
    return models


def _register(key, obj, est_bytes, arch, offload_mode="none",
              vram_bytes=None):
    """注册常驻对象（走 model_manager.register_external 统一口径）。

    est_bytes 是**权重体积**，不是显存需求：sequential offload 时权重在
    CPU、显存峰值只是「最大单层 + 激活」（33B 不能按 66GB 显存估算）。
    """
    models = _models()
    reg = getattr(models, "register_external", None)
    if reg is not None:
        return reg(key, obj, weights_bytes=est_bytes, arch=arch,
                   offload_mode=offload_mode, vram_bytes=vram_bytes)
    with models._lock:  # 旧服务端兜底
        models._evict_if_needed(est_bytes)
        models._pipes[key] = obj
        models._archs[key] = arch
        models._sizes[key] = est_bytes
        models._last_used[key] = time.time()
    return obj


def _require_file(path, what):
    if not os.path.exists(path):
        raise ValueError(f"minimax-h3-image: 缺 {what}（{path}）")
    return path


def _size(p):
    if not p:
        return 0
    if os.path.isdir(p):
        return sum(os.path.getsize(os.path.join(dp, f))
                   for dp, _, fs in os.walk(p) for f in fs)
    return os.path.getsize(p) if os.path.isfile(p) else 0


def _resolve(subdir, name, default=""):
    """H3IMG_DIR 下解析权重路径：支持绝对路径、裸名、缺省值。"""
    name = (name or "").strip() or default
    if not name:
        return ""
    if os.path.isabs(name):
        return name
    cand = os.path.join(H3IMG_DIR, subdir, name)
    if os.path.exists(cand):
        return cand
    cand = os.path.join(H3IMG_DIR, name)
    if os.path.exists(cand):
        return cand
    return os.path.join(H3IMG_DIR, subdir, name)  # 让 _require_file 报错


def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _ExecDeviceSentinel:
    """sequential offload 后的执行设备哨兵（与 qwen/wan 同款）。

    diffusers 靠组件 _hf_hook.execution_device 推断执行设备；没有它会
    回落 cpu → 输入留 cpu 撞已上卡权重（exec 2358 真机实证：
    norm_out 的 scale.index_select(0, timestep_indices) cpu/cuda 冲突）。
    注意哨兵不带 pre_forward——encoders.py 会手动触发
    hook.pre_forward（若有），我们的逐层 hook 挂在层上不需要它。
    """

    execution_device = "cuda"


_EXEC_DEV_PATCHED = False


def _ensure_exec_device_robust():
    """ModularPipeline._execution_device 兜底（与 H3 视频族同款补丁）。

    不带 accelerate group-offload hook 的模块上官方 property 抛
    AttributeError（契约只声明 ValueError）→ 属性访问转 __getattr__ 表现为
    “对象没这个属性”。只加兜底：group offload 场景仍走官方分支。
    全局哨兵与视频族共享（谁先挂载都算数，逻辑一致）。
    """
    global _EXEC_DEV_PATCHED
    if _EXEC_DEV_PATCHED:
        return
    try:
        from diffusers.modular_pipelines.modular_pipeline import (
            ModularPipeline)
    except Exception:  # noqa: BLE001
        return
    # 视频族已挂过（哨兵名相同）——它的补丁与本函数逻辑一致，不重复挂
    try:
        import sys
        vh3 = sys.modules.get("minimax_h3")
        if vh3 is not None and getattr(vh3, "_EXEC_DEV_PATCHED", False):
            _EXEC_DEV_PATCHED = True
            return
    except Exception:  # noqa: BLE001
        pass
    orig = ModularPipeline.__dict__.get("_execution_device")
    if not isinstance(orig, property):
        return

    def _robust(self):
        try:
            return orig.fget(self)
        except Exception:  # noqa: BLE001
            import torch
            for m in getattr(self, "components", {}).values():
                if isinstance(m, torch.nn.Module):
                    for p in m.parameters():
                        return p.device
            return torch.device(
                "cuda" if torch.cuda.is_available() else "cpu")

    ModularPipeline._execution_device = property(_robust)
    _EXEC_DEV_PATCHED = True
    print("[h3img] _execution_device 兜底已挂载", flush=True)


# ---------------------------------------------------------------------------
# adaln curves（pruned checkpoint 结构适配，从 H3 视频族移植，逐字同口径）
# ---------------------------------------------------------------------------

def _enable_adaln_curves(model, grid=1025, curve_dim=8):
    """Comfy-Org pruned（adaln curves）checkpoint 结构适配。

    pruned 格式把全模型的时间嵌入换成 (grid, curve_dim) 查找表：
    t∈[0,1] → 表行线性插值 → 所有 adaln 投影直接消费 curve_dim 维向量
    且**不再过 SiLU**（表值已是曲线终值）。与 ComfyUI 的
    use_adaln_curves 分支逐字一致（comfy/ldm/minimax/model.py）。
    图像版 diffusers 类的 time_proj/time_embedder/adaln_proj/norm_out
    命名与视频版相同（官方 Copied from），patch 逻辑原样适用。
    """
    import types

    import torch
    import torch.nn as nn

    model.register_buffer(
        "adaln_t_table",
        torch.zeros(grid, curve_dim, dtype=torch.float32))
    owner = model

    class _CurveEmbed(nn.Module):
        """t∈[0,1] → lerp(table[i0], table[i0+1])（ComfyUI 逐字复刻）。"""

        def __init__(self):
            super().__init__()
            # get_parameter_dtype 需要至少一个参数
            self.dummy = nn.Parameter(torch.zeros((), dtype=torch.float32),
                                      requires_grad=False)

        def forward(self, t):
            table = owner.adaln_t_table
            pos = (t.detach().to(torch.float32).clamp(0.0, 1.0)
                   * (table.shape[0] - 1))
            i0 = pos.floor().long().clamp(max=table.shape[0] - 2)
            frac = (pos - i0.to(pos.dtype)).unsqueeze(-1)
            return torch.lerp(table[i0], table[i0 + 1], frac)

    model.time_proj = nn.Identity()
    model.time_embedder = _CurveEmbed()

    def _patch_adaln(mod):
        """adaln 投影：输入维度换 curve_dim，forward 去掉 SiLU。"""
        lin = mod.linear
        mod.linear = nn.Linear(curve_dim, lin.out_features,
                               bias=lin.bias is not None)

        def _fwd(self, temb):
            out = self.linear(temb.to(self.linear.weight.dtype))
            out = out.view(-1, 6 * self.hidden_size)
            return out.chunk(6, dim=-1)

        mod.forward = types.MethodType(_fwd, mod)

    for blk in model.transformer_blocks:
        _patch_adaln(blk.adaln_proj)

    # norm_out（MiniMaxH3ImageAdaLayerNormOut）：linear 换 8 输入 + 去 SiLU
    no = model.norm_out
    lin = no.linear
    no.linear = nn.Linear(curve_dim, lin.out_features,
                          bias=lin.bias is not None)

    def _norm_out_fwd(self, hidden_states, temb, timestep_indices):
        shift, scale = self.linear(
            temb.to(self.linear.weight.dtype)).chunk(2, dim=-1)
        hidden_states = self.norm(hidden_states)
        return (hidden_states
                * (1.0 + scale.index_select(0, timestep_indices))
                + shift.index_select(0, timestep_indices))

    no.forward = types.MethodType(_norm_out_fwd, no)
    print(f"[h3img] adaln curves 模式启用（grid={grid} "
          f"curve_dim={curve_dim}，pruned checkpoint）", flush=True)


# ---------------------------------------------------------------------------
# transformer：int8_convrot 单文件 → MiniMaxH3ImageTransformer2DModel
# ---------------------------------------------------------------------------

def _read_pdd_meta(path):
    """读 safetensors __metadata__.config.transformer 的 pdd 配置。

    Comfy-Org pruned 单文件把 pdd_steps/pdd_sigmas 写在 metadata 里
    （ComfyUI 的 MiniMaxH3ImageModelSampling 从这里取网格）。"""
    import json as _json
    import struct

    try:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = _json.loads(f.read(n))
        meta = hdr.get("__metadata__") or {}
        cfg = meta.get("config")
        if isinstance(cfg, str):
            cfg = _json.loads(cfg)
        tr = (cfg or {}).get("transformer") or {}
        return tr.get("pdd_steps"), tr.get("pdd_sigmas")
    except Exception as e:  # noqa: BLE001 - metadata 缺失不致命
        print(f"[h3img] pdd metadata 读取失败（用官方默认网格）: {e}",
              flush=True)
        return None, None


def _build_transformer(path, dtype):
    """int8 pruned checkpoint → 键映射 → meta 实例化 → 量化层
    _Int8DequantLinear 替换（int8 常驻，~21GB）。

    与视频族 `_build_transformer` 同流程，两处图像特有差异：
    ① PDD 头拆分：final_layer.video_out [6*96, 5376] → pdd_proj_out.0~5
    ② 无 audio 支路（audio_patch_proj/audio_out 本就不在文件里）
    """
    import torch
    from diffusers import MiniMaxH3ImageTransformer2DModel
    from diffusers.loaders.single_file_utils import (
        convert_minimax_h3_transformer_checkpoint_to_diffusers)

    t0 = time.time()
    cfg = MiniMaxH3ImageTransformer2DModel.load_config(
        os.path.join(H3IMG_CONFIG_DIR, "transformer", "config.json"))
    n_heads_cfg = int(cfg.get("num_pdd_heads", 6))
    base, scales, convrot = _split_quant_sd(path)
    print(f"[h3img] transformer 读盘 {len(base)} keys "
          f"（量化 {len(scales)} 层，convrot {len(convrot)} 层）"
          f"{time.time()-t0:.1f}s", flush=True)

    # pruned（adaln curves）检测：有 adaln_t_table 即 curve 格式
    _curve_table = base.pop("adaln_t_table", None)
    if _curve_table is None:
        raise ValueError(
            "minimax-h3-image: 不是 pruned checkpoint（缺 adaln_t_table）——"
            "本算子只支持 Comfy-Org pruned int8_convrot 单文件；"
            "官方 bf16 66GB 在 64GB 内存机上不可行，未做支持")
    # time_embedder 权重在 curve 模式下不参与前向 → 丢弃防误配
    for _k in [k for k in base if k.startswith("time_embedder.")]:
        base.pop(_k)
    print(f"[h3img] pruned checkpoint：adaln_t_table "
          f"{tuple(_curve_table.shape)}，time_embedder 权重已跳过", flush=True)

    # PDD 头拆分：final_layer.video_out [n_heads*patch_dim, hidden] fp32
    # 堆叠 → pdd_proj_out.{0..n-1}（diffusers 是 ModuleList 独立头）。
    # ⚠️ Comfy 堆叠语义**不是** 6 个独立头（exec 2360 马赛克根因，
    # 读 comfy/ldm/minimax/model.py _pdd_head 实锤）：
    #   row block 0 是完整头，后续块是**偏移量**——步 i 的有效头：
    #   i=0 → rows[0]；i≥1 → rows[0] + rows[i]（dt 加权退化为系数 1）
    # diffusers 的 pdd_proj_out[i] 是独立完整头 → 转换时必须把
    # rows[0] 加回到 rows[i]（bias 同规则），否则步 1~5 用的全是
    # 偏移量 → 输出色块马赛克（色调对、块内纹理对、无形状）。
    pdd_sd = {}
    vw = base.pop("final_layer.video_out.weight", None)
    vb = base.pop("final_layer.video_out.bias", None)
    if vw is None or vb is None:
        raise ValueError("minimax-h3-image: checkpoint 缺 "
                         "final_layer.video_out（PDD 头）")
    patch_dim = int(cfg["in_channels"])
    for p in cfg["patch_size"]:
        patch_dim *= int(p)
    if vw.shape[0] % patch_dim != 0:
        raise ValueError(
            f"minimax-h3-image: video_out 行数 {vw.shape[0]} 不是 "
            f"patch_dim {patch_dim} 的整数倍")
    n_heads = vw.shape[0] // patch_dim
    if n_heads != n_heads_cfg:
        print(f"[h3img] ⚠️ PDD 头数 {n_heads} 与 config "
              f"num_pdd_heads={n_heads_cfg} 不符——以 checkpoint 为准"
              f"（config 将覆盖）", flush=True)
        cfg["num_pdd_heads"] = n_heads
    for i in range(n_heads):
        w_i = vw[i * patch_dim:(i + 1) * patch_dim]
        b_i = vb[i * patch_dim:(i + 1) * patch_dim]
        if i > 0:
            w_i = w_i + vw[:patch_dim]
            b_i = b_i + vb[:patch_dim]
        pdd_sd[f"pdd_proj_out.{i}.weight"] = w_i.contiguous()
        pdd_sd[f"pdd_proj_out.{i}.bias"] = b_i.contiguous()
    del vw, vb
    print(f"[h3img] PDD 头拆分：video_out → pdd_proj_out.0~{n_heads - 1} "
          f"（rows[0] 偏移加回，每头 [{patch_dim}, "
          f"{cfg['hidden_size']}] fp32）", flush=True)

    # 官方视频转换函数复用：键映射规则（token_refiner/condition_proj/
    # video_patch_proj/qkv 拆分/gated FF 交换/rope 丢弃）与图像 checkpoint
    # 完全同构（图像键集是它的子集，audio 键本就不存在）。
    merged = dict(base)
    merged.update({k + "_scale": s for k, s in scales.items()})
    converted = convert_minimax_h3_transformer_checkpoint_to_diffusers(
        merged, cfg)
    del base, scales, merged
    scale_sd = {k[:-len("_scale")]: converted.pop(k)
                for k in list(converted.keys()) if k.endswith("_scale")}
    base_sd = converted

    # scale 平行变形 ①：QKV 三分（与 weight 的 chunk(3) 同布局）
    for k in list(scale_sd.keys()):
        if ".attn.qkv_proj.weight" in k:
            s = scale_sd.pop(k)
            q, kk, v = s.chunk(3, dim=0)
            prefix = k.replace(".attn.qkv_proj.weight", "")
            scale_sd[f"{prefix}.attn.to_q.weight"] = q.contiguous()
            scale_sd[f"{prefix}.attn.to_k.weight"] = kk.contiguous()
            scale_sd[f"{prefix}.attn.to_v.weight"] = v.contiguous()
    # scale 平行变形 ②：gated FF 两半交换（[gate;value]→[value;gate]）
    for k in list(scale_sd.keys()):
        if ".ff.net.0.proj.weight" in k:
            s = scale_sd[k]
            gate, value = s.chunk(2, dim=0)
            scale_sd[k] = torch.cat([value, gate], dim=0).contiguous()
    # convrot 平行变形：只改名/拆分（groupsize 是标量，不随数值变形）
    convrot_sd = {}
    for k, g in convrot.items():
        nk = k
        if nk.startswith("blocks."):
            nk = nk.replace("blocks.", "transformer_blocks.", 1)
        for old, new in (("token_refiner.blocks.", "token_refiner.refiner_blocks."),
                         (".attn.out_proj.", ".attn.to_out.0."),
                         (".mlp.fc1.", ".ff.net.0.proj."),
                         (".mlp.fc2.", ".ff.net.2.")):
            nk = nk.replace(old, new)
        if ".attn.qkv_proj.weight" in nk:
            prefix = nk.replace(".attn.qkv_proj.weight", "")
            for sub in ("to_q", "to_k", "to_v"):
                convrot_sd[f"{prefix}.attn.{sub}.weight"] = g
        else:
            convrot_sd[nk] = g
    del convrot
    print(f"[h3img] transformer 转换完成 {time.time()-t0:.1f}s", flush=True)

    # adaln 投影 dtype 统一 fp32（exec 2359 真机实证）：checkpoint 里
    # adaln_proj.linear.weight 是 F16 而 bias 是 BF16——assign 物化不 cast
    # （assign=True 是替换），F.linear 直接报 "BFloat16 and Half"。
    # ComfyUI curve 模式官方口径就是 adaln_dtype=torch.float32
    # （comfy/ldm/minimax/model.py：curve = {"adaln_dtype": fp32 ...}）——
    # 权重/bias 统一 fp32，temb（curve 表插值 fp32）零 cast 直进，精度最好。
    n_adaln = 0
    for k in list(base_sd.keys()):
        if ".adaln_proj.linear." in k or k.startswith("norm_out.linear."):
            if base_sd[k].dtype != torch.float32:
                base_sd[k] = base_sd[k].float()
                n_adaln += 1
    print(f"[h3img] adaln 投影 {n_adaln} 个 tensor 统一 fp32（curve 模式"
          f"官方口径）", flush=True)

    with torch.device("meta"):
        model = MiniMaxH3ImageTransformer2DModel.from_config(cfg)
    _enable_adaln_curves(model, grid=int(_curve_table.shape[0]),
                         curve_dim=int(_curve_table.shape[1]))
    base_sd["adaln_t_table"] = _curve_table.to("cpu")
    base_sd.update(pdd_sd)
    del pdd_sd
    n_q, missing = _materialize_mixed(model, base_sd, scale_sd,
                                      "h3img-transformer",
                                      convrot_sd=convrot_sd)
    del base_sd, scale_sd, convrot_sd
    if missing:
        raise ValueError(f"h3img transformer 缺权重 {len(missing)} 项："
                         f"{missing[:5]}")
    model.eval()
    print(f"[h3img] transformer ready（int8 动态 {n_q} 层）"
          f" {time.time()-t0:.1f}s", flush=True)
    return model


# ---------------------------------------------------------------------------
# 文本编码器：Qwen3-VL 截断版（与 H3 视频同一权重/同一加载口径）
# ---------------------------------------------------------------------------

def _te_config_dir():
    """Qwen3VL config 目录：优先本族 config，回退 H3 视频的（同一 TE）。

    视频的 config 在 minimax-h3-config/FL2VA/text_encoder（真机布局，
    2026-12-12 exec 2357 实证）——两级都要试。"""
    cands = (os.path.join(H3IMG_CONFIG_DIR, "text_encoder"),
             os.path.join(H3_CONFIG_DIR, "text_encoder"),
             os.path.join(H3_CONFIG_DIR, "FL2VA", "text_encoder"))
    for d in cands:
        if os.path.isdir(d):
            return d
    raise ValueError(
        f"minimax-h3-image: 缺 TE config 目录（已试 {', '.join(cands)}）")


def _build_text_encoder(path, dtype):
    """Qwen3VL-32B 截断版加载（从 H3 视频族逐字移植，注释保留原始考据）。

    量化层 int8 动态推理（~27GB 常驻），非量化层原精度直载。
    截断版三处适配：①按文件实际层数覆盖 config ②final norm 置
    Identity（hidden_states[50] 需 pre-norm 语义）③config 层数改回
    51 过 diffusers 的硬校验。
    """
    import torch
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    t0 = time.time()
    cfg = Qwen3VLConfig.from_pretrained(_te_config_dir())
    base, scales, convrot = _split_quant_sd(path)
    # Comfy-Org 的 TE 是**截断版**（H3 只读 hidden_states[50]，剪掉后 14 层
    # 省 10GB+）：文件文本层 0~49 / visual 层 0~26，而官方 config 是 64 层——
    # 按文件实际层数覆盖 config 再实例化。
    import re
    n_text = max(int(m.group(1)) for k in base
                 if (m := re.search(r"model\.layers\.(\d+)\.", k))) + 1
    n_vis = max((int(m.group(1)) for k in base
                 if (m := re.search(r"visual\.blocks\.(\d+)\.", k))),
                default=-1) + 1
    if getattr(cfg, "text_config", None) is not None:
        if cfg.text_config.num_hidden_layers != n_text:
            print(f"[h3img] TE 截断版：text layers "
                  f"{cfg.text_config.num_hidden_layers} -> {n_text}",
                  flush=True)
            cfg.text_config.num_hidden_layers = n_text
    if n_vis > 0 and getattr(cfg, "vision_config", None) is not None:
        vc = cfg.vision_config
        for attr in ("depth", "num_hidden_layers"):
            if getattr(vc, attr, None) is not None and getattr(vc, attr) != n_vis:
                print(f"[h3img] TE 截断版：vision {attr} "
                      f"{getattr(vc, attr)} -> {n_vis}", flush=True)
                setattr(vc, attr, n_vis)
    # Comfy-Org 的 TE key 是 Qwen3VLModel 级别命名（visual.* /
    # model.layers.*），ForConditionalGeneration 的参数路径多一层包装
    # （model.visual.* / model.language_model.layers.*）。
    def _remap(k):
        if k.startswith("visual."):
            return "model." + k
        if k.startswith("model."):
            return "model.language_" + k
        return k
    base = {_remap(k): v for k, v in base.items()}
    scales = {_remap(k): v for k, v in scales.items()}
    convrot = {_remap(k): g for k, g in convrot.items()}
    with torch.device("meta"):
        # transformers API：直接构造（from_config 是 diffusers 的
        # ConfigMixin，transformers 模型没有）
        te = Qwen3VLForConditionalGeneration(cfg)
    n_q, missing = _materialize_mixed(te, base, scales, "h3img-text_encoder",
                                      zero_fill_missing=True,
                                      convrot_sd=convrot)
    del base, scales, convrot
    # 截断版无 final norm——Comfy-Org 的精心设计：H3 读 hidden_states[50]
    # 需 pre-norm 语义。置 Identity 后 hidden_states[50] = layer 49 原始输出。
    lm = getattr(getattr(te, "model", None), "language_model", None)
    if lm is not None and getattr(lm, "norm", None) is not None:
        import torch.nn as _nn
        lm.norm = _nn.Identity()
        print("[h3img] TE final norm -> Identity（截断版 pre-norm 语义）",
              flush=True)
    # diffusers 的 get_qwen3vl_prompt_embeds 硬校验 config 层数必须 >50
    # （校验读 config 字段而非实际模块树）——norm 已是 Identity，
    # hidden_states[50] 语义与官方 64 层模型一致，改回 51 通过校验。
    if getattr(getattr(te, "config", None), "text_config", None) is not None:
        te.config.text_config.num_hidden_layers = n_text + 1
    # LM head 与 final norm 不随 checkpoint，missing 只许是它们
    bad = [k for k in missing if not k.startswith(("lm_head",))]
    bad = [k for k in bad if "norm" not in k]
    if bad:
        raise ValueError(f"h3img text_encoder 缺层：{bad[:5]}")
    te.eval()
    print(f"[h3img] text_encoder ready（int8 动态 {n_q} 层）"
          f" {time.time()-t0:.1f}s", flush=True)
    return te


def _build_tokenizer_processor():
    """tokenizer + processor（官方图像仓库小件目录直读）+ VL 像素预算钳制
    （与视频族同款：防多参考原生分辨率进 ViT 爆显存；编辑模式参考图由
    before_encode 先缩到 vision 短边 1024，这里是双保险）。"""
    from transformers import Qwen2TokenizerFast, Qwen3VLProcessor

    tok_dir = _resolve("tokenizer", "", "") or os.path.join(H3IMG_DIR,
                                                            "tokenizer")
    proc_dir = _resolve("processor", "", "") or os.path.join(H3IMG_DIR,
                                                             "processor")
    _require_file(tok_dir, "tokenizer 目录")
    _require_file(proc_dir, "processor 目录")
    tok = Qwen2TokenizerFast.from_pretrained(tok_dir)
    proc = Qwen3VLProcessor.from_pretrained(proc_dir)
    try:
        _budget = int(os.environ.get("H3IMG_VL_PIXEL_BUDGET", "1048576"))
        _p = getattr(proc, "image_processor", None)
        if _p is not None and hasattr(_p, "size"):
            _p.size = {"longest_edge": _budget,
                       "shortest_edge": min(65536, _budget)}
        print(f"[h3img] VL pixel budget clamp: {_budget} px/img", flush=True)
    except Exception as _e:  # noqa: BLE001
        print(f"[h3img] VL pixel budget clamp failed (ignored): {_e}",
              flush=True)
    return tok, proc


# ---------------------------------------------------------------------------
# 图像 VAE：Comfy fp16 单文件 → AutoencoderKLMiniMaxH3Image
# ---------------------------------------------------------------------------

def _convert_vae_sd(sd):
    """Comfy/LDM 键 → diffusers AutoencoderKLMiniMaxH3Image 键。

    映射规则（对拍两边类定义逐层核对）：
    - encoder.down.{i}.block.{j}.        → encoder.down_blocks.{i}.resnets.{j}.
    - .nin_shortcut.                     → .conv_shortcut.
    - encoder.down.{i}.downsample.conv.  → encoder.down_blocks.{i}.downsamplers.0.conv.
    - decoder.x_embedder.                → decoder.proj_in.
    - attn.to_qkv.weight/bias            → to_q/to_k/to_v 三分（chunk(3)，
      与 DiT 同布局——Comfy 的 to_qkv 就是 [q;k;v] 堆叠）
    - attn.to_out.                       → attn.to_out.0.（diffusers ModuleList）
    - ff.w1 [2*inner, dim]               → ff.net.0.proj + [gate;value]→
      [value;gate] 交换（Comfy _swiglu_eager 读 [gate;up]，diffusers
      SwiGLU 读 [value;gate]，与 DiT 转换器同口径）
    - ff.w2.                             → ff.net.2.
    - decoder.mask_token                 → 丢弃（diffusers 类无此参数，
      cls_token 是 forward 里的 zeros，Comfy 私货）
    其余（norm/scale/register_tokens/quant_conv 等）原名直通。
    """
    import re

    import torch

    out = {}
    for k, v in sd.items():
        if k == "decoder.mask_token":
            continue
        nk = k
        m = re.match(r"encoder\.down\.(\d+)\.block\.(\d+)\.", nk)
        if m:
            nk = (f"encoder.down_blocks.{m.group(1)}.resnets.{m.group(2)}."
                  + nk[m.end():])
        else:
            m = re.match(r"encoder\.down\.(\d+)\.downsample\.conv\.", nk)
            if m:
                nk = (f"encoder.down_blocks.{m.group(1)}.downsamplers.0.conv."
                      + nk[m.end():])
        nk = nk.replace(".nin_shortcut.", ".conv_shortcut.")
        nk = nk.replace("decoder.x_embedder.", "decoder.proj_in.")
        nk = nk.replace(".attn.to_out.", ".attn.to_out.0.")
        if ".attn.to_qkv.weight" in nk:
            # ⚠️ checkpoint 的 qkv 是 **per-head 交错**布局
            # [q_h0|k_h0|v_h0 | q_h1|k_h1|v_h1 | ...]（Comfy attend：
            # qkv.view(B,S,heads,3*dh).chunk(3,-1) 实锤），不是全局三段
            # [Q|K|V]——直接 chunk(3) 会把 head 间权重错位混合（官方
            # vae_diffusers 逐层 diff 实锤：201 层差异全在 attn.to_q/k/v，
            # 症状 = 大结构保留但 token 级误差 → 16px 网格纹）。
            # 正确拆法：view(heads,3,dh,dim) 后按中间维取。
            heads = v.shape[0] // 3 // 64  # dim_head=64（config 固定）
            w4 = v.view(heads, 3, -1, v.shape[1])
            prefix = nk.replace(".attn.to_qkv.weight", "")
            out[f"{prefix}.attn.to_q.weight"] = w4[:, 0].reshape(v.shape[0]//3, v.shape[1]).contiguous()
            out[f"{prefix}.attn.to_k.weight"] = w4[:, 1].reshape(v.shape[0]//3, v.shape[1]).contiguous()
            out[f"{prefix}.attn.to_v.weight"] = w4[:, 2].reshape(v.shape[0]//3, v.shape[1]).contiguous()
            continue
        if ".attn.to_qkv.bias" in nk:
            heads = v.shape[0] // 3 // 64
            b3 = v.view(heads, 3, -1)
            prefix = nk.replace(".attn.to_qkv.bias", "")
            out[f"{prefix}.attn.to_q.bias"] = b3[:, 0].reshape(-1).contiguous()
            out[f"{prefix}.attn.to_k.bias"] = b3[:, 1].reshape(-1).contiguous()
            out[f"{prefix}.attn.to_v.bias"] = b3[:, 2].reshape(-1).contiguous()
            continue
        if ".ff.w1." in nk:
            gate, value = v.chunk(2, dim=0)
            v = torch.cat([value, gate], dim=0).contiguous()
            nk = nk.replace(".ff.w1.", ".ff.net.0.proj.")
        elif ".ff.w2." in nk:
            nk = nk.replace(".ff.w2.", ".ff.net.2.")
        out[nk] = v
    return out


def _build_vae(path):
    """Comfy fp16 单文件 → AutoencoderKLMiniMaxH3Image（常驻上卡，~2.3GB）。

    dtype 口径：diffusers 类 `_keep_in_fp32_modules` 把 encoder/quant_conv/
    norms/scales 钉 fp32（官方 release 是 fp32 checkpoint 的设计）；decoder
    的 transformer_blocks 跑 fp16（ComfyUI 全 fp16 已验证可用，16MP 解码
    速度减半）——加载后按 pinned 名单回 cast fp32，其余转 fp16。
    """
    import torch
    from diffusers import AutoencoderKLMiniMaxH3Image
    from safetensors.torch import load_file

    t0 = time.time()
    cfg = AutoencoderKLMiniMaxH3Image.load_config(
        os.path.join(H3IMG_CONFIG_DIR, "vae", "config.json"))
    sd = load_file(path)
    print(f"[h3img] vae 读盘 {len(sd)} keys {time.time()-t0:.1f}s",
          flush=True)
    sd = _convert_vae_sd(sd)
    vae = AutoencoderKLMiniMaxH3Image.from_config(cfg)
    res = vae.load_state_dict(sd, strict=False)
    missing = [k for k in res.missing_keys
               if not k.startswith("decoder.mask_token")]
    if missing or res.unexpected_keys:
        raise ValueError(
            f"h3img vae 键不匹配：missing={len(missing)} "
            f"unexpected={len(res.unexpected_keys)} "
            f"样例 missing={missing[:5]} unexpected="
            f"{list(res.unexpected_keys)[:5]}")
    del sd
    # dtype：全 fp32（官方 release 口径）。曾试 decoder blocks 转 fp16
    # （ComfyUI 全 fp16 能跑），但 diffusers decode 入口的 latents 是
    # bf16（DiT 输出），bf16×fp16 直接 dtype 冲突（exec 2359 真机实证）
    # ——要提速得在 decode 前 cast latents，v1 先保正确。
    vae.eval()
    dev = _device()
    if dev.type == "cuda":
        vae.to(dev)
    print(f"[h3img] vae ready（全 fp32，tiling 默认开）"
          f" {time.time()-t0:.1f}s", flush=True)
    return vae


def _build_scheduler():
    """MiniMaxH3Scheduler（euler velocity 口径；PDD 网格由 pipeline
    config.sample_sigmas 提供，scheduler 本身无 shift 需求）。"""
    import json as _json

    from diffusers import MiniMaxH3Scheduler

    cfg_path = os.path.join(H3IMG_CONFIG_DIR, "scheduler",
                            "scheduler_config.json")
    cfg = {}
    if os.path.isfile(cfg_path):
        with open(cfg_path) as f:
            cfg = {k: v for k, v in _json.load(f).items()
                   if not k.startswith("_")}
    return MiniMaxH3Scheduler.from_config(cfg) if cfg \
        else MiniMaxH3Scheduler()


# ---------------------------------------------------------------------------
# 算子注册
# ---------------------------------------------------------------------------

def register(registry):
    registry = _VersionedRegistry(registry, OP_VERSION)

    @registry.register(
        "minimax.h3img.transformer_load",
        inputs={"transformer": "STRING", "offload": "STRING"},
        outputs={"transformer": "TRANSFORMER"},
        description="H3-Image DiT 33.1B 组件加载（Comfy-Org pruned "
                    "int8_convrot 单文件 ≈21GB，adaln curves + PDD 6 头拆分"
                    "自动处理）。offload=sequential：CPU 常驻 + 逐层上卡，"
                    "显存峰值仅单层+激活。")
    def _op_transformer_load(
            transformer="minimax_h3_image_pruned_int8_convrot.safetensors",
            offload="sequential"):
        key = f"h3img:tr:{transformer}|{offload}"
        models = _models()
        with models._lock:
            if key in models._pipes:
                models._last_used[key] = time.time()
                return {"transformer": models._pipes[key]}

        path = _require_file(
            _resolve("diffusion_models", transformer,
                     "minimax_h3_image_pruned_int8_convrot.safetensors"),
            "transformer（Comfy-Org pruned int8_convrot 单文件）")
        pdd_steps, pdd_sigmas = _read_pdd_meta(path)
        model = _build_transformer(path, "bf16")
        dev = _device()
        mode = str(offload or "sequential").lower()
        if dev.type == "cuda" and mode not in ("none", "cpu"):
            model = _sequential_offload(model, dev, "h3img-transformer")
            model._hf_hook = _ExecDeviceSentinel()
        info = {"model": model,
                "pdd_sigmas": pdd_sigmas or list(_PDD_SIGMAS_DEFAULT)}
        return {"transformer": _register(
            key, info, _size(path), "MiniMaxH3ImageTransformer2DModel",
            offload_mode=mode if dev.type == "cuda" else "none")}

    @registry.register(
        "minimax.h3img.te_load",
        inputs={"text_encoder": "STRING", "offload": "STRING"},
        outputs={"text_encoder": "TEXT_ENCODER"},
        description="H3-Image 文本编码器（Qwen3-VL-32B 截断版 int8 ≈27GB，"
                    "与 H3 视频同一权重文件）+ tokenizer + processor。"
                    "读 hidden_states[50] 条件 DiT。")
    def _op_te_load(
            text_encoder="qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            offload="sequential"):
        key = f"h3img:te:{text_encoder}|{offload}"
        models = _models()
        with models._lock:
            if key in models._pipes:
                models._last_used[key] = time.time()
                return {"text_encoder": models._pipes[key]}

        path = _require_file(
            _resolve("text_encoders", text_encoder,
                     "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
            "text_encoder（Qwen3-VL int8_convrot 单文件）")
        te = _build_text_encoder(path, "bf16")
        tok, proc = _build_tokenizer_processor()
        dev = _device()
        mode = str(offload or "sequential").lower()
        if dev.type == "cuda" and mode not in ("none", "cpu"):
            te = _sequential_offload(te, dev, "h3img-text_encoder")
            te._hf_hook = _ExecDeviceSentinel()
        info = {"model": te, "tokenizer": tok, "processor": proc}
        return {"text_encoder": _register(
            key, info, _size(path), "Qwen3VLForConditionalGeneration",
            offload_mode=mode if dev.type == "cuda" else "none")}

    @registry.register(
        "minimax.h3img.vae_load",
        inputs={"vae": "STRING"},
        outputs={"vae": "VAE"},
        description="H3-Image 图像 VAE（CNN 编码器 + 2D ViT 解码器 24 层，"
                    "16× 压缩 / 24 通道 / ImageNet 归一化；Comfy fp16 单文件 "
                    "≈1.2GB，decoder blocks fp16 + pinned 模块 fp32，"
                    "tiling 默认开）。常驻上卡。")
    def _op_vae_load(vae="minimax_h3_image_vae_fp16.safetensors"):
        key = f"h3img:vae:{vae}"
        models = _models()
        with models._lock:
            if key in models._pipes:
                models._last_used[key] = time.time()
                return {"vae": models._pipes[key]}

        path = _require_file(
            _resolve("vae", vae, "minimax_h3_image_vae_fp16.safetensors"),
            "vae（Comfy fp16 单文件）")
        m = _build_vae(path)
        return {"vae": _register(key, {"vae": m}, _size(path),
                                 "AutoencoderKLMiniMaxH3Image")}

    @registry.register(
        "minimax.h3img.pipe",
        inputs={"transformer": "TRANSFORMER", "text_encoder": "TEXT_ENCODER",
                "vae": "VAE"},
        outputs={"model": "MODEL"},
        description="H3-Image 管道组装（MiniMaxH3ImageModularPipeline + "
                    "MiniMaxH3Scheduler；sample_sigmas 自动用 PDD 蒸馏网格"
                    "——checkpoint metadata 有就以它为准）。组件常驻，"
                    "换 prompt/尺寸/参考图不重装。")
    def _op_pipe(transformer, text_encoder, vae):
        from diffusers.modular_pipelines.minimax_h3_image.modular_pipeline import (  # noqa: E501
            MiniMaxH3ImageModularPipeline)

        if transformer is None or text_encoder is None or vae is None:
            raise ValueError("minimax.h3img.pipe: transformer / "
                             "text_encoder / vae 三个组件必填")
        _ensure_exec_device_robust()
        pipe = MiniMaxH3ImageModularPipeline()
        pipe.register_components(
            text_encoder=text_encoder["model"],
            tokenizer=text_encoder["tokenizer"],
            processor=text_encoder["processor"],
            vae=vae["vae"],
            transformer=transformer["model"],
            scheduler=_build_scheduler(),
        )
        # PDD 网格：checkpoint metadata 是权威（ComfyUI 也从这里取）；
        # 与 pipeline 默认一致时等于无操作
        sigmas = transformer.get("pdd_sigmas")
        if sigmas and list(sigmas) != list(
                pipe.config.get("sample_sigmas") or []):
            pipe.config["sample_sigmas"] = list(sigmas)
            print(f"[h3img] sample_sigmas 采用 checkpoint metadata 网格",
                  flush=True)
        key = (f"h3img:pipe:{id(transformer['model']):x}|"
               f"{id(text_encoder['model']):x}|{id(vae['vae']):x}")
        print("[h3img] pipe assembled（MiniMaxH3ImageModularPipeline，"
              f"PDD {len(pipe.config.get('sample_sigmas') or []) - 1} 步）",
              flush=True)
        return {"model": _register(key, pipe, 0,
                                   "MiniMaxH3ImageModularPipeline")}

    @registry.register(
        "minimax.h3img.gen",
        inputs={"model": "MODEL", "prompt": "STRING",
                "image": "IMAGE", "images": "STRING",
                "width": "INT", "height": "INT", "seed": "INT",
                "min_generation_area": "INT"},
        outputs={"image": "IMAGE", "seed": "INT"},
        description="H3-Image 生成。不给参考图 = T2I；给 image（单张）或 "
                    "images（JSON 对象 id 列表，最多 16 张）= 编辑模式，"
                    "prompt 里用 <Picture 1> <Picture 2> ... 引用（顺序即"
                    "编号）。固定 6 步 PDD 蒸馏采样、无 CFG。宽高须 32 的"
                    "倍数，0=默认 2048×2048（4MP）；min_generation_area"
                    "（默认 4MP）控制小图放大画布，16MP 原生质量用 "
                    "4096×4096 + min_generation_area=16777216。")
    def _op_gen(model, prompt="", image=None, images="", width=0,
                height=0, seed=-1, min_generation_area=0):
        import json as _json
        import random

        import torch
        from PIL import Image

        pipe = model
        if not hasattr(pipe, "transformer"):
            raise ValueError("minimax.h3img.gen: model 不是 "
                             "minimax.h3img.pipe 的输出")
        if not prompt or not isinstance(prompt, str):
            raise ValueError("minimax.h3img.gen: prompt 必填（单个非空"
                             "字符串，详细英文描述效果最佳）")

        # 参考图收集：image（单对象）+ images（JSON id 列表），顺序即
        # <Picture N> 编号
        refs = []

        def _to_pil(obj):
            if obj is None:
                return None
            if isinstance(obj, Image.Image):
                return obj.convert("RGB")
            if isinstance(obj, dict):
                frames = obj.get("frames")
                if frames:
                    f0 = frames[0] if isinstance(frames, list) else frames
                    return f0.convert("RGB")
                p = obj.get("path")
                if p:
                    return Image.open(p).convert("RGB")
            return obj

        one = _to_pil(image)
        if one is not None:
            refs.append(one)
        if images:
            from app.main import store  # 延迟导入：插件注册时 main 未必就绪
            try:
                ids = _json.loads(images)
            except ValueError as e:
                raise ValueError(
                    f"minimax.h3img.gen: images JSON 解析失败: {e}")
            if not isinstance(ids, list):
                raise ValueError("minimax.h3img.gen: images 须为对象 id "
                                 "的 JSON 数组")
            for i, oid in enumerate(ids):
                data = store.get(str(oid), "IMAGE")["data"]
                pil = _to_pil(data)
                if pil is None:
                    raise ValueError(
                        f"minimax.h3img.gen: images[{i}] 对象 {oid} 无法"
                        f"转为图像")
                refs.append(pil)
        if len(refs) > 16:
            raise ValueError(
                f"minimax.h3img.gen: 参考图最多 16 张（给了 {len(refs)}）")

        # 宽高：32 对齐（VAE16 × patch2）；0 → 4MP 默认
        w, h = int(width), int(height)
        if w <= 0 and h <= 0:
            w, h = 2048, 2048
        elif w <= 0 or h <= 0:
            # 只给一边：按参考图比例补另一边，都没有则方形
            if refs:
                rw, rh = refs[0].size
                if w <= 0:
                    w = max(32, round(h * rw / rh / 32) * 32)
                else:
                    h = max(32, round(w * rh / rw / 32) * 32)
            else:
                w = h = max(w, h)
        w2 = max(32, round(w / 32) * 32)
        h2 = max(32, round(h / 32) * 32)
        if (w2, h2) != (w, h):
            print(f"[h3img] {w}x{h} -> {w2}x{h2}（32 对齐）", flush=True)
        w, h = w2, h2

        seed = seed if seed >= 0 else random.randint(0, 2**32 - 1)
        gen = torch.Generator(device="cpu").manual_seed(seed)

        kwargs = dict(prompt=prompt, height=h, width=w,
                      generator=gen, output_type="pil")
        if refs:
            kwargs["image"] = refs
        if int(min_generation_area) > 0:
            kwargs["min_generation_area"] = int(min_generation_area)

        mode = "edit" if refs else "t2i"
        t0 = time.time()
        print(f"[h3img] gen {mode} {w}x{h} refs={len(refs)} seed={seed}",
              flush=True)
        out = pipe(output=["images"], **kwargs)
        images = out.get("images") if isinstance(out, dict) else None
        if not images:
            raise ValueError("minimax.h3img.gen: 管线未产出 images")
        print(f"[h3img] gen done {len(images)}张 {w}x{h} "
              f"{time.time()-t0:.1f}s", flush=True)
        return {"image": images[0] if len(images) == 1 else images,
                "seed": seed}

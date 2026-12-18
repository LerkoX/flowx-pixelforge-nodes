"""MiniMax-H3 算子族：联合视频+音频生成（fl2va 首末帧 / t2va 文生），随节点包自注册。

模型事实（对拍 diffusers 0.42.1 内置实现）：
- 管道：MiniMaxH3ModularPipeline（modular only，无 DiffusionPipeline 半子）；
  guidance-distilled——无 negative_prompt、无 cfg，每步一次前向
- 输出：视频帧（24fps 固定，5~15 秒，num_frames 须为 17n+5）+ 立体声波形
  （32kHz，audio_vae 直接 decode 出波形，非 RVQ 码本）
- 文本条件：Qwen3VL-32B 的 hidden_states[50]（fl2va 只走文本塔，vision tower
  仅 ref2va 引用图用——故加载后裁掉 vision tower 省 10GB+ 内存）

权重布局（Comfy-Org int8_convrot 量化包 + 官方 config 目录）：
- /models/minimax-h3/diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors
  transformer int8（**unpruned 版**，官方命名 blocks.N.attn.qkv_proj...），
  加载路径：反量化 → convert_minimax_h3_transformer_checkpoint_to_diffusers
  （diffusers 内置转换：融合 QKV 拆分 + 命名映射）→ 灌入 MiniMaxH3Transformer3DModel。
  ⚠️ 不可用 pruned 版（`*_pruned_int8_convrot.safetensors`）：它用 adaln_t_table
  查找表替换 time_embedder MLP，diffusers 官方转换函数明确拒绝（single_file_utils
  的 ValueError），结构不兼容。
- /models/minimax-h3/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors
  Qwen3VL-32B 纯文本塔 int8（model.layers.* 标准 transformers 命名）；
  load_state_dict(strict=False) 跳过 vision tower
- /models/minimax-h3/vae/minimax_h3_video_vae_int8_convrot.safetensors
  视频 VAE int8（官方原始命名）→ _remap_video_vae 映射进 AutoencoderKLMiniMaxH3：
  x_embedder→proj_in / attn.to_qkv 按 dim0 三等分→to_q,to_k,to_v /
  attn.to_out→to_out.0 / ff.w1→ff.net.0.proj / ff.w2→ff.net.2 / 丢弃 mask_token
- /models/minimax-h3/vae/minimax_h3_audio_vae_official.safetensors
  音频 VAE 官方 fp32（diffusers 命名，含 weight_norm 的 weight_g/weight_v，
  Comfy-Org 重打包版去掉了参数化故不用）→ AutoencoderKLMiniMaxH3Audio 直读
- /models/minimax-h3-config/FL2VA/ 官方 config 目录（model_index.json +
  各组件 config.json + tokenizer/processor，KB 级，from_pretrained 的 config 来源）

量化格式（int8_convrot，实测）：量化层 = weight(int8) + weight_scale(fp32,
per-output-channel)，反量化 W = W_int8.float() * scale；comfy_quant 是 ComfyUI
元数据（72B）直接忽略；embedding/norm/bias 与 fp32 pinned 层不量化、原样保留。
transformer 的 _keep_in_fp32_modules（proj_in/audio_proj_in/time_embedder/
proj_out/audio_proj_out/rope）load_state_dict 时由模型侧 dtype 自动 cast 保证。

显存/内存相位（24GB 显存 + 64GB 内存的核心约束——bf16 全量在数学上不成立：
unpruned transformer bf16 ~63GB + TE bf16 ~50GB > 64GB 内存，真机实测 bf16
实例化阶段进程被 OOM 杀。故 transformer/TE 走 **int8 动态推理**（方案 C）：
量化层 _Int8DequantLinear 常驻 int8（transformer ~32GB / TE ~26GB），
forward 时 dequant——与 bf16 全量逐位等价（dequant 是确定映射，量化误差在
Comfy-Org 发布时已固定，ComfyUI 原生即此路径）；
- transformer / text_encoder：int8 常驻 + accelerate cpu_offload_with_hook
  逐层 swap（H3 的 encoders.py 原生兼容 _hf_hook.pre_forward）
- video_vae / audio_vae 小（~5GB / ~0.6GB bf16 直载），随用随 .to(device)
- turbo LoRA（ComfyUI 格式 bf16）经 MiniMaxH3LoraLoaderMixin.load_lora_weights
  挂到 transformer 分区，4 步出片

算子（拆分式，对齐 SD 的 checkpoint-loader → clip-text-encode → ksampler）：
- minimax.h3.transformer_load / te_load / vae_load → 组件对象（进 model_manager LRU）
- minimax.h3.pipe(transformer, text_encoder, vae, shift_video, shift_audio) → MODEL
- minimax.h3.encode(model, prompt, image?, last_image?, references?, h, w) → COND
  （按图/参考自动分派 t2va/fl2va/ref2va；复用 diffusers 的 before_encode +
   text_encoder block，不自己复刻 token/vision 拼接）
- minimax.h3.sample(model, cond, ...) → LATENT（gen 的拆分段：采样循环，
  音视频联合 latent 不解码）+ seed
- minimax.h3.decode(model, latent, silent=0) → VIDEO（gen 的拆分段：双 VAE 解码
  + ImageNet 反归一化 + 32kHz 立体声）+ seed
  两个算子共享 _cond_apply（cond 校验/应用/恢复）与 _gen_execute
  （ref 校验/inpaint 准备/帧数对齐/pipe 执行）；分钟级任务走 POST /jobs

投影 TE（te_load 的 te_proj 参数，默认关）：Qwen3-VL-4B + ClipProj 投影矩阵
冒充 32B（27GB→3.6GB）。**原理性近似**（发布方 cos_test 0.81）——不能用
同 seed 逐字节一致验证，只能用 PSNR + 人眼 + 锐度/闪烁对比。
"""

OP_VERSION = "2e4ef3b146ef"
OP_FAMILY = "minimax_h3"  # 必须等于本文件 stem（gate J 校验）；落盘名 <OP_FAMILY>_<OP_VERSION>.py


class _VersionedRegistry:
    """包装注册表：族内注册名一律带上版本后缀。"""

    def __init__(self, inner, version):
        self._inner = inner
        self._version = version

    def register(self, name, inputs, outputs, description=""):
        return self._inner.register(f"{name}@{self._version}", inputs, outputs,
                                    description)


import os
import re

from einops import rearrange
import time

from app import execution, preview

H3_DIR = os.environ.get("MINIMAX_H3_DIR", "/models/minimax-h3")
H3_CONFIG_DIR = os.environ.get("MINIMAX_H3_CONFIG_DIR",
                               "/models/minimax-h3-config/FL2VA")
H3_FPS = 24  # 官方固定帧率（modular_pipeline.MINIMAX_H3_FPS）

# 反量化目标精度：量化层统一 bf16（与官方混合精度 checkpoint 的主体一致）


# ---------------------------------------------------------------------------
# int8 动态推理（方案 C：量化层常驻 int8，forward 时 dequant）
#
# 数值等价性：W = int8.float() * scale 是确定映射——「forward 时 dequant」与
# 「先 dequant 落盘成 bf16 再推理」结果完全一致；量化误差在 Comfy-Org 发布
# int8_convrot 时已固定，与存储格式无关（ComfyUI 原生即此路径）。
#
# 为什么必须动态：unpruned transformer bf16 ~63GB + TE bf16 ~50GB，64GB 内存
# 数学不成立（exec 真机：bf16 实例化阶段进程被 OOM 杀）。int8 常驻后
# transformer ~32GB / TE ~26GB，64GB 可行；配 sequential offload 逐层上卡，
# 显存峰值 = 单层 int8 + 瞬时 bf16 反量化副本（几 GB），24GB 从容。
# ---------------------------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F

# --- 以下为 comfy_quant.py 内联（sync-common 自动生成，勿改）---
"""comfy_quant.py：ComfyUI 量化权重格式（int8_convrot 等）通用适配层。

从 minimax_h3 实战抽取（2026-11-08 真机出片验证）：Comfy-Org 发布的
int8_convrot safetensors 权重包 + diffusers/transformers 官方组件之间的
通用翻译件。后续遇到同格式模型（Wan/Hunyuan/其他 Comfy-Org int8 包）
直接复用，模型侧只需写 key 映射 + 装配逻辑。

内容：
- ConvRot 旋转量化：_hadamard / _rotate_weight_convrot（与 comfy_kitchen
  dequantize_int8_convrot_weight 逐位等价——量化器 W_rot=W@Hᵀ 后 int8，
  dequant 侧必须逆旋转回原始基，否则全模型输出乱码。H3 真机花屏根因）
- _Int8DequantLinear：int8 常驻 + per-row scale + convrot 逆旋转 +
  LoRA 旁路的 Linear 替换件（内存 1/4，与 bf16 全量推理逐层 dequant 等价）
- _split_quant_sd：读 int8_convrot safetensors → (base, scale, convrot)
  三元组（.comfy_quant metadata U8→JSON 解析，groupsize 按层提取——
  注意不全是 256，H3 的 adaln 层是 64）
- _rename_scales_like：scale/convrot dict 按 weight 同规则改名
- _materialize_mixed：meta 模型逐参数物化（int8 替换 + assign=True 灌入 +
  rope inv_freq 公式重算 + zero_fill 兜底）——全程无全量 bf16 实例化
- _dequant_safetensors / _load_dequant_and_materialize：全量反量化直载路径
  （小体积组件用，如 VAE 回退）
- _sequential_offload：逐层 CPU offload（自写 forward hook，post 零拷贝——
  accelerate 整模型 offload 在超大 TE 场景 OOM 且 encoders 直调子模块会
  绕过 post_forward，真机实测）

⚠️ 分发机制：本文件不是算子族（无 register()），不进 OP_FAMILIES；族文件
（如 minimax_h3.py）写 `from comfy_quant import ...`，sync-common.py 分发时
把本文件内容内联进单文件 server_op.py（插件上传是单文件机制）。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

_DEQUANT_DTYPE = "bfloat16"

# _NumpySafeOpen 的 mmap 保活注册表（path → np.memmap），防 GC 后 munmap
# 使 torch 视图悬垂（3080Ti SIGSEGV 根因）。
_MMAP_KEEPALIVE = {}


class _NumpySafeOpen:
    """safetensors 只读手工读取器（只读 mmap，无 COW 提交记账）。

    背景（3080Ti 32GB 实测）：safetensors 0.8 的 pt 后端 mmap 带
    PROT_WRITE|MAP_PRIVATE（COW），内核启发式按整文件记账——34GB 文件
    要求可用内存 ≥34GB，64GB 机（3090）能过、32GB 机 ENOMEM。
    numpy 后端虽只读但**不支持 bf16**（非量化层 bf16 直接报
    'data type bfloat16 not understood'）——故自实现：解析 header JSON，
    np.memmap 只读映射整文件，per-key 零拷贝视图；bf16 以 uint16 视图进
    torch 再 .view(torch.bfloat16) 位强转（只读权重场景安全）。
    接口与 safe_open(framework=\"pt\") 对齐：keys()/get_tensor()。
    """

    _NP_DTYPES = {
        "BOOL": "bool", "U8": "uint8", "I8": "int8",
        "I16": "int16", "U16": "uint16", "I32": "int32", "I64": "int64",
        "F16": "float16", "F32": "float32", "F64": "float64",
    }

    def __init__(self, path):
        import json as _json
        import struct
        import numpy as np
        with open(path, "rb") as fh:
            (hlen,) = struct.unpack("<Q", fh.read(8))
            self._meta = _json.loads(fh.read(hlen).decode("utf-8"))
        self._data_start = 8 + hlen
        # 全局注册保活：分发给调用方的 torch tensor 共享本 mmap 的页，
        # with 块结束就 munmap 会让所有 tensor 变成悬垂指针 → SIGSEGV
        # （3080Ti 实测崩在 convert 的 chunk/cat）。映射常驻进程生命周期；
        # 文件页背书，内核内存压力下可回收，不需要主动 close。
        self._mm = _MMAP_KEEPALIVE.get(path)
        if self._mm is None:
            self._mm = np.memmap(path, dtype="uint8", mode="r")
            _MMAP_KEEPALIVE[path] = self._mm

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False  # 不 close（见 __init__ 保活说明）

    def keys(self):
        return (k for k in self._meta.keys() if k != "__metadata__")

    def get_tensor(self, k):
        import numpy as np
        info = self._meta[k]
        dt = info["dtype"]
        begin, end = info["data_offsets"]
        raw = self._mm[self._data_start + begin: self._data_start + end]
        shape = tuple(info["shape"])
        if dt == "BF16":
            arr = raw.view("uint16").reshape(shape)
            # from_numpy 零拷贝共享只读页（非可写仅 UserWarning）；
            # 权重只读（dequant 产生新 tensor），contiguous() 对已连续
            # tensor 是 no-op 视图，整个 int8/bf16 base 保持文件页背书、
            # 可被内核回收。
            return torch.from_numpy(arr).view(torch.bfloat16)
        np_dt = self._NP_DTYPES.get(dt)
        if np_dt is None:
            raise TypeError(f"_NumpySafeOpen 未支持的 dtype {dt}（key={k}）")
        return torch.from_numpy(raw.view(np_dt).reshape(shape))


def _open_st(path):
    """safe_open(pt) 优先；mmap ENOMEM（小内存机 COW 记账超限）退只读手工读取器。"""
    from safetensors import safe_open
    try:
        return safe_open(path, framework="pt")
    except RuntimeError as e:
        if "mmap" not in str(e):
            raise
        print(f"[quant-loader] pt mmap 失败（{e}），退只读手工读取器",
              flush=True)
        return _NumpySafeOpen(path)


# ---------------------------------------------------------------------------
# ConvRot（Hadamard 旋转量化）
# ---------------------------------------------------------------------------

_HADAMARD_CACHE = {}


def _hadamard(size):
    """ConvRot 的正规正交 Hadamard 矩阵（与 comfy_kitchen 逐位一致）：
    h4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]，kron 迭代至 size，
    /sqrt(size) 归一化。对称且对合（H@H=I）——量化/逆旋转共用同一操作。
    参考 comfy_kitchen/tensor/int8_utils.py:_build_hadamard。"""
    import math
    cached = _HADAMARD_CACHE.get(size)
    if cached is not None:
        return cached
    if size < 4 or (size & (size - 1)) != 0 or math.log(size, 4) % 1 != 0:
        raise ValueError(f"ConvRot Hadamard size 必须是 4 的幂，got {size}")
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1],
                       [-1, 1, 1, 1]], dtype=torch.float32)
    h = h4
    cur = 4
    while cur < size:
        h = torch.kron(h, h4)
        cur *= 4
    h = h / (size ** 0.5)
    _HADAMARD_CACHE[size] = h
    return h


def _rotate_weight_convrot(w, group_size):
    """ConvRot 权重旋转（w: (out, in) fp32）：按输入维分组右乘 H^T。

    量化器：W_rot = W @ Hᵀ 后 int8 量化；dequant 侧用同一操作转回原始基
    （H 对称对合）。参考 comfy_kitchen int8_utils._rotate_weight /
    dequantize_int8_convrot_weight。"""
    out_f, in_f = w.shape
    if in_f % group_size != 0:
        raise ValueError(
            f"convrot: in_features {in_f} 不整除 group_size {group_size}")
    h = _hadamard(group_size).to(device=w.device)
    return torch.matmul(
        w.reshape(out_f, in_f // group_size, group_size),
        h.T).reshape(out_f, in_f)


class _Int8DequantLinear(nn.Module):
    """int8 weight + per-output-channel fp32 scale 的 Linear 替换件。

    权重以 int8 buffer 常驻（1/4 体积，随 offload hook 上下卡）；forward 时
    dequant 到激活 dtype 后 F.linear——与 bf16 全量推理逐位等价（dequant 是
    确定映射）。bias 走非量化路径（bf16/fp32 直载）。

    convrot_groupsize>0 时：dequant 后先做 ConvRot 逆旋转（按输入维分组
    Hadamard）再线性——这是 int8_convrot checkpoint 的正确语义，不转回
    原始基则全模型输出乱码（H3 真机实测：VAE 靠 scale≈0 残差直通掩盖，
    transformer 全量化层 → 纯噪声花屏）。旋转在 fp32 域做再 cast，
    与 comfy_kitchen dequantize_int8_convrot_weight 等价。"""

    def __init__(self, weight_int8, weight_scale, bias=None,
                 convrot_groupsize=0):
        super().__init__()
        if weight_int8.dtype != torch.int8:
            raise TypeError(f"weight_int8 需 int8，got {weight_int8.dtype}")
        self.register_buffer("weight_int8", weight_int8.contiguous())
        self.register_buffer("weight_scale",
                             weight_scale.float().reshape(-1, 1).contiguous())
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)
        self.out_features, self.in_features = weight_int8.shape
        self.convrot_groupsize = int(convrot_groupsize)
        if self.convrot_groupsize > 0 and \
                self.in_features % self.convrot_groupsize != 0:
            # 不整除的层量化器也无法旋转——视为未旋转（防御）
            print(f"[comfy-quant] convrot 跳过：in={self.in_features} 不整除 "
                  f"{self.convrot_groupsize}", flush=True)
            self.convrot_groupsize = 0

    def add_lora(self, A, B, scale):
        """挂 LoRA 旁路（register_buffer：随 offload hook 一起上下卡）。

        A (rank,in) / B (out,rank)，前向追加 y += (x @ Aᵀ @ Bᵀ) × scale。
        """
        i = getattr(self, "_n_lora", 0)
        self.register_buffer(f"lora_A{i}", A.to(torch.bfloat16).contiguous())
        self.register_buffer(f"lora_B{i}", B.to(torch.bfloat16).contiguous())
        scales = getattr(self, "_lora_scales", [])
        scales.append(float(scale))
        self._lora_scales = scales
        self._n_lora = i + 1

    def forward(self, x):
        if self.convrot_groupsize > 0:
            w = self.weight_int8.float() * self.weight_scale
            w = _rotate_weight_convrot(w, self.convrot_groupsize)
            w = w.to(x.dtype)
        else:
            w = self.weight_int8.to(x.dtype) * self.weight_scale.to(x.dtype)
        y = F.linear(x, w, self.bias)
        for i, s in enumerate(getattr(self, "_lora_scales", [])):
            A = getattr(self, f"lora_A{i}")
            B = getattr(self, f"lora_B{i}")
            y = y + (x.to(A.dtype) @ A.t() @ B.t()).to(y.dtype) * s
        return y

    def extra_repr(self):
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, int8-dequant, "
                f"convrot={self.convrot_groupsize}")


# ---------------------------------------------------------------------------
# 量化 checkpoint 读取
# ---------------------------------------------------------------------------

def _split_quant_sd(path):
    """读 int8_convrot safetensors → (base_sd, scale_sd, convrot_sd)。

    base_sd：所有非 _scale/.comfy_quant key——量化层 weight 保持 int8 原样
    （不反量化！），非量化层（embedding/norm/bias/fp32 pinned）保留原 dtype。
    scale_sd：xxx.weight -> fp32 scale（per-row）。
    convrot_sd：xxx.weight -> hadamard group_size（0 = 未旋转）——从该层的
    .comfy_quant metadata（U8 字节序列 → JSON：{"format": "int8_tensorwise",
    "convrot": true, "convrot_groupsize": 256}）解析。ConvRot 旋转必须在
    dequant 后逆转回原始基，否则输出全乱（H3 真机花屏根因）。
    """
    import json as _json

    base, scales, convrot = {}, {}, {}
    with _open_st(path) as f:
        keys = set(f.keys())
        for k in sorted(keys):
            if k.endswith(".comfy_quant"):
                try:
                    meta = _json.loads(
                        bytes(f.get_tensor(k).tolist()).decode("utf-8"))
                except Exception:
                    continue
                wkey = k[:-len(".comfy_quant")] + ".weight"
                if meta.get("convrot"):
                    convrot[wkey] = int(meta.get("convrot_groupsize", 256))
                continue
            if k.endswith("_scale"):
                scales[k[:-len("_scale")]] = f.get_tensor(k)
                continue
            base[k] = f.get_tensor(k)
    # 只保留确有 int8 配对的 scale（防孤儿 scale 误判替换）
    scales = {k: s for k, s in scales.items()
              if k in base and base[k].dtype == torch.int8}
    convrot = {k: g for k, g in convrot.items() if k in scales}
    return base, scales, convrot


def _rename_scales_like(scales, rename_pairs, special_handlers=None):
    """scale 字典按与 weight 相同的规则改名/变形（与官方转换函数平行）。

    rename_pairs：[(old_sub, new_sub)] 顺序子串替换（同官方 RENAME_DICT）；
    special_handlers：{匹配子串: fn(key, scales)}——如 QKV 拆分、gated FF 交换。"""
    out = dict(scales)
    for key in list(out.keys()):
        nk = key
        for old, new in rename_pairs:
            nk = nk.replace(old, new)
        if nk != key:
            out[nk] = out.pop(key)
    if special_handlers:
        for key in list(out.keys()):
            for pat, fn in special_handlers.items():
                if pat in key:
                    fn(key, out)
                    break
    return out


# ---------------------------------------------------------------------------
# meta 物化 / 直载
# ---------------------------------------------------------------------------

def _materialize_mixed(model, base_sd, scale_sd, name="",
                       zero_fill_missing=False, convrot_sd=None):
    """meta 模型逐参数物化：有 scale 的 nn.Linear → _Int8DequantLinear 替换
    （int8 常驻）；无 scale 参数 → 真实 tensor 灌入（meta .data 赋值）。

    全程无全量 bf16 实例化——峰值内存 ≈ int8 权重 + 非量化层，避免 63GB 爆内存。
    convrot_sd：{weight_key: group_size}，>0 的层 dequant 后需 Hadamard 逆旋转。
    返回 (替换层数, 仍缺权重的参数列表)。"""
    convrot_sd = convrot_sd or {}
    n_replaced = 0
    n_convrot = 0
    consumed = set()
    # ① 量化层替换
    for mod_name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        wkey = f"{mod_name}.weight"
        if wkey not in scale_sd or wkey not in base_sd:
            continue
        w, s = base_sd[wkey], scale_sd[wkey]
        if w.shape != (mod.out_features, mod.in_features):
            raise ValueError(
                f"[{name}] {wkey} 形状不符：文件 {tuple(w.shape)} vs "
                f"模型 ({mod.out_features}, {mod.in_features})")
        bias = base_sd.get(f"{mod_name}.bias")
        gs = convrot_sd.get(wkey, 0)
        new = _Int8DequantLinear(w, s, bias, convrot_groupsize=gs)
        if gs > 0 and new.convrot_groupsize > 0:
            n_convrot += 1
        if "." in mod_name:
            parent_path, _, attr = mod_name.rpartition(".")
            parent = model.get_submodule(parent_path)
        else:
            attr = mod_name
            parent = model
        setattr(parent, attr, new)
        consumed.update((wkey, f"{mod_name}.bias"))
        n_replaced += 1
    if n_convrot:
        print(f"[quant-loader] {name}: {n_convrot}/{n_replaced} 层带 convrot "
              f"旋转（dequant 后 Hadamard 逆旋转）", flush=True)
    # ② 非量化参数物化：assign=True 直接把 meta 参数替换为 sd 的真实 tensor
    # （PyTorch 为 meta 模型加载设计的官方路径；.data= 赋实 tensor 会报
    # set_data 类型不兼容，真机实测）。
    rest = {k: v for k, v in base_sd.items() if k not in consumed}
    res = model.load_state_dict(rest, strict=False, assign=True)
    consumed.update(rest.keys())
    # ③ 计算型 buffer 物化（meta 实例化的后遗症）：rope 的 inv_freq 不随
    # checkpoint（从 config 重算，官方转换函数也直接丢弃它），meta 实例化后
    # 是空壳——.to() 即 'Cannot copy out of meta tensor'。
    # 按公式重算：inv_freq = 1 / theta^(arange(0, dim, 2) / dim)。
    # 【H3 真机花屏根因】diffusers 的 MiniMaxH3RotaryPosEmbed 官方公式除数是
    # 2*rope_freq_dim（arange(0, 2*rfd, 2)/(2*rfd)，16 个频率）——曾误用
    # rope_freq_dim（16）作除数 → 频率数减半且值全错 → patch 位置错位马赛克。
    # 约定：模块有 rope_freq_dim 属性时 dim=2*rfd（H3 系）；否则按标准
    # transformers 形式 buf.shape[0]*2（Qwen 系）。
    import torch as _t
    n_buf = 0
    for buf_name, buf in list(model.named_buffers()):
        if buf.device.type != "meta":
            continue
        parent_path, _, attr = buf_name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        if attr == "inv_freq":
            mod = parent
            rfd = getattr(mod, "rope_freq_dim", None)
            dim = 2 * rfd if rfd is not None else buf.shape[0] * 2
            theta = float(getattr(mod, "rope_theta",
                                  getattr(mod, "theta", 10000.0)))
            inv = 1.0 / (theta ** (_t.arange(0, dim, 2).float() / dim))
            parent._buffers[attr] = inv.to(buf.dtype if buf.dtype.is_floating_point
                                           else _t.float32)
        else:
            # 其他 meta buffer 兜底物化为零（非计算路径依赖项）
            parent._buffers[attr] = _t.zeros_like(buf, device="cpu")
        n_buf += 1
    if n_buf:
        print(f"[quant-loader] {name}: {n_buf} 个计算型 buffer 已重算物化",
              flush=True)
    missing = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if missing and zero_fill_missing:
        # checkpoint 不含且推理不用的参数（lm_head / 被裁的 final norm）：
        # zeros 物化——不物化则 offload hook .to() 时 'Cannot copy out of meta
        # tensor' 爆炸（真机实测）。
        for pname in missing:
            parent_path, _, attr = pname.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            old = parent._parameters[attr]
            parent._parameters[attr] = torch.nn.Parameter(
                torch.zeros(old.shape, dtype=old.dtype), requires_grad=False)
        print(f"[quant-loader] {name}: {len(missing)} 个未用参数 zeros 物化",
              flush=True)
        missing = []
    leftover = [k for k in base_sd if k not in consumed
                and not k.endswith(".comfy_quant")]
    print(f"[quant-loader] {name}: int8 替换 {n_replaced} 层, "
          f"直载 {len(consumed) - n_replaced} 项, "
          f"缺权重 {len(missing)}, 未消费 {len(leftover)}", flush=True)
    if missing[:5]:
        print(f"  missing 样例: {missing[:5]}", flush=True)
    if leftover[:5]:
        print(f"  leftover 样例: {leftover[:5]}", flush=True)
    return n_replaced, missing


def _dequant_safetensors(path, dtype=None):
    """读 int8_convrot safetensors → 反量化 → 官方命名 state_dict（惰性逐 key）。

    量化层：xxx.weight(int8) + xxx.weight_scale(fp32, per-row) → W.float()*scale → bf16。
    非量化 key（embedding/norm/bias/fp32 层）原样保留（含原 dtype——load_state_dict
    的 copy_ 会按模型侧 dtype 自动 cast）。comfy_quant（ComfyUI 元数据）丢弃。
    ⚠️ 本函数不做 convrot 逆旋转——仅适用于未旋转量化层或小体积组件回退路径；
    带 convrot 的大模型请走 _split_quant_sd + _materialize_mixed。
    """
    out = {}
    target = dtype or getattr(torch, _DEQUANT_DTYPE)
    with _open_st(path) as f:
        keys = set(f.keys())
        for k in sorted(keys):
            if k.endswith(".comfy_quant") or k.endswith("_scale"):
                continue
            t = f.get_tensor(k)
            scale_key = k + "_scale"
            if t.dtype == torch.int8 and scale_key in keys:
                scale = f.get_tensor(scale_key)
                t = (t.float() * scale).to(target)
            out[k] = t
    return out


def _load_dequant_and_materialize(model, sd, strict=True):
    """把反量化后的 sd 灌进模型。模型在 CPU（from_config 实例化）；
    load_state_dict 的 copy_ 语义自动按参数 dtype cast（fp32 pinned 层由此保证）。
    返回 (missing, unexpected) 供诊断。"""
    res = model.load_state_dict(sd, strict=False)
    missing, unexpected = list(res.missing_keys), list(res.unexpected_keys)
    if missing or unexpected:
        print(f"[quant-loader] load_state_dict: missing={len(missing)} "
              f"unexpected={len(unexpected)}", flush=True)
        for k in missing[:5]:
            print(f"  missing: {k}", flush=True)
        for k in unexpected[:5]:
            print(f"  unexpected: {k}", flush=True)
    if strict and (missing or unexpected):
        raise ValueError(
            f"state_dict 不匹配：missing={len(missing)} unexpected={len(unexpected)}")
    return missing, unexpected


# ---------------------------------------------------------------------------
# 逐层 offload（超大组件内存常驻 + forward 时逐层上卡）
# ---------------------------------------------------------------------------

def _sequential_offload(module, device, name):
    """逐层 CPU offload（自写 forward hook）：forward 时逐层上卡、用完即卸。

    为什么不用 accelerate 的 cpu_offload_with_hook：它是**整模型** offload——
    pre_forward 把 26GB TE 整体搬上卡（+VAE 常驻 > 24GB 直接 OOM，真机实测），
    且官方 encoders.py 手动 hook.pre_forward 后调 text_encoder.model 子模块，
    绕过顶层 forward 的 post_forward，永远卸不回。
    自写逐层 hook：给每个带直接参数/buffer 的模块挂 pre（上卡）/post（指回
    原 CPU tensor），嵌套调用天然有序，峰值仅单层+激活。
    关键实现（真机 OOM 踩坑）：post 绝不能 `.to("cpu")` 新分配——推理权重
    只读，保存 pre 时的原 CPU tensor 引用，post 直接指回，CPU 侧零分配零
    拷贝；否则 4 步采样 = 256GB 分配循环，allocator 缓存只涨不还 OS，
    RSS 涨到 61GB 被 OOM killer 收尸。hook 挂在层上而非顶层——
    encoders.py 直调 text_encoder.model 也照走。
    """
    import torch as _t
    n = 0
    for sub in module.modules():
        if not any(p is not None for p in sub._parameters.values()) and \
           not any(b is not None for b in sub._buffers.values()):
            continue
        def _pre(mod, *_a, **_k):
            saved_p, saved_b = {}, {}
            for k, p in mod._parameters.items():
                if p is not None and p.device.type != "cuda":
                    saved_p[k] = p.data
                    p.data = p.data.to(device, non_blocking=True)
            for k, b in list(mod._buffers.items()):
                if b is not None and b.device.type != "cuda":
                    saved_b[k] = b
                    mod._buffers[k] = b.to(device, non_blocking=True)
            mod._offload_saved = (saved_p, saved_b)
        def _post(mod, *_a, **_k):
            saved_p, saved_b = getattr(mod, "_offload_saved", ({}, {}))
            for k, p in mod._parameters.items():
                if k in saved_p:
                    p.data = saved_p[k]
            for k, b in list(mod._buffers.items()):
                if k in saved_b:
                    mod._buffers[k] = saved_b[k]
            mod._offload_saved = ({}, {})
        sub.register_forward_pre_hook(_pre)
        sub.register_forward_hook(_post)
        n += 1
    _t.cuda.empty_cache() if device.type == "cuda" else None
    print(f"[quant-offload] {name}: 逐层 offload armed（{n} 个模块 hook）",
          flush=True)
    return module

# --- 内联结束 ---



# ---------------------------------------------------------------------------
# 反量化 / key 映射（video_vae 小体积组件仍走 bf16 直载路径）
# ---------------------------------------------------------------------------

def _remap_video_vae(sd):
    """Comfy-Org/官方原始命名 → diffusers AutoencoderKLMiniMaxH3 命名。

    decoder 侧：
    - x_embedder.{weight,bias}          → proj_in.{weight,bias}
    - attn.to_qkv.weight (3D,in)        → to_q/to_k/to_v.weight（dim0 三等分，q,k,v 序）
      （bias 同理）
    - attn.to_out.{weight,bias}         → attn.to_out.0.{weight,bias}（ModuleList[0]）
    - ff.w1.{weight,bias}               → ff.net.0.proj.{weight,bias}，**两半交换**：
      官方存 [gate; value]，diffusers SwiGLU 读 [value; gate]（同 transformer 官方
      转换函数 convert_minimax_h3_gated_ff 的处理，对拍 single_file_utils.py）
    - ff.w2.{weight,bias}               → ff.net.2.{weight,bias}
    - decoder.mask_token                → 丢弃（diffusers 重写版无此参数）
    encoder 侧（机械改名）：
    - encoder.down.N.block.M.*          → encoder.down_blocks.N.resnets.M.*
    - encoder.down.N.downsample.conv.*  → encoder.down_blocks.N.downsamplers.0.conv.*
    - nin_shortcut                      → conv_shortcut
    """
    import torch

    out = {}
    for k, t in sd.items():
        if k.endswith("mask_token"):
            continue
        if k in ("latents_mean", "latents_std"):
            # 官方 checkpoint 附带的 buffer 副本；diffusers 从 config.latents_mean/std
            # 读取（decoders.py 的去归一化路径），state_dict 无此 key，丢弃
            continue
        nk = k
        if ".x_embedder." in nk:
            nk = nk.replace(".x_embedder.", ".proj_in.")
        elif nk.endswith(".attn.to_qkv.weight") or nk.endswith(".attn.to_qkv.bias"):
            base, _, kind = nk.rpartition(".attn.to_qkv.")
            q, kk, v = t.chunk(3, dim=0)
            out[f"{base}.attn.to_q.{kind}"] = q.contiguous()
            out[f"{base}.attn.to_k.{kind}"] = kk.contiguous()
            out[f"{base}.attn.to_v.{kind}"] = v.contiguous()
            continue
        elif ".attn.to_out." in nk and ".to_out.0." not in nk:
            nk = nk.replace(".attn.to_out.", ".attn.to_out.0.")
        elif ".ff.w1." in nk:
            # SwiGLU 门控重排：[gate; value] → [value; gate]
            gate, value = t.chunk(2, dim=0)
            t = torch.cat([value, gate], dim=0)
            nk = nk.replace(".ff.w1.", ".ff.net.0.proj.")
        elif ".ff.w2." in nk:
            nk = nk.replace(".ff.w2.", ".ff.net.2.")
        elif nk.startswith("encoder.down."):
            # encoder.down.N.block.M.* → encoder.down_blocks.N.resnets.M.*
            # encoder.down.N.downsample.* → encoder.down_blocks.N.downsamplers.0.*
            nk = nk.replace("encoder.down.", "encoder.down_blocks.", 1)
            nk = nk.replace(".block.", ".resnets.")
            nk = nk.replace(".downsample.", ".downsamplers.0.")
            nk = nk.replace("nin_shortcut", "conv_shortcut")
        out[nk] = t
    return out


# ---------------------------------------------------------------------------
# 组件装配
# ---------------------------------------------------------------------------

def _models():
    from app.main import models
    return models


def _register(key, obj, est_bytes, arch, offload_mode="none",
              vram_bytes=None):
    """注册常驻对象（走 model_manager.register_external 统一口径）。

    est_bytes 是**权重体积**（文件/state_dict），不是显存需求：
    offload=sequential 时权重在 CPU、显存峰值只是「最大单层 + 激活」，
    服务端按 vram_budget_of 折算（否则 14B 会被当成 28GB 显存需求而误拒）。
    """
    models = _models()
    reg = getattr(models, "register_external", None)
    if reg is not None:
        return reg(key, obj, weights_bytes=est_bytes, arch=arch,
                   offload_mode=offload_mode, vram_bytes=vram_bytes)
    # 旧服务端兜底（无 register_external）：维持原语义
    with models._lock:
        models._evict_if_needed(est_bytes)
        models._pipes[key] = obj
        models._archs[key] = arch
        models._sizes[key] = est_bytes
        models._last_used[key] = time.time()
    return obj
def _require_file(path, what):
    if not os.path.isfile(path):
        raise ValueError(f"minimax-h3: 缺 {what}（{path}）")
    return path


def _resolve_proj(name):
    """投影矩阵定位：绝对/相对路径 → H3_DIR 下若干约定位置。

    不做运行时网络下载（装机时一次下到位）：端口填错就直接报出可读错误，
    而不是在生产流水线里静默拉 503MB。
    """
    name = (name or "").strip()
    if not name:
        raise ValueError("minimax-h3: te_proj 为空")
    cands = [name, os.path.join(H3_DIR, name),
             os.path.join(H3_DIR, "text_encoders", name),
             os.path.join(H3_DIR, "cliproj", name)]
    for p in cands:
        if os.path.isfile(p):
            return p
    raise ValueError(
        f"minimax-h3: 找不到投影矩阵 '{name}'（已试 {', '.join(cands)}）。"
        f"先从 NicoLab28/ClipProj-MiniMax-H3 下 mmh3-4b-ClipProj-v3.1*.safetensors"
        f" 放到 {os.path.join(H3_DIR, 'cliproj')}/ 或共享盘软链")


def _resolve_base(name):
    """4B 基座定位：目录存在就用本地，否则交给 from_pretrained 走 hub。"""
    name = (name or "").strip()
    cands = [name, os.path.join(H3_DIR, name),
             os.path.join(H3_DIR, "text_encoders", name)]
    for p in cands:
        if p and os.path.isdir(p):
            return p
    return name


def _build_transformer(path, dtype):
    """int8 checkpoint → 官方转换函数（int8 tensor 的 chunk/cat 同样成立）
    → meta 实例化 → 量化层 _Int8DequantLinear 替换（int8 常驻，~32GB）。"""
    import torch
    from diffusers import MiniMaxH3Transformer3DModel
    from diffusers.loaders.single_file_utils import (
        convert_minimax_h3_transformer_checkpoint_to_diffusers)

    t0 = time.time()
    cfg = MiniMaxH3Transformer3DModel.load_config(
        os.path.join(H3_CONFIG_DIR, "transformer", "config.json"))
    base, scales, convrot = _split_quant_sd(path)
    print(f"[minimax-h3] transformer 读盘 {len(base)} keys "
          f"（量化 {len(scales)} 层，convrot {len(convrot)} 层）"
          f"{time.time()-t0:.1f}s", flush=True)
    # pruned（adaln curves）检测：有 adaln_t_table 即 curve 格式
    _curve_table = base.pop("adaln_t_table", None)
    if _curve_table is not None:
        # time_embedder 权重在 curve 模式下不参与前向 → 丢弃防误配
        for _k in [k for k in base if k.startswith("time_embedder.")]:
            base.pop(_k)
        print(f"[minimax-h3] pruned checkpoint：adaln_t_table "
              f"{tuple(_curve_table.shape)}，time_embedder 权重已跳过",
              flush=True)

    # 官方转换函数对 base+scale 一起跑：scale 的 key 会被同一 RENAME_DICT 改名；
    # 特殊键（.attn.qkv_proj.weight / .ff.net.0.proj.weight）不匹配 *_scale，
    # scale 只改名不变形，QKV 拆分 / gated 交换在下面手动平行处理。
    merged = dict(base)
    merged.update({k + "_scale": s for k, s in scales.items()})
    converted = convert_minimax_h3_transformer_checkpoint_to_diffusers(merged, cfg)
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
    print(f"[minimax-h3] transformer 转换完成 {time.time()-t0:.1f}s", flush=True)

    with torch.device("meta"):
        model = MiniMaxH3Transformer3DModel.from_config(cfg)
    if _curve_table is not None:
        _enable_adaln_curves(model, grid=int(_curve_table.shape[0]),
                             curve_dim=int(_curve_table.shape[1]))
        base_sd["adaln_t_table"] = _curve_table.to("cpu")
    n_q, missing = _materialize_mixed(model, base_sd, scale_sd, "transformer",
                                      convrot_sd=convrot_sd)
    del base_sd, scale_sd, convrot_sd
    if missing:
        raise ValueError(f"transformer 缺权重 {len(missing)} 项：{missing[:5]}")
    model.eval()
    print(f"[minimax-h3] transformer ready（int8 动态 {n_q} 层）"
          f" {time.time()-t0:.1f}s", flush=True)
    return model


# ---------------------------------------------------------------------------
# Fun ControlNet-Union（ComfyUI comfy/ldm/minimax/controlnet.py 的 diffusers 移植）
#
# 模型事实（读权重 header 实测，2026-12-10）：
# - control_proj_in [5376,196] fp32：49 通道（= H3 视频 latent 24 + mask 1 +
#   masked 源 24）经 (1,2,2) patchify 成 196 维/行 → 投影进 5376 隐维
# - control_blocks.0~9：每块 = H3 DiTBlock（adaln_proj 6×5376×3 + attn 56头
#   + SwiGLU 14336）+ after_proj；首块额外 before_proj。bf16 + 4 个量化层 int8
# - metadata：minimax_h3_fun_controlnet=adaln_basis（curve 形，与 pruned int8
#   convrot 底座同族）、control_blocks_places=[0,5,10,...,45]（v2 10 层，
#   v1 是 5 层 [0,10,20,30,40]）、inpaint_masked_pixel_mode=post_norm
# - 键命名是 ComfyUI 风格（attn.qkv_proj 融合 21504 / mlp.fc1 [gate;value]），
#   与官方转换函数同口径映射进 diffusers 结构
# ---------------------------------------------------------------------------

class _FunControlBlock(nn.Module):
    """控制块 = H3 DiTBlock 同构（norm1+attn+norm2+ff+adaln_proj）+ after_proj
    （+ 首块 before_proj）。前向签名复刻 DiTBlock.forward（用 diffusers 的
    MiniMaxH3AdaLayerNormModulation：silu→linear→6 段，再由 adaln_indices 逐行
    index_select 取 shift/scale/gate）——与 ComfyUI DiTBlock 数学等价。

    first_block=True 时带 before_proj（权重键 control_blocks.0.before_proj.*）。"""

    def __init__(self, hidden, heads, head_dim, ffn, t_dim, eps, qk_eps,
                 first_block=False, use_curves=False):
        super().__init__()
        from diffusers.models.transformers.transformer_minimax_h3 import (
            MiniMaxH3AdaLayerNormModulation, MiniMaxH3Attention)
        from diffusers.models.attention import FeedForward

        self.norm1 = nn.RMSNorm(hidden, eps=eps)
        self.attn = MiniMaxH3Attention(
            hidden_size=hidden, heads=heads, dim_head=head_dim,
            qk_norm_eps=qk_eps)
        self.norm2 = nn.RMSNorm(hidden, eps=eps)
        self.ff = FeedForward(
            hidden, inner_dim=ffn, activation_fn="swiglu", bias=False)
        self.adaln_proj = MiniMaxH3AdaLayerNormModulation(
            time_embed_dim=t_dim, hidden_size=hidden)
        if first_block:
            self.before_proj = nn.Linear(hidden, hidden, bias=True)
        self.after_proj = nn.Linear(hidden, hidden, bias=True)
        self._uses_curves = bool(use_curves)

    def forward(self, hidden_states, temb, adaln_indices, rotary_emb,
                main_input=None):
        """VideoX-Fun 机制：块0（first_block）先 `c = before_proj(c) + main_input`
        （控制流与主流残差连接），再走 base 块。后续块直接走 base 块。"""
        if main_input is not None and self.first_block:
            hidden_states = self.before_proj(hidden_states) + main_input
        # adaln_proj 权重 fp32（VideoX-Fun adaln_dtype=torch.float32），
        # temb 转 fp32 对齐（底座 time_embedder curve 模式产出 fp32 8 维）。
        temb = temb.to(self.adaln_proj.linear.weight.dtype)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaln_proj(temb)
        # adaln 输出 fp32（linear fp32），但 hidden_states 是 bf16——adaln 调制
        # 参数转 bf16 对齐，避免 norm(adaln(fp32))×bf16 混合后进 attn 冲突。
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = [
            t.to(hidden_states.dtype) for t in
            (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)]
        residual = hidden_states
        norm_hidden_states = self.norm1(hidden_states)
        norm_hidden_states = norm_hidden_states * (
            1.0 + scale_msa.index_select(0, adaln_indices)
        ) + shift_msa.index_select(0, adaln_indices)
        attn_output = self.attn(norm_hidden_states, rotary_emb, None)
        hidden_states = residual + gate_msa.index_select(
            0, adaln_indices) * attn_output

        residual = hidden_states
        norm_hidden_states = self.norm2(hidden_states)
        norm_hidden_states = norm_hidden_states * (
            1.0 + scale_mlp.index_select(0, adaln_indices)
        ) + shift_mlp.index_select(0, adaln_indices)
        ff_output = self.ff(norm_hidden_states)
        hidden_states = residual + gate_mlp.index_select(
            0, adaln_indices) * ff_output
        return hidden_states


def _enable_adaln_curves_fun(fun_model, grid=1025, curve_dim=8):
    """pruned（curve-form）控制网适配：adaln 投影输入换 curve_dim + 去 SiLU
    （与 _enable_adaln_curves 同口径，消费底座 time_embedder 产出的
    (num_t, curve_dim) temb）。curve 表在底座 transformer 上，控制网不持有。"""
    import types

    for blk in fun_model.control_blocks:
        mod = blk.adaln_proj
        lin = mod.linear
        # AdaLN 保持 fp32（VideoX-Fun adaln_dtype=torch.float32）：temb 是
        # fp32，linear 权重转 fp32 避免 mat1(fp32)/mat2(bf16) dtype 冲突。
        mod.linear = nn.Linear(curve_dim, lin.out_features,
                               bias=lin.bias is not None, dtype=torch.float32)

        def _fwd(self, temb):
            out = self.linear(temb.to(self.linear.weight.dtype))
            out = out.view(-1, 6 * self.hidden_size)
            return out.chunk(6, dim=-1)

        mod.forward = types.MethodType(_fwd, mod)
    print(f"[minimax-h3] fun controlnet adaln curves 启用（curve_dim={curve_dim}）",
          flush=True)


class _FunControlNet(nn.Module):
    """MiniMax-H3 Fun ControlNet-Union 控制网（纯加载载体，推理逻辑在
    _FunControlPatch）。结构对齐 ComfyUI MiniMaxH3FunControl：
    control_proj_in fp32 + control_blocks（首块带 before_proj）。

    injection_layers：从 metadata.control_blocks_places 读（v2=[0,5,...,45]
    10 层 / v1=[0,10,20,30,40] 5 层），必须与 control_blocks 数量一致。"""

    def __init__(self, injection_layers, use_curves=False):
        super().__init__()
        layers = tuple(int(x) for x in injection_layers)
        if not layers or layers[0] != 0:
            raise ValueError("fun controlnet injection_layers 必须从 0 开始")
        if layers != tuple(sorted(set(layers))):
            raise ValueError("fun controlnet injection_layers 必须唯一递增")
        self.injection_layers = layers
        self.use_curves = bool(use_curves)
        self.control_proj_in = nn.Linear(196, 5376, bias=True,
                                         dtype=torch.float32)
        self.control_blocks = nn.ModuleList([
            _FunControlBlock(5376, 56, 128, 14336, 8 if use_curves else 2688,
                             1e-5, 1e-5, first_block=(i == 0),
                             use_curves=use_curves)
            for i in range(len(layers))])


def _fun_convert_sd(base_sd, scale_sd, convrot_sd):
    """ComfyUI 命名 → diffusers 结构（与官方转换函数同口径，但只覆盖控制网
    实际出现的键子集）。scale/convrot 平行变形（QKV 拆分 / FF 两半交换）。

    返回 (base_sd, scale_sd, convrot_sd) 已改名到 diffusers 目标。"""
    import torch

    RENAME = (
        (".attn.q_norm.", ".attn.norm_q."),
        (".attn.k_norm.", ".attn.norm_k."),
        (".attn.out_proj.", ".attn.to_out.0."),
        (".mlp.fc1.", ".ff.net.0.proj."),
        (".mlp.fc2.", ".ff.net.2."),
    )

    def _rename(k):
        nk = k
        for old, new in RENAME:
            nk = nk.replace(old, new)
        return nk

    base = {}
    for k, t in base_sd.items():
        nk = _rename(k)
        if nk.endswith(".attn.qkv_proj.weight"):
            q, kk, v = t.chunk(3, dim=0)
            base[nk.replace(".attn.qkv_proj.weight", ".attn.to_q.weight")] = q.contiguous()
            base[nk.replace(".attn.qkv_proj.weight", ".attn.to_k.weight")] = kk.contiguous()
            base[nk.replace(".attn.qkv_proj.weight", ".attn.to_v.weight")] = v.contiguous()
        elif nk.endswith(".ff.net.0.proj.weight"):
            gate, value = t.chunk(2, dim=0)
            base[nk] = torch.cat([value, gate], dim=0).contiguous()
        else:
            base[nk] = t
    scales = {}
    for k, s in scale_sd.items():
        nk = _rename(k)
        if nk.endswith(".attn.qkv_proj.weight"):
            q, kk, v = s.chunk(3, dim=0)
            pre = nk.replace(".attn.qkv_proj.weight", "")
            scales[f"{pre}.attn.to_q.weight"] = q.contiguous()
            scales[f"{pre}.attn.to_k.weight"] = kk.contiguous()
            scales[f"{pre}.attn.to_v.weight"] = v.contiguous()
        elif nk.endswith(".ff.net.0.proj.weight"):
            gate, value = s.chunk(2, dim=0)
            scales[nk] = torch.cat([value, gate], dim=0).contiguous()
        else:
            scales[nk] = s
    convrot = {}
    for k, g in convrot_sd.items():
        nk = _rename(k)
        if nk.endswith(".attn.qkv_proj.weight"):
            pre = nk.replace(".attn.qkv_proj.weight", "")
            for sub in ("to_q", "to_k", "to_v"):
                convrot[f"{pre}.attn.{sub}.weight"] = g
        else:
            convrot[nk] = g
    return base, scales, convrot


def _build_fun_controlnet(path):
    """pruned int8 convrot Fun ControlNet 权重 → _FunControlNet（int8 常驻）。

    读 metadata 定 injection_layers（control_blocks_places）与 curve 形态
    （adaln_proj.linear.weight 输入维：8=curve / 2688=full），再按
    ComfyUI→diffusers 映射物化。返回 (model, {"curve": bool,
    "injection_layers": [...], "post_norm": bool})。"""
    import json as _json
    import struct

    t0 = time.time()
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = _json.loads(f.read(n))
    meta = header.get("__metadata__") or {}
    places = meta.get("control_blocks_places")
    injection_layers = ([int(x) for x in _json.loads(places)]
                        if places else [0, 10, 20, 30, 40])
    post_norm = str(meta.get("inpaint_masked_pixel_mode", "")) == "post_norm"

    base, scales, convrot = _split_quant_sd(path)
    adaln_w = base.get("control_blocks.0.adaln_proj.linear.weight")
    curve = bool(adaln_w is not None and adaln_w.shape[-1] == 8) or \
        meta.get("minimax_h3_fun_controlnet") == "adaln_basis"
    base, scales, convrot = _fun_convert_sd(base, scales, convrot)

    model = _FunControlNet(injection_layers, use_curves=curve)
    if curve:
        _enable_adaln_curves_fun(model)
    n_q, missing = _materialize_mixed(model, base, scales, "fun_controlnet",
                                      convrot_sd=convrot)
    del base, scales, convrot
    if missing:
        raise ValueError(f"fun controlnet 缺权重 {len(missing)} 项：{missing[:6]}")
    # dtype 统一（VideoX-Fun：控制块 bf16，control_proj_in fp32）。物化后各层
    # dtype 混杂（权重文件 dtype 决定），不统一会在块 forward 里 mat1(fp32)/
    # mat2(bf16) 冲突（exec 2339/2340 实证）。⚠️ 不能 model.to(bf16)——会破坏
    # int8 量化层（_Int8DequantLinear）。只转非量化的 bf16 层（norm/adaln/
    # before_proj/after_proj），int8 量化层保持原样。
    for mod in model.modules():
        if isinstance(mod, _Int8DequantLinear):
            continue  # int8 量化层不动
        if isinstance(mod, (nn.RMSNorm, nn.LayerNorm)):
            mod.to(torch.bfloat16)
    for cb in model.control_blocks:
        bp = getattr(cb, "before_proj", None)  # 只有首块有 before_proj
        if bp is not None:
            bp.to(torch.bfloat16)
        cb.after_proj.to(torch.bfloat16)
        cb.adaln_proj.linear.to(torch.float32)  # adaln 保持 fp32
    model.control_proj_in.to(torch.float32)
    model.eval()
    # 控制网上卡：int8 常驻 4.2GB + bf16 层，激活期全在 cuda（采样期
    # hidden_states 在 cuda:0；CPU 常驻会撞 "cuda:0 and cpu"）。
    # 24GB 卡：transformer int8 常驻 + 控制网 4.2GB + 激活，余量充足。
    if torch.cuda.is_available():
        model.to("cuda")
    info = {"curve": curve, "injection_layers": injection_layers,
            "post_norm": post_norm}
    print(f"[minimax-h3] fun controlnet ready（int8 {n_q} 层 / "
          f"{len(injection_layers)} 块 / curve={curve}） {time.time()-t0:.1f}s",
          flush=True)
    return model, info


class _FunControlPatch:
    """控制网运行时载体：transformer wrapper（包装 forward，注入到 injection
    层）。参考 ComfyUI MiniMaxH3FunControlPatch（patches_replace["dit"]
    [("double_block", i)]），diffusers 侧用同名机制 patch
    transformer.transformer_blocks[i].forward。

    init_stream 复刻 ComfyUI：patchify 控制 latent（196 维）→ control_proj_in
    替换打包序列视频行（**保留视频行本体内容**，音频/文本行透传）→
    before_proj(c) + pristine h 残差相加。step：控制块 forward → after_proj 残差。"""

    def __init__(self, model, info, strength=1.0):
        self.model = model
        self.info = info
        self.strength = float(strength)
        self.layers = list(info["injection_layers"])
        self.curve = bool(info["curve"])
        self.control_rows = None      # (S, hidden) bf16 控制流
        self.pristine_rows = None     # 层 0 入口 stash
        self.pristine_out = None      # pristine h_after_block0
        self.control_rows_out = None  # pristine 控制流 after block0
        self.control_latent_rows = None  # (target_rows,196) fp32 CPU
        self.target_video_rows = None    # 目标视频行数
        self.audio_rows = None           # 音频行数
        self.video_start_pos = None      # packed 序列里目标视频起始行号
        self.device = None
        self.dtype = None
        self._installed = False
        self._saved_forwards = {}
        self._saved_loop_step = None

    # ---- ComfyUI prepare_control_latent 的精简复刻（仅控制视频路径，无
    # mask/source——inpaint 控制是后续阶段，v1 不实现）----
    def prepare_control(self, control_video, pipe, canvas_h, canvas_w,
                        num_target_video_rows, num_audio_rows):
        """灰度控制视频 → patchified 196 维控制流（fp32 CPU）。

        control_video：对象 dict（frames list[PIL] 或 path）。与生成参数
        对齐：帧数 → latent 帧 → 目标视频行数（17n+5 → video_latent_num_frames
        → ×rows_per_frame），尺寸 → 生成画布。"""
        import numpy as np
        import torch
        from diffusers.modular_pipelines.minimax_h3.before_denoise import (
            patchify_video_latents)

        vdata = control_video
        if isinstance(vdata, dict) and vdata.get("frames"):
            frames = list(vdata["frames"])
        elif isinstance(vdata, dict) and vdata.get("path"):
            frames = _decode_video_reference(vdata["path"])["frames"]
        else:
            raise ValueError("minimax.h3: control_video 对象无 frames/path"
                             "（须为 load-video / video-depth 输出）")
        if not frames:
            raise ValueError("minimax.h3: control_video 无有效帧")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 控制画布 = 生成画布（_resize_cover：letterbox-crop 到精确宽高比再缩放）
        frames = [_resize_cover(f, canvas_w, canvas_h) for f in frames]
        vae = pipe.vae
        pixels = torch.from_numpy(
            np.stack([np.asarray(f) for f in frames])
        ).permute(3, 0, 1, 2).unsqueeze(0).to(device)
        # VideoX-Fun encode_control_video 语义：像素 [0,1] + 目标视频同款
        # pixel_mean/std 归一化 + latent (x-mean)/std 归一化 + mode() 确定性
        # （不是 sample()——随机采样会引入噪声产生网格伪影）。
        pixel_mean = torch.tensor(
            pipe.pixel_mean, device=device, dtype=torch.bfloat16
        ).view(1, -1, 1, 1, 1)
        pixel_std = torch.tensor(
            pipe.pixel_std, device=device, dtype=torch.bfloat16
        ).view(1, -1, 1, 1, 1)
        pixels_f = (pixels.to(torch.bfloat16).div(255.0) - pixel_mean) / pixel_std
        del pixels, frames
        with torch.no_grad():
            latents = vae.encode(pixels_f, return_dict=False)[0].mode()
        del pixels_f
        lm = torch.as_tensor(
            vae.config.latents_mean, dtype=torch.float32, device="cpu"
        ).view(1, -1, 1, 1, 1)
        ls = torch.as_tensor(
            vae.config.latents_std, dtype=torch.float32, device="cpu"
        ).view(1, -1, 1, 1, 1)
        latents = ((latents.float().cpu() - lm) / ls).to(device=device,
                                                          dtype=torch.float32)
        del lm, ls
        patch = tuple(getattr(pipe, "patch_size", (1, 2, 2)))
        rows = patchify_video_latents(latents, patch)  # (target_rows, 24*4)
        del latents
        if rows.shape[0] != num_target_video_rows:
            raise ValueError(
                f"minimax.h3: 控制视频 latent 行数 {rows.shape[0]} != "
                f"目标视频行数 {num_target_video_rows}（帧数/分辨率未对齐——"
                f"须与生成参数 17n+5 帧、相同画布一致）")
        # 补到 196 通道（49×4）：ComfyUI pad_to_patch_size 语义（掩码/源通道
        # 零填充），本实现只有控制通道（24），其余 25 通道补零
        patch_dim = 49 * patch[0] * patch[1] * patch[2]
        if rows.shape[1] < patch_dim:
            rows = torch.nn.functional.pad(
                rows, (0, patch_dim - rows.shape[1]))
        elif rows.shape[1] > patch_dim:
            raise ValueError(
                f"minimax.h3: 控制流列数 {rows.shape[1]} > {patch_dim}"
                f"（模型只支持 49 通道）")
        self.control_latent_rows = rows  # fp32 CPU
        self.target_video_rows = int(num_target_video_rows)
        self.audio_rows = int(num_audio_rows)
        self.video_start_pos = None  # install() 时按打包序列推
        print(f"[minimax-h3] fun control latent rows={rows.shape[0]} "
              f"patch_dim={rows.shape[1]}", flush=True)
        return self

    # ---- ComfyUI init_stream：c = before_proj(proj(rows)) 替换视频行 + h 残差 ----

    def install(self, transformer):
        """VideoX-Fun 机制：替换整个 transformer.forward 为控制版（控制块栈
        先跑产 hints，主流块栈逐层注入）。保存原 forward 以便 restore。"""
        tr = transformer
        self._tr = tr
        self._saved_forward = tr.forward
        patch = self

        def control_forward(hidden_states, audio_hidden_states,
                            encoder_hidden_states, timestep, timestep_indices,
                            token_tags, position_ids, video_indices, audio_indices,
                            text_indices, attention_kwargs=None, return_dict=True):
            return patch._control_forward_impl(
                tr, hidden_states, audio_hidden_states, encoder_hidden_states,
                timestep, timestep_indices, token_tags, position_ids,
                video_indices, audio_indices, text_indices,
                attention_kwargs=attention_kwargs, return_dict=return_dict)

        tr.forward = control_forward
        self._installed = True
        return self

    def restore(self):
        if getattr(self, "_installed", False) and getattr(self, "_tr", None) is not None:
            self._tr.forward = self._saved_forward
            self._installed = False
        self.control_rows = None
        import gc
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    def _control_forward_impl(self, tr, hidden_states, audio_hidden_states,
                              encoder_hidden_states, timestep, timestep_indices,
                              token_tags, position_ids, video_indices, audio_indices,
                              text_indices, attention_kwargs=None, return_dict=True):
        """VideoX-Fun MiniMaxH3ControlTransformer3DModel.forward 复刻：
        1. 组装 packed_hidden_states（同原版）
        2. 控制块栈先跑产 hints（控制流初始化 = 主流克隆视频行替换控制投影）
        3. 主流块栈逐层注入 hints（注入层块输出 += hint * strength）
        """
        import torch
        from diffusers.models.transformers.transformer_minimax_h3 import (
            MiniMaxH3TransformerOutput, MINIMAX_H3_MODALITY_NUM)
        from diffusers.models.modeling_utils import get_parameter_dtype

        sequence_length = position_ids.shape[0]
        rotary_emb = tr.rope(position_ids)

        # 1. 组装 packed（同原版）
        video_embeds = tr.proj_in(hidden_states.to(get_parameter_dtype(tr.proj_in)))
        audio_embeds = tr.audio_proj_in(audio_hidden_states.to(get_parameter_dtype(tr.audio_proj_in)))
        text_embeds = tr.context_embedder(encoder_hidden_states.to(get_parameter_dtype(tr.context_embedder)))
        text_embeds = tr.token_refiner(text_embeds)
        packed = text_embeds.new_zeros((text_embeds.shape[0], sequence_length, text_embeds.shape[-1]))
        packed = packed.index_copy(1, text_indices, text_embeds)
        packed = packed.index_copy(1, video_indices, video_embeds.to(text_embeds.dtype))
        packed = packed.index_copy(1, audio_indices, audio_embeds.to(text_embeds.dtype))

        temb = tr.time_proj(timestep)
        temb = tr.time_embedder(temb.to(get_parameter_dtype(tr.time_embedder)))
        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags

        # 2. 控制块栈产 hints（VideoX-Fun：控制流 = packed 克隆，视频行替换控制投影）
        hints = None
        if self.control_latent_rows is not None:
            control_rows = self.control_latent_rows.to(packed.device, packed.dtype)
            if control_rows.ndim == 2:  # (rows,196) → (1,rows,196)
                control_rows = control_rows.unsqueeze(0)
            control_embeds = self.model.control_proj_in(
                control_rows.to(self.model.control_proj_in.weight.dtype))
            c = packed.clone()
            c = c.index_copy(1, video_indices, control_embeds.to(packed.dtype))
            # 控制块栈：块0 用 before_proj(c) + packed，后续块直接跑
            skips = []
            for n, cb in enumerate(self.model.control_blocks):
                if n == 0:
                    # before_proj 权重可能 fp32（非量化层）——对齐其 dtype 后
                    # 转回 packed dtype（后续控制块的 norm/attn 期望 packed dtype）
                    bp_out = cb.before_proj(c.to(cb.before_proj.weight.dtype))
                    c = (bp_out + packed.to(bp_out.dtype)).to(packed.dtype)
                c = cb(c, temb, adaln_indices, rotary_emb)
                # VideoX-Fun VIDEOX_OFFLOAD_VACE_LATENTS：skip 立即落 CPU——
                # 10 个 hints 全留 GPU 会多占 ~4GB（exec 2342 OOM 实证），
                # 注入时逐层移回（同时只有 1 个 hint 在卡）。
                skips.append(cb.after_proj(c).to(packed.dtype).to("cpu"))
            # skip 只留视频行（control_apply_audio=False，音频/文本行置零）
            hints = [self._only_video_rows(s, video_indices) for s in skips]
            # 控制块栈跑完：释放控制流激活（exec 2343 OOM：c + 10 块激活与
            # 主流块栈共存起峰。hints 已 CPU，主流栈只需要 hints）
            del c, skips, control_embeds, control_rows
            import gc as _gc
            _gc.collect()
            torch.cuda.empty_cache()

        # 3. 主流块栈，逐层注入 hints
        layer_to_hint = {}
        if hints is not None:
            for n, layer_i in enumerate(self.layers):
                layer_to_hint[layer_i] = hints[n]
        for i, block in enumerate(tr.transformer_blocks):
            hidden_states = block(packed, temb, adaln_indices, rotary_emb)
            packed = hidden_states
            if i in layer_to_hint:
                packed = packed + layer_to_hint[i].to(packed.device) * self.strength

        # 4. 输出头（同原版）
        hidden_states = tr.norm_out(packed, temb, timestep_indices).to(
            get_parameter_dtype(tr.proj_out))
        video_output = tr.proj_out(hidden_states).index_select(1, video_indices)
        audio_output = tr.audio_proj_out(hidden_states).index_select(1, audio_indices)
        if not return_dict:
            return (video_output, audio_output)
        return MiniMaxH3TransformerOutput(sample=video_output, audio_sample=audio_output)

    def _only_video_rows(self, skip, video_indices):
        """只保留视频行的 skip，其余行置零——VideoX-Fun control_apply_audio=False
        语义：skip 只注入视频行。非视频行（文本/音频/条件）的 skip 是控制块
        对非控制信号的投影残值，叠加到主流会污染（网格伪影根源）。"""
        import torch
        out = torch.zeros_like(skip)
        vid = video_indices
        if vid.device != skip.device:
            vid = vid.to(skip.device)
        out[:, vid, :] = skip[:, vid, :]
        return out

def _enable_adaln_curves(model, grid=1025, curve_dim=8):
    """Comfy-Org pruned（adaln curves）checkpoint 结构适配（2026-11-24，

    为 Viggle-Animate pruned 权重加入）。pruned 格式把全模型的时间嵌入
    换成 (grid, curve_dim) 查找表：t∈[0,1] → 表行线性插值 → 所有 adaln
    投影直接消费 curve_dim 维向量且**不再过 SiLU**（表值已是曲线终值）。
    与 ComfyUI 的 use_adaln_curves 分支逐字一致
    （comfy/ldm/minimax/model.py:744-751）。time_embedder 的 4 个权重
    在 pruned checkpoint 里保留但不参与前向（加载时过滤）。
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

    # norm_out（MiniMaxH3AdaLayerNormOut）：linear 换 8 输入 + 去 SiLU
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
    print(f"[minimax-h3] adaln curves 模式启用（grid={grid} "
          f"curve_dim={curve_dim}，pruned checkpoint）", flush=True)


def _attach_lora(model, path, strength=1.0):
    """ComfyUI 格式 turbo LoRA 手动挂载到 _Int8DequantLinear 旁路。

    不走 PEFT / MiniMaxH3LoraLoaderMixin：PEFT 只认 nn.Linear（真机实测
    '_Int8DequantLinear is not supported'），且 ComfyUI LoRA 用**融合层命名**
    （attn.qkv_proj / mlp.fc1），需与官方转换函数同序拆分映射到 diffusers 名：
    qkv 按输出维 chunk(3) → to_q/to_k/to_v；fc1 做 [gate;value]→[value;gate]
    交换 → ff.net.0.proj；fc2 → ff.net.2；out_proj → attn.to_out.0。
    缩放 = alpha / rank × strength。
    """
    import re
    from safetensors import safe_open
    pairs = {}
    unmatched = []
    with safe_open(path, framework="pt") as f:
        for k in f.keys():
            m = re.match(
                r"diffusion_model\.(.+)\.(lora_A\.weight|lora_B\.weight|alpha)$", k)
            if m:
                pairs.setdefault(m.group(1), {})[m.group(2)] = f.get_tensor(k)
    if not pairs:
        raise ValueError(f"LoRA 文件无 ComfyUI 格式 key：{path}")

    def targets(orig):
        # ComfyUI 的 blocks.N 对应 diffusers 的 transformer_blocks.N；
        # refiner_blocks.N 对应 token_refiner.refiner_blocks.N（真机实测命名）
        if orig.startswith("blocks."):
            orig = "transformer_" + orig
        elif orig.startswith("refiner_blocks."):
            orig = "token_refiner." + orig
        if orig.endswith(".attn.qkv_proj"):
            p = orig[: -len(".attn.qkv_proj")] + ".attn"
            return [(f"{p}.to_q", 3, 0, False), (f"{p}.to_k", 3, 1, False),
                    (f"{p}.to_v", 3, 2, False)]
        if orig.endswith(".attn.out_proj"):
            return [(orig[: -len(".out_proj")] + ".to_out.0", 1, 0, False)]
        if orig.endswith(".mlp.fc1"):
            return [(orig[: -len(".mlp.fc1")] + ".ff.net.0.proj", 1, 0, True)]
        if orig.endswith(".mlp.fc2"):
            return [(orig[: -len(".mlp.fc2")] + ".ff.net.2", 1, 0, False)]
        return []

    n, skipped = 0, 0
    for orig, tensors in pairs.items():
        A = tensors.get("lora_A.weight")  # (rank, in)
        B = tensors.get("lora_B.weight")  # (out, rank)
        if A is None or B is None:
            continue
        alpha = tensors.get("alpha")
        scale = (float(alpha.flatten()[0]) / A.shape[0]
                 if alpha is not None else 1.0) * strength
        for mod_path, parts, idx, swap in targets(orig):
            try:
                mod = model.get_submodule(mod_path)
            except AttributeError:
                skipped += 1
                unmatched.append(mod_path)
                continue
            if not isinstance(mod, _Int8DequantLinear):
                skipped += 1
                unmatched.append(mod_path)
                continue
            Bi = torch.chunk(B, parts, dim=0)[idx] if parts > 1 else B
            if swap:
                half = Bi.shape[0] // 2
                Bi = torch.cat([Bi[half:], Bi[:half]], dim=0)
            mod.add_lora(A, Bi, scale)
            n += 1
    print(f"[minimax-h3] LoRA 挂载 {n} 层（{len(pairs)} 对，跳过 {skipped}）",
          flush=True)
    # **未匹配 key 点名**（对齐 ComfyUI load_lora_for_models 的
    # `NOT LOADED xxx` 告警）——静默失败是最难排查的一类问题：LoRA 看起来
    # 挂上了、流程 success、效果却完全没变。这里把前几个未匹配层名打出来，
    # 便于直接对着 transformer 的模块名改映射。
    if unmatched:
        print(f"[minimax-h3] ⚠ LoRA 有 {len(unmatched)} 个目标层未匹配"
              f"（样例 {unmatched[:5]}）——检查 key 命名/融合层拆分映射",
              flush=True)
    if n == 0:
        raise ValueError(
            f"LoRA 未挂到任何层——key 命名与 transformer 不匹配"
            f"（样例 {unmatched[:5]}）")


def _attach_loras(model, lora_spec, default_scale=1.0):
    """逗号分隔多 LoRA 挂载：'a.safetensors,b.safetensors@0.8'。

    单项可带 @strength 后缀（缺省用 default_scale）。用于 akatz
    character-swap 配方（swap LoRA + turbo8 双挂 strength 1.0）等场景。
    """
    for item in str(lora_spec or "").split(","):
        item = item.strip()
        if not item:
            continue
        name, _, s = item.partition("@")
        scale = float(s) if s else float(default_scale)
        lora_path = _require_file(
            os.path.join(H3_DIR, "loras", name.strip()), "LoRA")
        _attach_lora(model, lora_path, scale)


def _build_video_vae(path, dtype):
    """video_vae 加载。

    【重大踩坑】Comfy-Org 的 int8 video_vae 是**自定义几何**（官方 klvae
    AutoencoderKLLegacy，22 帧→6 latent 帧），与 diffusers 内置
    AutoencoderKLMiniMaxH3（7 latent 帧，配套 H3 管道的 clip_length=17
    chunking）**本质不兼容**——key 映射能全对上（missing=0）但 encode
    行为不同，真机实测往返相关仅 0.23（花屏）。必须用 HF 官方仓库的
    **diffusers 版权重**（vae/ 目录 3 分片，from_pretrained 原生加载，
    真机实测往返相关 0.986）。
    path：diffusers 目录（推荐）或 int8 单文件（回退，已知不兼容仅留档）。
    """
    from diffusers import AutoencoderKLMiniMaxH3

    t0 = time.time()
    if os.path.isdir(path):
        import torch
        dt = torch.bfloat16 if dtype == "bf16" else torch.float32
        vae = AutoencoderKLMiniMaxH3.from_pretrained(path, torch_dtype=dt)
        vae.eval()
        print(f"[minimax-h3] video_vae ready（diffusers 原生） "
              f"{time.time()-t0:.1f}s", flush=True)
        return vae
    cfg = AutoencoderKLMiniMaxH3.load_config(
        os.path.join(H3_CONFIG_DIR, "video_vae", "config.json"))
    raw = _dequant_safetensors(path)
    sd = _remap_video_vae(raw)
    del raw
    vae = AutoencoderKLMiniMaxH3.from_config(cfg)
    _load_dequant_and_materialize(vae, sd)
    del sd
    vae.eval()
    print(f"[minimax-h3] video_vae ready {time.time()-t0:.1f}s", flush=True)
    return vae


def _build_audio_vae(path, dtype):
    """官方权重（diffusers 命名，weight_g/weight_v 参数化齐整）直读。"""
    from diffusers import AutoencoderKLMiniMaxH3Audio
    from safetensors.torch import load_file

    t0 = time.time()
    cfg = AutoencoderKLMiniMaxH3Audio.load_config(
        os.path.join(H3_CONFIG_DIR, "audio_vae", "config.json"))
    vae = AutoencoderKLMiniMaxH3Audio.from_config(cfg)
    _load_dequant_and_materialize(vae, load_file(path))
    vae.eval()
    print(f"[minimax-h3] audio_vae ready {time.time()-t0:.1f}s", flush=True)
    return vae


def _build_text_encoder(path, dtype):
    """Qwen3VL-32B 完整加载（含 vision tower）：量化层 int8 动态推理（~26GB 常驻），
    非量化层（embedding/norm/bias）原精度直载。"""
    import torch
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    t0 = time.time()
    cfg = Qwen3VLConfig.from_pretrained(
        os.path.join(H3_CONFIG_DIR, "text_encoder"))
    base, scales, convrot = _split_quant_sd(path)
    # Comfy-Org 的 TE 是**截断版**（H3 只读 hidden_states[50]，剪掉后 14 层
    # 省 10GB+）：文件文本层 0~49 / visual 层 0~26，而官方 config 是 64 层——
    # 按文件实际层数覆盖 config 再实例化（真机实测缺层 layers.50+ 报错）。
    import re
    n_text = max(int(m.group(1)) for k in base
                 if (m := re.search(r"model\.layers\.(\d+)\.", k))) + 1
    n_vis = max((int(m.group(1)) for k in base
                 if (m := re.search(r"visual\.blocks\.(\d+)\.", k))),
                default=-1) + 1
    if getattr(cfg, "text_config", None) is not None:
        if cfg.text_config.num_hidden_layers != n_text:
            print(f"[minimax-h3] TE 截断版：text layers "
                  f"{cfg.text_config.num_hidden_layers} -> {n_text}", flush=True)
            cfg.text_config.num_hidden_layers = n_text
    if n_vis > 0 and getattr(cfg, "vision_config", None) is not None:
        vc = cfg.vision_config
        for attr in ("depth", "num_hidden_layers"):
            if getattr(vc, attr, None) is not None and getattr(vc, attr) != n_vis:
                print(f"[minimax-h3] TE 截断版：vision {attr} "
                      f"{getattr(vc, attr)} -> {n_vis}", flush=True)
                setattr(vc, attr, n_vis)
    # Comfy-Org 的 TE key 是 Qwen3VLModel 级别命名（visual.* / model.layers.*），
    # ForConditionalGeneration 的参数路径多一层包装（model.visual.* /
    # model.language_model.layers.*）——真机实测映射规则如下：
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
        # transformers API：直接构造（from_config 是 diffusers 的 ConfigMixin，
        # transformers 模型没有——真机实测 AttributeError）
        te = Qwen3VLForConditionalGeneration(cfg)
    n_q, missing = _materialize_mixed(te, base, scales, "text_encoder",
                                      zero_fill_missing=True,
                                      convrot_sd=convrot)
    del base, scales, convrot
    # 截断版无 final norm——这是 Comfy-Org 的精心设计而非缺失：H3 读
    # hidden_states[50] 需 pre-norm 语义（官方 64 层模型的中间层输出）；
    # transformers 的 hidden_states 元组最后一项是 final norm 后的输出，
    # 若 norm 存在，50 层模型的 hidden_states[50] 就变成 post-norm（语义错）。
    # 置 Identity 跳过后，hidden_states[50] = layer 49 原始输出 ✓
    lm = getattr(getattr(te, "model", None), "language_model", None)
    if lm is not None and getattr(lm, "norm", None) is not None:
        import torch.nn as _nn
        lm.norm = _nn.Identity()
        print("[minimax-h3] TE final norm -> Identity（截断版 pre-norm 语义）",
              flush=True)
    # diffusers 的 get_qwen3vl_prompt_embeds 有硬校验：config 层数必须 >50，
    # 否则拒绝（它担心 50 层模型的 hidden_states[50] 是 post-norm）。但校验读的
    # 是 config 字段而非实际模块树——我们 norm 已是 Identity，hidden_states[50]
    # 恰为第 50 层 pre-norm 输出，与官方 64 层模型的 hidden_states[50] 语义一致
    # （这正是 Comfy-Org 截断版的设计）。把 config 字段改回 51 通过校验。
    if getattr(getattr(te, "config", None), "text_config", None) is not None:
        te.config.text_config.num_hidden_layers = n_text + 1
    # LM head 与 final norm 不随 checkpoint，missing 只许是它们
    bad = [k for k in missing if not k.startswith(("lm_head",))]
    bad = [k for k in bad if "norm" not in k]
    if bad:
        raise ValueError(f"text_encoder 缺层：{bad[:5]}")
    te.eval()
    print(f"[minimax-h3] text_encoder ready（int8 动态 {n_q} 层）"
          f" {time.time()-t0:.1f}s", flush=True)
    return te


# ---------------------------------------------------------------------------
# 投影 TE（ClipProj）：4B 基座 + 学习到的投影矩阵，冒充 32B 文本塔
# ---------------------------------------------------------------------------
# 背景（NicoLab28/ClipProj-MiniMax-H3 v3.1，真机对拍 diffusers 0.42.1）：
#   H3 的条件 = Qwen3-VL-32B 第 50 层 hidden（维度 5120）。投影 TE 用一个
#   4B 模型的第 `tap` 层 hidden（维度 2560）+ 一个校准出来的映射，去近似它。
#   校准目标是 **32B 的 nvfp4-awq 版**（metadata `source`），我们跑 int8_convrot
#   —— 实测偏移量级 ≤1%%（animede 项目的 RMS 实测 0.61~0.96%%、cosine 1.0000）。
#
# 为什么不在算子里自己拼 token/vision：
#   fl2va 的 `<Picture i>: ` 标签 + vision block 拼接在 diffusers 的
#   MiniMaxH3FL2VATextEncoderStep.__call__ 里。我们只要让
#   `get_qwen3vl_prompt_embeds` 拿到的对象"看起来像 32B"，token 拼接逻辑就
#   完全复用官方实现，投影只在最末端发生 —— 少一份要跟着 diffusers 改的代码。
_PROJ_OUT_LAYER = 50          # H3 读 hidden_states[50]
_PROJ_TAP_DEFAULT = 24        # 4B 侧取值层（v3.1 metadata 默认）


class _HiddenStatesShim:
    """`text_encoder.model(...)` 的返回壳：只提供 .hidden_states。"""

    def __init__(self, hidden_states):
        self.hidden_states = hidden_states


def _load_projection(path):
    """读 ClipProj safetensors → {'weights','biases','mean_in','std_in',
    'mean_out','std_out','sink','tap','mlp'}。

    自适应 linear / MLP 两种形态，**且自适应权重的两种内存布局**：
      v3.1（26MB，linear）实测：`W` 是 **[d_in, d_out] = [2560, 5120]**，**无 bias**
      v3.1-mlp（503MB）：`mlp.0.weight [32768,2560]` + `mlp.2.weight [5120,32768]`
    两类都统一成 `F.linear` 要的 (out, in)。

    维度以 `metadata.d_in/d_out` 为权威，缺失时回退到 `mean_in/mean_out`
    的形状——比从权重形状猜可靠（权重可能是转置的）。
    """
    from safetensors.torch import load_file

    sd = load_file(path)
    meta = {}
    try:  # safetensors 的 metadata 要先读 header
        import json as _json
        import struct
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            meta = _json.loads(f.read(n)).get("__metadata__") or {}
    except Exception:  # noqa: BLE001 - metadata 只是提示，缺了不影响主流程
        meta = {}

    def _need(key):
        if key not in sd:
            raise ValueError(f"投影矩阵缺 {key}（{path}）")
        return sd[key]

    mean_in = _need("mean_in").float()
    mean_out = _need("mean_out").float()
    d_in = int(meta.get("d_in") or mean_in.shape[0])
    d_out = int(meta.get("d_out") or mean_out.shape[0])

    w2d = sorted(((k, v) for k, v in sd.items() if v.ndim == 2),
                 key=lambda kv: kv[0])
    if not w2d:
        raise ValueError(f"投影矩阵里没有 2D 权重（{path}）")
    n_layer = len(w2d)
    weights, biases = [], []
    for idx, (k, w) in enumerate(w2d):
        w = w.float()
        if n_layer == 1:
            # 单层线性：目标 (d_out, d_in)
            if tuple(w.shape) != (d_out, d_in):
                w = w.t()
        elif idx == 0:
            # 第一层：输入维必须在第 1 维 → 目标 (hidden, d_in)
            if w.shape[1] != d_in:
                w = w.t()
        elif idx == n_layer - 1:
            # 最后一层：输出维必须在第 0 维 → 目标 (d_out, hidden)
            if w.shape[0] != d_out:
                w = w.t()
        # 中间层不动（对称的 hidden→hidden）
        weights.append(w.contiguous())
        bkey = k.rsplit(".", 1)[0] + ".bias"
        biases.append(sd[bkey].float().contiguous() if bkey in sd else None)

    if tuple(weights[0].shape[1:]) != (d_in,) or \
            tuple(weights[-1].shape[:1]) != (d_out,):
        raise ValueError(
            f"投影矩阵维度对不上：in={d_in} out={d_out}"
            f" 权重={[tuple(w.shape) for w in weights]}")

    tap = int(meta.get("tap") or _PROJ_TAP_DEFAULT)
    proj = {
        "weights": weights, "biases": biases,
        "mean_in": mean_in, "std_in": _need("std_in").float(),
        "mean_out": mean_out, "std_out": _need("std_out").float(),
        "sink": sd.get("sink_out") if "sink_out" in sd else None,
        "tap": tap, "mlp": n_layer > 1,
        "in_dim": int(d_in), "out_dim": int(d_out),
        "meta": meta,
    }
    print(f"[minimax-h3] 投影矩阵 {os.path.basename(path)}："
          f"{'MLP' if proj['mlp'] else 'linear'} "
          f"{d_in}→{d_out} tap={tap} "
          f"cos_test={meta.get('cos_test', '?')} "
          f"source={meta.get('source_model') or meta.get('source', '?')}",
          flush=True)
    return proj


class _PrecomputedTextEncoder(torch.nn.Module):
    """cond 已由上游 encode 节点算好：`.model()` 直接吐出来，不跑前向。

    用途：gen 收 cond 时短路编码（同一 prompt 多次生成不重复编码）。
    仍然完整走 diffusers 的 text_encoder block（token/vision 照常拼），
    只是最末端不调模型 —— 这样 fl2va/ref2va 的分支处理一行都不用改。
    """

    def __init__(self, embeds, out_layer=_PROJ_OUT_LAYER):
        super().__init__()
        self.register_buffer("_embeds", embeds.detach().clone(), persistent=False)
        self._out_layer = int(out_layer)
        from types import SimpleNamespace
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(num_hidden_layers=self._out_layer + 1))

    @property
    def dtype(self):
        return self._embeds.dtype

    def model(self, **_kwargs):
        return _HiddenStatesShim(
            [None] * self._out_layer + [self._embeds])


class _ProjectedTextEncoder(torch.nn.Module):
    """Qwen3-VL-4B + 投影矩阵，对外伪装成 Qwen3-VL-32B 的 conditioner。

    契约（get_qwen3vl_prompt_embeds 只看这两条）：
      .config.text_config.num_hidden_layers > out_layer  → 通过层数校验
      .model(...) 返回 .hidden_states，第 out_layer 项即投影后的条件
    """

    def __init__(self, base, proj, out_layer=_PROJ_OUT_LAYER):
        super().__init__()
        import torch.nn as nn  # noqa: F401 - 保持与其他族的 import 风格一致

        self.base = base
        self.tap = int(proj["tap"])
        self._out_layer = int(out_layer)
        self._mlp = bool(proj["mlp"])
        for i, w in enumerate(proj["weights"]):
            self.register_buffer(f"w{i}", w, persistent=False)
            b = proj["biases"][i]
            self.register_buffer(f"b{i}",
                                 b if b is not None else torch.zeros(w.shape[0]),
                                 persistent=False)
        self.register_buffer("mean_in", proj["mean_in"], persistent=False)
        self.register_buffer("std_in", proj["std_in"], persistent=False)
        self.register_buffer("mean_out", proj["mean_out"], persistent=False)
        self.register_buffer("std_out", proj["std_out"], persistent=False)
        if proj["sink"] is not None:
            self.register_buffer("sink_out", proj["sink"].float(), persistent=False)
        self.n_proj = len(proj["weights"])
        from types import SimpleNamespace
        # 伪装成"层数足够"的 32B：out_layer+1 让官方校验放行
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(num_hidden_layers=self._out_layer + 1))

    @property
    def dtype(self):
        return next(self.base.parameters()).dtype

    def project(self, h):
        """4B hidden → 归一化 → (MLP) → 反归一化 → cond。"""
        import torch.nn.functional as F

        dev = h.device
        mean_in = self.mean_in.to(dev)
        std_in = self.std_in.to(dev)
        x = (h.float() - mean_in) / std_in
        for i in range(self.n_proj):
            w = getattr(self, f"w{i}").to(dev)
            b = getattr(self, f"b{i}").to(dev)
            x = F.linear(x, w, b)
            if i < self.n_proj - 1:
                x = F.gelu(x)
        x = x * self.std_out + self.mean_out
        if hasattr(self, "sink_out"):
            # token 0 是 attention sink（发布方实现：单独赋常数）
            x = torch.cat(
                [self.sink_out.view(1, 1, -1).expand(x.shape[0], 1, -1),
                 x[:, 1:]], dim=1)
        return x

    def model(self, **kwargs):
        kwargs.pop("output_hidden_states", None)
        # 输入按基座实际所在设备搬（上层按 _execution_device 建张量，两者未必一致）
        import torch as _t
        try:
            dev = next(self.base.parameters()).device
        except StopIteration:
            dev = None
        if dev is not None:
            kwargs = {k: (v.to(dev) if _t.is_tensor(v) else v)
                      for k, v in kwargs.items()}
        out = self.base.model(output_hidden_states=True, **kwargs)
        h = out.hidden_states[self.tap]
        cond = self.project(h)
        return _HiddenStatesShim([None] * self._out_layer + [cond])


def _build_projected_te(proj_path, base_repo, quant="bnb-4bit", tap=0):
    """装配投影 TE：4B 基座（可量化）+ 投影矩阵。

    base_repo 可以是仓库 id 或本地目录（共享盘优先）。quant：
      none / bnb-4bit（NF4，3.11GB）/ bnb-8bit。4B 很小，默认量化即可常驻。
    tap>0 时覆盖矩阵自带的层号（v3.1 默认 24）。
    """
    import torch
    from transformers import (Qwen3VLConfig, Qwen3VLForConditionalGeneration)

    t0 = time.time()
    if not os.path.exists(proj_path):
        raise ValueError(f"minimax-h3: 投影矩阵不存在（{proj_path}）")
    proj = _load_projection(proj_path)
    if tap and int(tap) > 0:
        proj["tap"] = int(tap)

    cfg = Qwen3VLConfig.from_pretrained(base_repo)
    quant = (quant or "none").lower()
    kw = {"dtype": torch.bfloat16}
    if quant.startswith("bnb"):
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=quant.endswith("4bit"),
            load_in_8bit=quant.endswith("8bit"),
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16)
    base = Qwen3VLForConditionalGeneration.from_pretrained(base_repo, **kw)
    base.eval()
    # 必须上卡：get_qwen3vl_prompt_embeds 按 `components._execution_device`（cuda）
    # 建 input_ids/vision 张量，基座留 CPU 会在 index_select 报设备不一致
    # （真机：`Expected all tensors to be on the same device, but got index is
    #  on cuda:0, different from other tensors on cpu`）。
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = base.to(dev)
    # 4B 的 hidden 维度必须与投影矩阵的输入维一致（防拿错矩阵）
    hid = int(getattr(base.config, "text_config").hidden_size)
    if hid != proj["in_dim"]:
        raise ValueError(
            f"投影矩阵输入维 {proj['in_dim']} 与基座 hidden {hid} 不符"
            f"（基座选错？4B 应与 mmh3-4b-* 矩阵配对）")
    te = _ProjectedTextEncoder(base, proj, out_layer=_PROJ_OUT_LAYER)
    # 投影 buffer（W/mean/std/sink）默认在 CPU，必须与基座同设备，否则
    # project() 里 `h - mean_in` 直接报 "found at least two devices"
    te = te.to(dev)
    # 与 32B 路径一致：挂 sentinel 让 diffusers 的设备推断拿到 cuda
    class _ExecDeviceSentinel:
        execution_device = "cuda"
    te._hf_hook = _ExecDeviceSentinel()
    print(f"[minimax-h3] 投影 TE ready（4B[{quant}] + "
          f"{'MLP' if proj['mlp'] else 'linear'} tap={proj['tap']}）"
          f" {time.time()-t0:.1f}s", flush=True)
    return te


_EXEC_DEV_PATCHED = False


def _ensure_exec_device_robust():
    """让 `ModularPipeline._execution_device` 在本项目的自写 offload hook 下可用。

    真机报错（H3 encode 首次调用，diffusers 0.42.1）：
      AttributeError: 'MiniMaxH3ModularPipeline' object has no attribute
      '_execution_device'
    根因：该 property 内部走 `_get_group_onload_device()` / `self.device`，
    在不带 accelerate group-offload hook 的模块上抛的是 AttributeError
    （函数契约只声明 ValueError）—— 属性访问协议因此转去 `__getattr__`，
    最终表现为“对象没这个属性”。这里只给 property 加一层兜底：group
    offload 场景仍走官方分支，行为不变。
    """
    global _EXEC_DEV_PATCHED
    if _EXEC_DEV_PATCHED:
        return
    try:
        from diffusers.modular_pipelines.modular_pipeline import ModularPipeline
    except Exception:  # noqa: BLE001 - 非 modular 栈不应阻塞调用
        return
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
    print("[minimax-h3] _execution_device 兜底已挂载", flush=True)


def _build_tokenizer_processor():
    """tokenizer + processor（官方 config 目录直读）。"""
    from transformers import Qwen2TokenizerFast, Qwen3VLProcessor

    tok = Qwen2TokenizerFast.from_pretrained(
        os.path.join(H3_CONFIG_DIR, "tokenizer"))
    proc = Qwen3VLProcessor.from_pretrained(
        os.path.join(H3_CONFIG_DIR, "processor"))
    # **VL 呈现像素预算钳制**（2026-12-07，exec 2237 S04Encode 三连 OOM
    # 实锤）：官方 processor longest_edge=16M ≈ 不缩放——6 图 + 22 帧视频
    # 参考原生分辨率进 ViT，序列 ~17k token，TE 前向在 24G 卡爆 22.7G。
    # 钳到 ~0.4M px/图（~384 token/图）：语义身份不受影响（细粒度外观
    # 走 VAE latent 行，不经 ViT）。env H3_VL_PIXEL_BUDGET 可调。
    # 视频参考需额外开 cap_pixels_per_frame（transformers 5.22 默认不
    # 给视频帧套像素上限，官方警告）——__call__ 在类型槽上，必须补类。
    try:
        _budget = int(os.environ.get("H3_VL_PIXEL_BUDGET", "393216"))
        for _p in (getattr(proc, "image_processor", None),
                   getattr(proc, "video_processor", None)):
            if _p is not None and hasattr(_p, "size"):
                _p.size = {"longest_edge": _budget,
                           "shortest_edge": min(65536, _budget)}
        _vp = getattr(proc, "video_processor", None)
        if _vp is not None:
            _cls = type(_vp)
            if not getattr(_cls, "_h3_cap_patched", False):
                _orig_vp_call = _cls.__call__

                def _capped_vp_call(self, *a, **k):
                    k.setdefault("cap_pixels_per_frame", True)
                    return _orig_vp_call(self, *a, **k)

                _cls.__call__ = _capped_vp_call
                _cls._h3_cap_patched = True
        print(f"[minimax-h3] VL pixel budget clamp: {_budget} px/img "
              f"(+ video cap_pixels_per_frame)", flush=True)
    except Exception as _e:
        print(f"[minimax-h3] VL pixel budget clamp failed (ignored): {_e}",
              flush=True)
    return tok, proc


def _build_schedulers(shift_video=None, shift_audio=None):
    """双 scheduler：video shift=12.0 / audio shift=3.0（官方契约）。
    shift 参数覆盖 config 值（shift 控动态范围/细节——官方 ComfyUI 工作流
    的可调项；None = 官方默认）。"""
    from diffusers import MiniMaxH3Scheduler

    cfg_path = os.path.join(H3_CONFIG_DIR, "scheduler", "scheduler_config.json")
    cfg = {}
    if os.path.isfile(cfg_path):
        import json as _json
        with open(cfg_path) as f:
            cfg = {k: v for k, v in _json.load(f).items()
                   if not k.startswith("_")}
    if shift_video is not None:
        cfg["shift"] = float(shift_video)
    sched = MiniMaxH3Scheduler.from_config(cfg) if cfg else MiniMaxH3Scheduler()
    acfg = {"shift": float(shift_audio)} if shift_audio is not None else {}
    audio_sched = MiniMaxH3Scheduler.from_config(acfg) if acfg \
        else MiniMaxH3Scheduler()
    return sched, audio_sched


def _decode_video_reference(path):
    """mp4 落盘文件 → VideoReference 素材（frames/fps/audio/sample_rate）。

    与服务端 /audios 同风格：ffmpeg/ffprobe 子进程（无 PyAV 依赖）。
    frames 解码为 PIL 列表（官方 VideoReference 接受 list[PIL]）；音频
    可选（无音轨返回 None）。
    """
    import subprocess

    from PIL import Image

    # ① 几何与帧率
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate",
         "-of", "csv=p=0", path],
        capture_output=True, text=True, timeout=60)
    if probe.returncode != 0 or not probe.stdout.strip():
        raise ValueError(f"ffprobe 无法解析视频: {path}: {probe.stderr[:200]}")
    w_s, h_s, rate_s = probe.stdout.strip().split(",")
    width, height = int(w_s), int(h_s)
    num, _, den = rate_s.partition("/")
    fps = float(num) / float(den) if den and float(den) else float(num)

    # ② 逐帧 rgb24 裸流
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path,
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, timeout=600)
    if raw.returncode != 0:
        raise ValueError(f"ffmpeg 视频解码失败: {raw.stderr[:200]}")
    frame_bytes = width * height * 3
    n_frames = len(raw.stdout) // frame_bytes
    if n_frames == 0:
        raise ValueError(f"视频无有效帧: {path}")
    frames = [
        Image.frombytes("RGB", (width, height),
                        raw.stdout[i * frame_bytes:(i + 1) * frame_bytes])
        for i in range(n_frames)]

    # ③ 音轨（可选）：f32le 双声道 32kHz
    audio, sample_rate = None, None
    snd = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path,
         "-vn", "-f", "f32le", "-acodec", "pcm_f32le",
         "-ac", "2", "-ar", "32000", "-"],
        capture_output=True, timeout=300)
    if snd.returncode == 0 and len(snd.stdout) >= 8:
        import numpy as np
        import torch
        pcm = np.frombuffer(snd.stdout, dtype=np.float32)
        if pcm.size >= 2:
            audio = torch.from_numpy(
                pcm.reshape(-1, 2).T.copy())  # (2, N)
            sample_rate = 32000
    return {"frames": frames, "fps": fps,
            "audio": audio, "sample_rate": sample_rate}


def _build_references(references_json):
    """references JSON → 官方 Reference 对象列表（ref2va 的输入构造）。

    格式：[{"type": "image"|"video"|"audio", "id": "<对象仓库 id>"}]
    顺序即语义（prompt 里的 <Picture i>/<Video k>/<Audio j> 标注按此编号）。
    上限：9 图 + 3 视频 + 3 音频 = 12（官方 checkpoint 文档值，setup step
    会再校验一遍）。音频参考不能单独出现。
    """
    import json as _json

    from diffusers.modular_pipelines.minimax_h3.references import (
        MiniMaxH3AudioReference, MiniMaxH3ImageReference,
        MiniMaxH3VideoReference)

    try:
        spec = _json.loads(references_json)
    except ValueError as e:
        raise ValueError(f"minimax.h3.gen: references JSON 解析失败: {e}")
    if not isinstance(spec, list) or not spec:
        raise ValueError("minimax.h3.gen: references 须为非空 JSON 数组")

    from app.main import store  # 延迟导入：插件注册时 main 未必就绪

    refs = []
    for i, item in enumerate(spec):
        if not isinstance(item, dict):
            raise ValueError(f"references[{i}] 须为对象 {{'type','id'}}")
        rtype, rid = item.get("type"), item.get("id")
        try:
            if rtype == "image":
                data = store.get(rid, "IMAGE")["data"]
                pil = data if not isinstance(data, list) else data[0]
                refs.append(MiniMaxH3ImageReference(image=pil))
            elif rtype == "video":
                path = item.get("path")
                if path:
                    # 落盘文件路径（POST /videos 返回的服务端路径）
                    if not os.path.isfile(path):
                        raise ValueError(
                            f"references[{i}] 视频文件不存在: {path}")
                    v = _decode_video_reference(path)
                else:
                    v = store.get(rid, "VIDEO")["data"]
                    if isinstance(v, dict) and v.get("path"):
                        # VIDEO 对象仓契约（app/video.py）：{"path","fps",
                        # "num_frames"}，帧本体在落盘 mp4 → 按路径解码
                        v = _decode_video_reference(v["path"])
                    # 否则为 gen 产物的内存形态：frames/fps/audio/sample_rate
                # strip_audio（2026-11-24，Viggle-Animate）：finetune 训练时
                # 视频参考不带音轨（ref_audio_t=0），默认跟随；显式
                # {"strip_audio": false} 才保留（原生 ref2va 行为）。
                _strip = bool(item.get("strip_audio", True))
                refs.append(MiniMaxH3VideoReference(
                    frames=v["frames"], fps=float(v.get("fps") or 24.0),
                    audio=None if _strip else v.get("audio"),
                    sample_rate=None if _strip else v.get("sample_rate")))
            elif rtype == "audio":
                a = store.get(rid, "AUDIO")["data"]
                refs.append(MiniMaxH3AudioReference(
                    audio=a["audio"], sample_rate=a.get("sample_rate")))
            else:
                raise ValueError(
                    f"references[{i}].type 须为 image/video/audio，"
                    f"收到 {rtype!r}")
        except (KeyError, TypeError) as e:
            raise ValueError(f"references[{i}] 对象不存在或类型不对: {e}")
    n_img = sum(1 for r in refs if r.kind == "image")
    n_vid = sum(1 for r in refs if r.kind == "video")
    n_aud = sum(1 for r in refs if r.kind == "audio")
    print(f"[minimax-h3] references: {n_img} 图 + {n_vid} 视频 + "
          f"{n_aud} 音频（上限 9/3/3）", flush=True)
    return refs


def _smooth_mask_temporal(mask_np, window=3):
    """遮罩时序多数表决（消 SAM3 逐帧抖动 → 消闪动）。

    (T,H,W) bool → 沿时间轴滑窗，某像素在窗口内多数帧为真才保留。
    逐帧分割模型（SAM3）在边缘/遮挡处会有 1~2 帧的翻转，反映到 patch 级
    就是编辑区边界跳变（真机表现为「闪动色块」）。3 帧多数表决能消掉这类
    高频抖动，同时不抹掉真实的运动（人的位移是连续多帧的）。
    """
    import numpy as np

    if window <= 1:
        return mask_np
    T = mask_np.shape[0]
    half = window // 2
    acc = np.zeros(mask_np.shape, dtype=np.int16)
    for off in range(-half, half + 1):
        idx = np.clip(np.arange(T) + off, 0, T - 1)
        acc += mask_np[idx].astype(np.int16)
    return acc > (window // 2) + (window % 2 == 1) - 1


def _patchify_mask(mask_np, patch_size, threshold=0.5):
    """(T, H, W) bool 遮罩 → packed (num_patches, 1) float32。

    与官方 patchify_video_latents 同序（frame-major→row-major）。

    **patch 判定用比例阈值而非 `any`**（真机修复）：旧实现「patch 内任一
    像素为真」会让边缘 patch 的判定极度敏感——同一人物在相邻帧里某个
    patch 命中 1 个像素就算编辑区、下一帧 0 个就不算，边界来回跳 → 画面
    闪动。改 `mean > threshold`（默认 0.5，多数像素）后边界稳定。
    threshold=0 等价旧的 any 行为（保留可回退）。
    """
    import numpy as np

    pt, ph, pw = patch_size
    T, H, W = mask_np.shape
    if T % pt or H % ph or W % pw:
        raise ValueError(
            f"遮罩形状 {(T, H, W)} 与 patch {patch_size} 不整除")
    v = mask_np.reshape(T // pt, pt, H // ph, ph, W // pw, pw)
    v = v.transpose(0, 2, 4, 1, 3, 5)  # (T/pt, H/ph, W/pw, pt, ph, pw)
    v = v.reshape(-1, pt * ph * pw)
    if float(threshold) <= 0.0:
        packed = v.any(axis=1)                      # 旧行为
    else:
        packed = v.mean(axis=1) > float(threshold)  # 多数表决
    return packed.astype(np.float32)[:, None]


def _memlog(tag):
    import torch as _t
    if _t.cuda.is_available():
        print(f"[memlog] {tag}: alloc={_t.cuda.memory_allocated()/1e9:.2f}G "
              f"reserved={_t.cuda.memory_reserved()/1e9:.2f}G", flush=True)


def _prepare_inpaint(pipe, inpaint_video, inpaint_mask, *,
                     soft_alpha=1.0, lock_ratio=0.0, num_steps=8,
                     cond_aug=0.999, mask_schedule="linear",
                     window_start=0.0, window_end=1.0,
                     mask_threshold=0.5, mask_smooth=3, mask_feather=0,
                     native=0, init_strength=1.0):
    """源视频 latent + 遮罩 → packed 混合上下文（人物替换等局部编辑）。

    机制（对齐 Relay/Comfy denoise-mask 语义）：denoise 每步后把遮罩外
    latent 拉回「源 latent 加噪到当前 σ」，加噪用与生成区同一份初始噪声
    （i==0 时从 block_state 捕获）。

    源约束强度旋钮（两者可叠加，详见 _InpaintHook._mix）：
    - soft_alpha：遮罩内生成权重（1.0=全自由；0.6=保留 40% 源结构锚姿态）
    - lock_ratio：前 N% 步数全图锁源（0=关；0.4=前 40% 步不放开遮罩内）
    """
    import numpy as np
    import torch
    from PIL import Image
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        patchify_video_latents)
    from diffusers.modular_pipelines.minimax_h3.encoders import (
        encode_vae_condition)

    vdata = inpaint_video  # registry 已解包到对象 data 本体
    if isinstance(vdata, dict) and vdata.get("frames"):
        frames = list(vdata["frames"])
    else:
        path = (vdata or {}).get("path")
        if not path:
            raise ValueError("minimax.h3.gen: inpaint_video 对象无 frames/path")
        frames = _decode_video_reference(path)["frames"]

    mdata = inpaint_mask
    if mdata is None:
        # **全帧二次采样（V2V）**：无遮罩 → 全白（全帧都是编辑区，
        # 源约束完全交给 soft 调度）
        mframes = [Image.new("L", f.size, 255) for f in frames]
    elif isinstance(mdata, dict) and mdata.get("frames"):
        mframes = mdata["frames"]
    elif isinstance(mdata, dict) and mdata.get("path"):
        # 对象仓库存贮形态：VIDEO 统一落盘 mp4（{path, fps, num_frames}）
        mframes = _decode_video_reference(mdata["path"])["frames"]
    else:
        raise ValueError("minimax.h3.gen: inpaint_mask 需为帧形态对象"
                         "（video.person_mask 的输出）")
    if len(mframes) != len(frames):
        raise ValueError(
            f"minimax.h3.gen: 遮罩帧数 {len(mframes)} != 源视频帧数 "
            f"{len(frames)}（遮罩应与源视频一一对应）")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _memlog("inpaint-enter")
    # 先清历史峰值的 reserved 池（真机实测：上代 gen 23.9G 峰值残留在
    # CUDA 缓存池，alloc 仅 6.4G 但 reserved 24.5G——encode 新分配撞上
    # 碎片直接 OOM）。empty_cache 后池回落到 ~6.5G，GPU encode 有 17G 余量。
    if device.type == "cuda":
        torch.cuda.empty_cache()
    _memlog("after-empty_cache")
    vae = pipe.vae
    pixels = torch.from_numpy(
        np.stack([np.asarray(f) for f in frames])
    ).permute(3, 0, 1, 2).unsqueeze(0).to(device)  # (1,3,T,H,W) uint8
    # bf16 内联 encode（官方 encode_vae_condition 强制 fp32：全帧副本
    # 1.7G + VAE 中间激活 fp32 峰值 ~13G——24G 卡 lease 基线 6.2G 上必爆，
    # 真机六次 OOM 实锤差 0.7G）。bf16 峰值减半；官方收尾本就 round fp16
    # （encoders.py:135），精度路径不变。其余步骤与官方逐项对齐。
    seed = int(getattr(pipe, "keyframe_encode_seed", 42))
    # **设备防御（2026-11-21，exec 1950/1952 cuda:0 and cpu）**：
    # vae.config.latents_mean/std 在某些加载路径下是 cuda buffer（VAE
    # 常驻 cuda），torch.tensor() 保留设备 → 与 .cpu() 后的 latents
    # 相减即 "two devices"。as_tensor 显式钉 cpu。
    latents_mean = torch.as_tensor(
        vae.config.latents_mean, dtype=torch.float32,
        device="cpu").view(1, -1, 1, 1, 1)
    latents_std = torch.as_tensor(
        vae.config.latents_std, dtype=torch.float32,
        device="cpu").view(1, -1, 1, 1, 1)
    pixel_mean = torch.tensor(
        pipe.pixel_mean, device=device, dtype=torch.bfloat16).view(1, -1, 1, 1, 1)
    pixel_std = torch.tensor(
        pipe.pixel_std, device=device, dtype=torch.bfloat16).view(1, -1, 1, 1, 1)
    pixels_f = (pixels.to(torch.bfloat16).div(255.0) - pixel_mean) / pixel_std
    del pixels, frames
    _memlog("pixels-bf16")
    with torch.no_grad():
        posterior = vae.encode(pixels_f, return_dict=False)[0]
        latents = posterior.sample(
            generator=torch.Generator().manual_seed(seed))
    _memlog("encoded-bf16")
    del pixels_f, posterior
    latents = latents.to(torch.float16).float().cpu()
    src_latent = (latents - latents_mean) / latents_std
    src_latent = src_latent.to(device=device, dtype=torch.bfloat16)
    del latents
    # 注：vae 不能挪 CPU——pipe() 内部 reference image 的 encode
    # （encode_vae_condition 官方 fp32 版）还要用它（设备不匹配实锤）。
    # bf16 修复后 encode 峰值已可控，denoise 贴顶 + hook ~100MB 可过。
    if device.type == "cuda":
        torch.cuda.empty_cache()
    _memlog("prepared")

    patch = tuple(getattr(pipe, "patch_size", (1, 2, 2)))
    src_packed = patchify_video_latents(src_latent, patch)

    # 遮罩：像素 (T,H,W) → 时间/空间对齐 latent 网格 → patchify
    _, _, t_lat, h_lat, w_lat = src_latent.shape
    m_np = np.stack([
        np.asarray(f.convert("L")) > 127 for f in mframes])  # (T,H,W) bool
    t_px = m_np.shape[0]
    if t_px != t_lat:
        # latent 时间轴区间映射（VAE 时间压缩非线性，膨胀遮罩容忍线性近似）
        idx = np.linspace(0, t_px, t_lat + 1).astype(int)
        m_lat = np.stack([
            m_np[a:b].any(axis=0) if b > a else m_np[min(a, t_px - 1)]
            for a, b in zip(idx[:-1], idx[1:])])
    else:
        m_lat = m_np
    if m_lat.shape[1:] != (h_lat, w_lat):
        from PIL import Image
        m_lat = np.stack([
            np.asarray(Image.fromarray(
                m_lat[i].astype(np.uint8) * 255).resize(
                    (w_lat, h_lat), resample=Image.BILINEAR)) > 127
            for i in range(t_lat)])
    # **时序多数表决**（消 SAM3 逐帧抖动 → 消闪动色块）
    m_lat = _smooth_mask_temporal(m_lat, int(mask_smooth))
    # **latent 网格软边**（消遮罩硬边导致的破碎灰块）：
    # 对 bool 遮罩做 k 次 3×3 均值模糊再阈值化，产生 1~2 px 的过渡带，
    # 混合时边界渐变而非硬切，视觉上不再有"贴上去"的破碎感。
    if int(mask_feather) > 0:
        import torch as _t
        # (T,H,W) → (T,1,H,W)：avg_pool2d 只接受 3D/4D，把帧当 batch 维度，
        # 每帧独立做空间模糊（只软化空间边界，不动时间轴）
        f = _t.from_numpy(m_lat).float().unsqueeze(1)
        for _ in range(int(mask_feather)):
            f = _t.nn.functional.avg_pool2d(
                f, kernel_size=3, stride=1, padding=1)
        m_lat = (f.squeeze(1) > 0.5).numpy()
        print(f"[minimax-h3] mask feather x{mask_feather} "
              f"-> 覆盖率 {m_lat.mean()*100:.1f}%", flush=True)
    mask_packed = _patchify_mask(m_lat, patch, threshold=mask_threshold)

    print(f"[minimax-h3] inpaint: src {tuple(src_latent.shape)} "
          f"packed={src_packed.shape[0]} rows, 编辑区 "
          f"{mask_packed.mean()*100:.1f}% patches | "
          f"native={native} "
          f"soft={soft_alpha}→1.0 升温 lock={lock_ratio} aug={cond_aug} "
          f"thr={mask_threshold} smooth={mask_smooth} feather={mask_feather}"
          f"({max(1, round(num_steps * lock_ratio))}/{num_steps}步)",
          flush=True)
    return {"src_packed": src_packed, "mask_packed": mask_packed,
            "noise_eps": None,
            "soft_alpha": float(soft_alpha),
            "lock_steps": int(round(int(num_steps) * float(lock_ratio))),
            "num_steps": int(num_steps),
            "cond_aug": float(cond_aug),
            "mask_schedule": str(mask_schedule),
            "window_start": float(window_start),
            "window_end": float(window_end),
            "mask_threshold": float(mask_threshold),
            "mask_smooth": int(mask_smooth),
            "mask_feather": int(mask_feather),
            "native": int(native),
            "init_strength": float(init_strength)}


# ==========================================
# LBH-123 Minimax H3 Latent Upscaler（2D v1 收编，2026-12-09）
# 来源 github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler（Apache-2.0）。
# img2img latent 直连路径内的空间放大——单 job 内完成「一采 latent → 放大 →
# 加噪 → 二采」，零对象传递（独立 Upscale 节点的输出对象在同执行内查 404 的
# 根因未定位，见 exec 2272；社区节点本就是单节点内 upscale+sample）。
# 输入为**归一化空间** latent（与 _prepare_img2img 的 src5d 同口径）。
# ==========================================
_H3_UPSCALER_MODELS_DIR = os.environ.get(
    "MODELS_DIR", "/var/lib/flowx-inference/models")
_H3_UPSCALER_MEAN = None  # 延迟初始化（首次调用时物化）
_H3_UPSCALER_CACHE = {}

# ==========================================
# LBH-123 Minimax H3 Latent Upscaler 2D v1（整段收编，Apache-2.0）
# 来源 github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler
# 保留全部辅助函数（架构推断/归一化/分块推理），仅把 folder_paths 换成
# MODELS_DIR/h3-upscaler。用于 img2img latent 直连路径内的空间放大。
# ==========================================
def _models_dir(sub=None):
    import pathlib
    base = os.environ.get("MODELS_DIR", "/var/lib/flowx-inference/models")
    return pathlib.Path(base if sub is None else os.path.join(base, sub))


LATENTS_MEAN = [
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264
]
LATENTS_STD = [
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
    2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523
]

def _make_norm_tensors(device, dtype):
    mean = torch.tensor(LATENTS_MEAN, dtype=dtype, device=device).view(1, -1, 1, 1, 1)
    std = torch.tensor(LATENTS_STD, dtype=dtype, device=device).view(1, -1, 1, 1, 1)
    return mean, std

# ==========================================
# ROCm / Device Helper Functions
# ==========================================
def _is_rocm_build():
    return getattr(torch.version, "hip", None) is not None

def _resolve_device(backend):
    if backend == "cpu":
        return torch.device("cpu")
    if backend == "rocm":
        if not _is_rocm_build():
            raise RuntimeError("ROCm was selected, but this PyTorch build has no HIP/ROCm support.")
        if not torch.cuda.is_available():
            raise RuntimeError("ROCm was selected, but PyTorch cannot access an AMD GPU.")
        return torch.device("cuda")
    if backend == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Unsupported device backend: {backend}")

def _backend_label(device):
    if device.type == "cuda" and _is_rocm_build():
        return f"ROCm/HIP {torch.version.hip}"
    if device.type == "cuda":
        return f"CUDA {getattr(torch.version, 'cuda', None) or 'unknown'}"
    return "CPU"

# ==========================================
# Local Ensemble Upsample (LIIF Core)
# ==========================================
def local_ensemble_upsample(feat, target_size):
    """
    Local Ensemble 上采样：消除任意倍率下的锯齿 (LIIF 核心)
    feat: [N, C, H, W]
    target_size: (H_new, W_new)
    """
    N, C, H, W = feat.shape
    H_new, W_new = target_size

    grid_y = torch.linspace(-1, 1, H_new, device=feat.device, dtype=feat.dtype)
    grid_x = torch.linspace(-1, 1, W_new, device=feat.device, dtype=feat.dtype)
    grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing='ij')
    grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(N, -1, -1, -1)

    cell_W = 1.0 / W_new if W_new > 1 else 0.0
    cell_H = 1.0 / H_new if H_new > 1 else 0.0

    preds = [F.grid_sample(feat, grid, mode='bilinear', padding_mode='border', align_corners=False)]

    for dy in [-cell_H, cell_H]:
        for dx in [-cell_W, cell_W]:
            grid_shift = grid.clone()
            grid_shift[..., 0] += dx
            grid_shift[..., 1] += dy
            preds.append(F.grid_sample(feat, grid_shift, mode='bilinear', padding_mode='border', align_corners=False))

    return torch.stack(preds, dim=0).mean(dim=0)

# ==========================================
# Ultimate Architecture Components
# ==========================================
def normalization(channels):
    return nn.GroupNorm(32 if channels >= 32 else channels, channels)

def zero_module(module):
    for p in module.parameters():
        p.detach().zero_()
    return module

class FourierScaleEmbedding2D(nn.Module):
    """scale_h / scale_w 的 Fourier 编码，可选拼接【锐度档位】的 Fourier 编码。

    【2026-11-05 新增 tier_dim】与训练脚本 Q-latent-2d-v15 的 EnhancedScaleEmbedding 逐位对齐：
      输入 = [ sin/cos(scale_h) *16 频 → 32 维 ]
             [ sin/cos(scale_w) *16 频 → 32 维 ]
             [ sin/cos((tier-1)) *16 频 → 32 维 ]   ← tier_dim=32 时才存在
    tier_dim=0 时输入仍是 4*freq（64 维），**旧权重行为完全不变**；
    tier_dim=32 时是 96 维（e25 及之后带档位的权重）。
    """

    def __init__(self, embed_dim, num_frequencies=16, tier_dim=0):
        super().__init__()
        self.num_frequencies = num_frequencies
        self.tier_dim = int(tier_dim)
        in_dim = 4 * num_frequencies + self.tier_dim
        self.linear = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        # 仅对"新建模型"有意义：档位通道零初始化 → 等价于无档位。加载权重后这些列会被覆盖。
        if self.tier_dim > 0:
            with torch.no_grad():
                self.linear[0].weight[:, 4 * num_frequencies:].zero_()

    def forward(self, scale_h, scale_w, tier=None):
        # 【对齐 v12】与训练脚本 EnhancedScaleEmbedding 完全一致：
        #   1) 支持 float/int 输入（训练里 scale_h 是 Python float）
        #   2) 相位不乘 π —— 乘 π 后 scale*freq*π 在「倍率相差偶数整数」时恰为 π 的整数倍，
        #      sin 恒 0、cos 恒 ±1，高频分量整体塌缩（1.2x/3.2x、2.0x/4.0x 无法区分）
        #   3) 三角函数在 fp32 下计算，算完再回到权重 dtype
        dev = self.linear[0].weight.device
        if isinstance(scale_h, (float, int)): scale_h = torch.tensor([float(scale_h)], device=dev)
        if isinstance(scale_w, (float, int)): scale_w = torch.tensor([float(scale_w)], device=dev)
        scale_h = scale_h.to(device=dev, dtype=torch.float32)
        scale_w = scale_w.to(device=dev, dtype=torch.float32)
        if scale_h.dim() == 0: scale_h = scale_h.unsqueeze(0)
        if scale_w.dim() == 0: scale_w = scale_w.unsqueeze(0)

        freqs = 2.0 ** torch.arange(self.num_frequencies, device=dev).float()
        emb_h = torch.cat([torch.sin(scale_h.unsqueeze(1) * freqs.unsqueeze(0)),
                           torch.cos(scale_h.unsqueeze(1) * freqs.unsqueeze(0))], dim=1)
        emb_w = torch.cat([torch.sin(scale_w.unsqueeze(1) * freqs.unsqueeze(0)),
                           torch.cos(scale_w.unsqueeze(1) * freqs.unsqueeze(0))], dim=1)

        emb = torch.cat([emb_h, emb_w], dim=1)

        if self.tier_dim > 0:
            # 与训练脚本一致：相位用 (tier-1)，档位 1 是规范零点。
            # tier=None 表示"调用方没指定" → 按 t1 处理（相位 0），
            # 不能按 0 处理（那会变成 tier=0，是训练里根本不存在的档位，属于分布外输入）。
            if tier is None:
                t = torch.ones(1, device=dev)
            elif isinstance(tier, (float, int)):
                t = torch.tensor([float(tier)], device=dev)
            else:
                t = tier.to(device=dev, dtype=torch.float32)
                if t.dim() == 0: t = t.unsqueeze(0)
            t = t - 1.0
            emb = torch.cat([emb,
                             torch.sin(t.unsqueeze(1) * freqs.unsqueeze(0)),
                             torch.cos(t.unsqueeze(1) * freqs.unsqueeze(0))], dim=1)

        # 拼接后转回输入 dtype（如 fp16），以匹配 self.linear 的权重 dtype
        return self.linear(emb.to(self.linear[0].weight.dtype))

class CoordConv2D(nn.Module):
    def forward(self, x):
        B, C, H, W = x.shape
        yc = torch.linspace(-1, 1, H, device=x.device, dtype=x.dtype).view(1, 1, H, 1).expand(B, 1, H, W)
        xc = torch.linspace(-1, 1, W, device=x.device, dtype=x.dtype).view(1, 1, 1, W).expand(B, 1, H, W)
        return torch.cat([x, yc, xc], dim=1)

class SEBlock(nn.Module):
    def __init__(self, ch, reduction=8):
        super().__init__()
        mid = max(ch // reduction, 16)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, mid),
            nn.SiLU(True),
            nn.Linear(mid, ch),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(x).unsqueeze(-1).unsqueeze(-1)

class LargeKernelBlock(nn.Module):
    def __init__(self, ch, ks=7):
        super().__init__()
        self.norm = normalization(ch)
        self.dw = nn.Conv2d(ch, ch, ks, padding=ks // 2, groups=ch)
        self.pw = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.pw.weight)
        nn.init.zeros_(self.pw.bias)

    def forward(self, x):
        return x + self.pw(self.dw(F.silu(self.norm(x))))

class PostUpsampleRefine(nn.Module):
    def __init__(self, ch, n=2):
        super().__init__()
        layers = []
        for i in range(n):
            layers.append(nn.Conv2d(ch, ch, 3, padding=1))
            if i < n - 1:
                layers.append(nn.SiLU(True))
        self.refine = nn.Sequential(*layers)
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, x):
        return x + self.refine(x)

class MultiScaleTemporalConv(nn.Module):
    def __init__(self, ch, kernel_sizes=(3, 5, 9)):
        super().__init__()
        self.norm = normalization(ch)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(ch, ch, (ks, 1, 1), padding=(ks // 2, 0, 0), groups=ch),
                nn.Conv3d(ch, ch, 1)
            ) for ks in kernel_sizes
        ])
        self.fusion = nn.Conv3d(ch * len(kernel_sizes), ch, 1)
        nn.init.zeros_(self.fusion.weight)
        nn.init.zeros_(self.fusion.bias)

    def forward(self, x):
        B, C, T, H, W = x.shape
        h = rearrange(x, "b c t h w -> (b t) c h w")
        h = self.norm(h)
        h = rearrange(h, "(b t) c h w -> b c t h w", b=B, t=T)
        return x + self.fusion(torch.cat([br(F.silu(h)) for br in self.branches], dim=1))

class TemporalConv(nn.Module):
    # 【对齐 v12】参数名必须是 dwconv / pwconv，否则 strict=False 下加载不到权重
    # （dwconv 是随机初始化，静默 mismatch 会直接毁掉输出）
    def __init__(self, ch, ks=5):
        super().__init__()
        self.norm = normalization(ch)
        self.dwconv = nn.Conv3d(ch, ch, (ks, 1, 1), padding=(ks // 2, 0, 0), groups=ch)
        self.pwconv = nn.Conv3d(ch, ch, 1)
        nn.init.zeros_(self.pwconv.weight)
        nn.init.zeros_(self.pwconv.bias)

    def forward(self, x):
        B, C, T, H, W = x.shape
        h = rearrange(x, "b c t h w -> (b t) c h w")
        h = self.norm(h)
        h = rearrange(h, "(b t) c h w -> b c t h w", b=B, t=T)
        return x + self.pwconv(self.dwconv(F.silu(h)))

class ResBlockEmb(nn.Module):
    def __init__(self, channels, emb_channels, dropout=0, out_channels=None, use_se=True, se_reduction=8):
        super().__init__()
        self.out_channels = out_channels or channels
        self.in_layers = nn.Sequential(
            normalization(channels), nn.SiLU(),
            nn.Conv2d(channels, self.out_channels, 3, padding=1),
        )
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_channels, 2 * self.out_channels),
        )
        self.out_norm = normalization(self.out_channels)
        self.out_layers = nn.Sequential(
            nn.SiLU(), nn.Dropout(p=dropout),
            zero_module(nn.Conv2d(self.out_channels, self.out_channels, 3, padding=1)),
        )
        self.skip = (
            nn.Conv2d(channels, self.out_channels, 1)
            if self.out_channels != channels else nn.Identity()
        )
        self.se = SEBlock(self.out_channels, se_reduction) if use_se else None

    def forward(self, x, emb):
        h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        scale, shift = torch.chunk(emb_out, 2, dim=1)
        h = self.out_norm(h) * (1 + scale) + shift
        h = self.out_layers(h)
        if self.se is not None:
            h = self.se(h)
        return self.skip(x) + h

# ==========================================
# Ultimate LatentResizer + Video Wrapper
# ==========================================
# ====================== 学习型上采样支路（2026-09-21，与训练脚本 Q-latent-2d-v16.py 对齐） ======================
# 与插值上采样【严格互斥】：learned_up 存在时输出完全由 PixelShuffle 给出，不叠加 bilinear。
# 训练侧用双线性核初始化；推理侧只构建结构并加载权重（若权重无 learned_up.* 键则不构建，保证旧权重兼容）。
def _bilinear_taps(k):
    """k 个长度为 3 的 1D 插值 tap（对应输入索引 i-1, i, i+1），align_corners=False 口径。"""
    taps = []
    for a in range(k):
        t = (a + 0.5) / k - 0.5
        lo = math.floor(t)
        frac = t - lo
        v = torch.zeros(3)
        v[lo + 1] = 1.0 - frac
        v[lo + 2] = frac
        taps.append(v)
    return taps


class PSUpsample(nn.Module):
    """单倍率 PixelShuffle(k) 学习型上采样（独占式，不与插值叠加）。"""

    def __init__(self, channels, k=2):
        super().__init__()
        self.k = int(k)
        assert self.k >= 2, f"PS 倍数必须 >= 2，收到 {k}"
        # padding_mode 必须 'replicate'：与训练侧一致，且使初始化输出与
        # F.interpolate(bilinear) 的边界 clamp 行为对齐（'zeros' 会让边缘系统性偏低）
        self.conv = nn.Conv2d(channels, self.k * self.k * channels, 3, padding=1,
                              padding_mode='replicate')
        self.ps = nn.PixelShuffle(self.k)
        self._init_bilinear_kernel()

    def _init_bilinear_kernel(self):
        """双线性核初始化（与训练侧完全一致）。正常会被权重覆盖，仅作未加载时的合理兜底。"""
        k, C = self.k, self.conv.in_channels
        taps = _bilinear_taps(k)
        with torch.no_grad():
            w = torch.zeros_like(self.conv.weight)
            for a in range(k):
                for b in range(k):
                    ker = torch.outer(taps[a], taps[b])
                    idx = a * k + b
                    for c in range(C):
                        w[c * k * k + idx, c] = ker
            self.conv.weight.copy_(w)
            if self.conv.bias is not None:
                nn.init.zeros_(self.conv.bias)

    def forward(self, x):
        return self.ps(self.conv(x))


class PSUpsampleBank(nn.Module):
    """一组 PS 支路，按目标倍率精确选 k。"""

    def __init__(self, channels, ks):
        super().__init__()
        self.ks = sorted({int(k) for k in ks})
        assert self.ks and all(k >= 2 for k in self.ks), f"learned_upsample_ks 非法: {ks}"
        self.branches = nn.ModuleDict({str(k): PSUpsample(channels, k) for k in self.ks})

    def select_k(self, scale):
        for k in self.ks:                       # 精确匹配优先
            if abs(k - scale) <= 1e-3:
                return k
        for k in self.ks:                       # 兜底：最小的 k > scale
            if k > scale:
                return k
        return self.ks[-1]

    def forward(self, x, scale):
        return self.branches[str(self.select_k(scale))](x)


class LatentResizer(nn.Module):
    """2D Ultimate Backbone with Local Ensemble"""
    def __init__(self, in_channels=24, in_blocks=8, out_blocks=8, channels=768,
                 dropout=0.1, attn=False, use_dual_scale=True, use_coord=True,
                 use_se=True, se_reduction=8, use_large_kernel=True, large_kernel_size=7,
                 large_kernel_every=3, use_post_refine=True, post_refine_layers=2,
                 dual_embed_freq=16, embed_dim=128, learned_upsample_ks=None, tier_dim=0):
        super().__init__()
        # 【对齐 v12】EMBED_DIM=128，必须由权重推断后传入，不能写死
        self.use_dual_scale = use_dual_scale
        self.use_coord = use_coord
        # 【2026-11-05】锐度档位通道宽度：0 = 旧权重无档位，32 = 带档位权重（e25 及之后）
        self.tier_dim = int(tier_dim)

        if use_dual_scale:
            self.embed = FourierScaleEmbedding2D(embed_dim, dual_embed_freq, tier_dim=self.tier_dim)
        else:
            self.embed = nn.Sequential(nn.Linear(1, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim))

        conv_in_ch = in_channels + 2 if use_coord else in_channels
        self.coord_conv = CoordConv2D() if use_coord else None
        self.conv_in = nn.Conv2d(conv_in_ch, channels, 3, padding=1)

        # 【2026-09-21】学习型上采样支路（与训练脚本 v16 同款）。
        # 仅当权重里存在 learned_up.* 时才构建（由 _detect_arch 推断），否则为 None → 纯插值，
        # 保证旧权重仍能被 load_state_dict 严格校验通过。
        self.learned_up = PSUpsampleBank(channels, learned_upsample_ks) if learned_upsample_ks else None

        self.in_blocks = nn.ModuleList()
        for b in range(in_blocks):
            self.in_blocks.append(ResBlockEmb(channels, embed_dim, dropout, use_se=use_se, se_reduction=se_reduction))
            if use_large_kernel and b % large_kernel_every == (large_kernel_every - 1):
                self.in_blocks.append(LargeKernelBlock(channels, large_kernel_size))

        self.out_blocks = nn.ModuleList()
        for b in range(out_blocks):
            self.out_blocks.append(ResBlockEmb(channels, embed_dim, dropout, use_se=use_se, se_reduction=se_reduction))
            if use_large_kernel and b % large_kernel_every == (large_kernel_every - 1):
                self.out_blocks.append(LargeKernelBlock(channels, large_kernel_size))

        self.post_up = PostUpsampleRefine(channels, post_refine_layers) if use_post_refine else None
        self.norm_out = normalization(channels)
        self.conv_out = nn.Conv2d(channels, in_channels, 3, padding=1)

    def _upsample_mid(self, x, size):
        """中段上采样：学习型 PixelShuffle 与插值 bilinear【互斥二选一】。

        - learned_up 存在且目标倍率精确等于某个 k → 完全用学习型输出（不叠加任何插值）
        - 否则（无支路 / 倍率非整数，如 1.5x）→ 回退 F.interpolate(bilinear)
        注意：训练脚本只在「倍率精确等于 k」的桶上训练学习型支路，推理端非整数倍率
        必须回退插值，否则会因尺寸不符而裁掉内容。
        """
        if self.learned_up is not None:
            s = min(size[0] / x.shape[-2], size[1] / x.shape[-1])
            k = self.learned_up.select_k(s)
            if abs(k - s) <= 1e-3 and x.shape[-2] * k >= size[0] and x.shape[-1] * k >= size[1]:
                y = self.learned_up(x, s)
                if y.shape[-2] != size[0] or y.shape[-1] != size[1]:
                    y = y[..., :size[0], :size[1]]      # 仅裁剪对齐，不引入插值
                _log_up_path(f"学习型 PixelShuffle(k={k})", s)
                return y
            _log_up_path(f"回退插值：目标倍率不匹配整数 k={self.learned_up.ks}（学习型支路未生效）", s)
            return local_ensemble_upsample(x, size) if USE_LOCAL_ENSEMBLE else \
                F.interpolate(x, size=size, mode="bilinear")
        s = min(size[0] / x.shape[-2], size[1] / x.shape[-1])
        _log_up_path("回退插值：该权重不含学习型支路（旧权重）", s)
        return local_ensemble_upsample(x, size) if USE_LOCAL_ENSEMBLE else \
            F.interpolate(x, size=size, mode="bilinear")

    def forward(self, x, scale_h=None, scale_w=None, target_hw=None, tier=None):
        if target_hw is not None:
            size = target_hw
        elif scale_h is not None and scale_w is not None:
            size = (int(round(x.shape[-2] * scale_h)), int(round(x.shape[-1] * scale_w)))
        else:
            return x

        if size == x.shape[-2:]:
            return x

        if scale_h is None: scale_h = size[0] / x.shape[-2]
        if scale_w is None: scale_w = size[1] / x.shape[-1]

        # 【对齐 v12】嵌入输入是原始倍率（不减 1）
        if self.use_dual_scale:
            emb = self.embed(scale_h, scale_w, tier=tier)
        else:
            emb = self.embed((scale_h + scale_w) / 2.0, (scale_h + scale_w) / 2.0)

        if self.use_coord:
            x = self.coord_conv(x)
        x = self.conv_in(x)

        for b in self.in_blocks:
            if isinstance(b, ResBlockEmb):
                x = b(x, emb.expand(x.shape[0], -1))
            else:
                x = b(x)

        # 【2026-09-21】中段上采样：学习型 / 插值【互斥二选一】（见 _upsample_mid）
        x = self._upsample_mid(x, size)
        if self.post_up:
            x = self.post_up(x)

        for b in self.out_blocks:
            if isinstance(b, ResBlockEmb):
                x = b(x, emb.expand(x.shape[0], -1))
            else:
                x = b(x)

        return self.conv_out(F.silu(self.norm_out(x)))


class VideoLatentResizer(nn.Module):
    """5D Ultimate Wrapper with Temporal Blocks + Global Skip Local Ensemble"""
    def __init__(self, in_channels=24, in_blocks=8, out_blocks=8, channels=768,
                 dropout=0.1, attn=False, temporal_every=2, use_multiscale_temporal=True,
                 temporal_kernel_sizes=(3, 5, 9), temporal_kernel=5, **resizer_kwargs):
        super().__init__()
        self.resizer = LatentResizer(
            in_channels=in_channels, in_blocks=in_blocks, out_blocks=out_blocks,
            channels=channels, dropout=dropout, attn=attn, **resizer_kwargs
        )
        self.temporal_every = temporal_every
        self.temporal_blocks = nn.ModuleList()

        if temporal_every > 0:
            if use_multiscale_temporal:
                self.temporal_blocks.append(MultiScaleTemporalConv(channels, temporal_kernel_sizes))
                self.temporal_blocks.append(MultiScaleTemporalConv(channels, temporal_kernel_sizes))
            else:
                self.temporal_blocks.append(TemporalConv(channels, temporal_kernel))
                self.temporal_blocks.append(TemporalConv(channels, temporal_kernel))

    def forward(self, x, scale=None, target_hw=None, enable_chunking=True,
                chunk_frames=None, tier=None):
        B, C, T, H, W = x.shape

        if target_hw is not None:
            size = target_hw
        elif scale is not None:
            size = (int(round(H * scale)), int(round(W * scale)))
        else:
            size = (H, W)

        # Temporal Chunking for long videos
        # 【上下文宽度 = 时间感受野，不是单个卷积核】
        # temporal conv 在 in_blocks / out_blocks 里各插入 (blocks // temporal_every) 次，
        # 每次影响 ±(k//2) 帧 → v12（k=5、每 2 层插一次、12+12 层）总感受野 = 2*(6+6) = 24 帧。
        # 按 kernel 长度（5）给上下文会少 19 帧，块边界末段帧的邻居被当成 0 填充 → 接缝闪烁。
        tk = 0
        for b in self.temporal_blocks:
            if isinstance(b, TemporalConv):
                tk = b.dwconv.weight.shape[2]
                break
            elif isinstance(b, MultiScaleTemporalConv):
                tk = max(br[0].weight.shape[2] for br in b.branches)
                break

        radius = max(tk // 2, 1)
        n_temporal = sum(1 for i in range(len(self.resizer.in_blocks)) if i % self.temporal_every == 0)
        n_temporal += sum(1 for i in range(len(self.resizer.out_blocks)) if i % self.temporal_every == 0)
        overlap = radius * max(n_temporal, 1)
        chunk = max(1, int(chunk_frames)) if chunk_frames else CHUNK_FRAMES

        if not enable_chunking or T <= chunk or len(self.temporal_blocks) == 0:
            return self._forward_full(x, size, tier=tier)

        # Chunked inference：每块只负责输出 [seg_start, seg_end)，输入额外带 ±overlap 的**真实**帧。
        # 不补显式 0 帧：显式 0 帧经 GroupNorm/bias 后 ≠「不存在的帧」（conv 的隐式填充才是真 0 贡献），
        # 会在视频首尾引入偏差。分段边缘交给 Conv3d 自带 padding，行为与训练时完全一致。
        # 上下文给足 overlap 后，分块结果与整段一次前向只差浮点噪声，纯粹是省显存。
        out_full = torch.zeros(B, C, T, size[0], size[1], device=x.device, dtype=x.dtype)

        start = 0
        while start < T:
            seg_start = start
            seg_end = min(T, start + chunk)
            lo = max(0, seg_start - overlap)          # 左侧多给 overlap 帧真实上下文
            hi = min(T, seg_end + overlap)            # 右侧同理

            seg = x[:, :, lo:hi].contiguous()
            seg_out = self._forward_full(seg, size, tier=tier)

            s0 = seg_start - lo                       # seg 内 s0 帧 = 视频第 seg_start 帧
            out_full[:, :, seg_start:seg_end] = seg_out[:, :, s0:s0 + (seg_end - seg_start)]

            start += chunk
            del seg, seg_out
            if start % (chunk * 4) == 0:
                gc.collect()

        return out_full

    def _forward_full(self, x, size, tier=None):
        """与 v12 训练脚本 VideoLatentResizer.forward 逐行对齐（无全局残差支路）。"""
        B, C, T, H, W = x.shape
        x_flat = rearrange(x, "b c t h w -> (b t) c h w")

        scale_h = size[0] / H
        scale_w = size[1] / W

        if len(self.temporal_blocks) == 0:
            out = self.resizer(x_flat, scale_h=scale_h, scale_w=scale_w, target_hw=size, tier=tier)
            return rearrange(out, "(b t) c h w -> b c t h w", b=B, t=T)

        if self.resizer.use_dual_scale:
            emb = self.resizer.embed(scale_h, scale_w, tier=tier)
        else:
            emb = self.resizer.embed((scale_h + scale_w) / 2.0, (scale_h + scale_w) / 2.0)

        feat = self.resizer.coord_conv(x_flat) if self.resizer.use_coord else x_flat
        out = self.resizer.conv_in(feat)

        for i, block in enumerate(self.resizer.in_blocks):
            if isinstance(block, ResBlockEmb):
                out = block(out, emb.expand(B * T, -1))
            else:
                out = block(out)
            if i % self.temporal_every == 0 and len(self.temporal_blocks) > 0:
                out_3d = rearrange(out, "(b t) c h w -> b c t h w", b=B, t=T)
                out_3d = self.temporal_blocks[0](out_3d)
                out = rearrange(out_3d, "b c t h w -> (b t) c h w")

        # 【2026-09-21】中段上采样：学习型 / 插值【互斥二选一】，训练与推理必须同款
        out = self.resizer._upsample_mid(out, size)
        if self.resizer.post_up:
            out = self.resizer.post_up(out)

        for i, block in enumerate(self.resizer.out_blocks):
            if isinstance(block, ResBlockEmb):
                out = block(out, emb.expand(B * T, -1))
            else:
                out = block(out)
            if i % self.temporal_every == 0 and len(self.temporal_blocks) > 1:
                out_3d = rearrange(out, "(b t) c h w -> b c t h w", b=B, t=T)
                out_3d = self.temporal_blocks[1](out_3d)
                out = rearrange(out_3d, "b c t h w -> (b t) c h w")

        out = self.resizer.norm_out(out)
        out = F.silu(out)
        out = self.resizer.conv_out(out)
        return rearrange(out, "(b t) c h w -> b c t h w", b=B, t=T)


# ==========================================
# Model Loading & Auto-Detection
# ==========================================
MODEL_CACHE = {}

def get_models_dir():
    return folder_paths.get_folder_paths(_LATENT_UPSCALE_FOLDER)[0]

def scan_models():
    names = [
        name for name in folder_paths.get_filename_list(_LATENT_UPSCALE_FOLDER)
        if os.path.splitext(name)[1].lower() in (".pth", ".safetensors")
    ]
    return names if names else [f"(place models in: {get_models_dir()})"]

def _load_raw_sd(path):
    if path.endswith('.safetensors'):
        try:
            from safetensors import safe_open
            with safe_open(path, framework="pt", device="cpu") as f:
                sd = {k: f.get_tensor(k) for k in f.keys()}
        except ImportError:
            from safetensors.torch import load_file
            sd = load_file(path, device='cpu')
    else:
        sd = torch.load(path, map_location='cpu', weights_only=False)

    if isinstance(sd, dict) and 'model' in sd:
        sd = sd['model']
    sd = {k: v.to(torch.float16) if v.dtype == torch.float8_e4m3fn else v
          for k, v in sd.items()}
    return sd

def _extract_upscaler_sd(sd):
    if any(k.startswith("upscaler.") for k in sd):
        return {k[len("upscaler."):]: v for k, v in sd.items() if k.startswith("upscaler.")}
    return sd

def _detect_arch(sd):
    """Auto-detect Ultimate architecture parameters from state_dict"""
    cfg = {
        "in_channels": 24, "in_blocks": 8, "out_blocks": 8, "channels": 768,
        "dropout": 0.1, "attn": False, "temporal_every": 2,
        "use_dual_scale": True, "use_coord": True, "use_se": True, "se_reduction": 8,
        "use_large_kernel": True, "large_kernel_size": 7, "large_kernel_every": 3,
        "use_post_refine": True, "post_refine_layers": 2,
        "embed_dim": 128, "dual_embed_freq": 16,
        "tier_dim": 0,   # 【2026-11-05】锐度档位通道宽度：0 = 旧权重无档位；32 = 带档位（e25+）
        "use_multiscale_temporal": True, "temporal_kernel_sizes": (3, 5, 9), "temporal_kernel": 5,
        "learned_upsample_ks": [],   # 【2026-09-21】学习型上采样 PixelShuffle 的 k 列表；空 = 纯插值
    }

    # Detect channels from conv_in
    conv_key = 'resizer.conv_in.weight'
    if conv_key in sd:
        w = sd[conv_key]
        cfg["channels"] = w.shape[0]
        conv_in_ch = w.shape[1]
        
        # 【关键修复】CoordConv2D 无参数，不在 state_dict 中
        # 通过 conv_in 输入通道数判断：26 = 24(latent) + 2(coord)
        # 同时检查 conv_out 输出通道数确认真实 latent 通道数
        conv_out_key = 'resizer.conv_out.weight'
        if conv_out_key in sd:
            real_in_channels = sd[conv_out_key].shape[0]  # conv_out 输出 = 真实 latent 通道数
        else:
            real_in_channels = 24  # fallback
        
        if conv_in_ch == real_in_channels + 2:
            cfg["use_coord"] = True
            cfg["in_channels"] = real_in_channels
        else:
            cfg["use_coord"] = False
            cfg["in_channels"] = conv_in_ch

    # Count blocks
    in_ids, out_ids = set(), set()
    for k in sd.keys():
        m = re.match(r'resizer\.in_blocks\.(\d+)\.', k)
        if m: in_ids.add(int(m.group(1)))
        m = re.match(r'resizer\.out_blocks\.(\d+)\.', k)
        if m: out_ids.add(int(m.group(1)))
    if in_ids: cfg["in_blocks"] = max(in_ids) + 1
    if out_ids: cfg["out_blocks"] = max(out_ids) + 1

    # Detect SE Block
    cfg["use_se"] = any('.se.fc.' in k for k in sd)

    # Detect Large Kernel
    cfg["use_large_kernel"] = any('.dw.weight' in k and 'resizer.in_blocks' in k
                                   and 'temporal' not in k for k in sd)
    if cfg["use_large_kernel"]:
        for k in sd.keys():
            if '.dw.weight' in k and 'resizer.in_blocks' in k and 'temporal' not in k:
                cfg["large_kernel_size"] = sd[k].shape[2]
                break

    # Detect Post Refine
    cfg["use_post_refine"] = any('resizer.post_up.refine.' in k for k in sd)

    # 【2026-09-21】Detect 学习型上采样（PixelShuffle）支路：从键名 resizer.learned_up.branches.<k>. 推断。
    # 权重中没有该前缀 → 空列表 → 模型不构建该支路 → 走纯插值（旧权重完全兼容）。
    _lu_ks = set()
    for k in sd.keys():
        m = re.match(r'resizer\.learned_up\.branches\.(\d+)\.', k)
        if m:
            _lu_ks.add(int(m.group(1)))
    cfg["learned_upsample_ks"] = sorted(_lu_ks)

    # Detect Dual Scale Embedding（【v12】embed_dim / 频率数都由权重形状决定，不能写死）
    cfg["use_dual_scale"] = any('resizer.embed.linear.' in k for k in sd)
    emb_k = sd.get('resizer.embed.linear.0.weight')
    if emb_k is not None:
        cfg["embed_dim"] = int(emb_k.shape[0])          # Linear(in_dim, embed_dim)
        _in_dim = int(emb_k.shape[1])
        # 【2026-11-05】输入宽度判定：
        #   64 = 4*16            → 只有 scale_h/scale_w，无档位（v12 ~ e24）
        #   96 = 4*16 + 32       → 额外 32 维锐度档位 Fourier 编码（e25 及之后的 tier 权重）
        # 训练脚本 num_frequencies 固定为 16，所以只认这两种；其它宽度按"无档位"兜底。
        if _in_dim == 96:
            cfg["dual_embed_freq"], cfg["tier_dim"] = 16, 32
        else:
            cfg["dual_embed_freq"], cfg["tier_dim"] = _in_dim // 4, 0

    # Detect MultiScale Temporal
    cfg["use_multiscale_temporal"] = any('temporal_blocks.0.branches.' in k for k in sd)
    if cfg["use_multiscale_temporal"]:
        ks = set()
        for k in sd.keys():
            m = re.match(r'temporal_blocks\.0\.branches\.(\d+)\.0\.weight', k)
            if m:
                ks.add(sd[k].shape[2])
        if ks:
            cfg["temporal_kernel_sizes"] = tuple(sorted(ks))
    else:
        # 【v12】TemporalConv 的参数名是 dwconv/pwconv（旧版为 dw/pw），两种都要识别
        for k in sd.keys():
            if 'temporal_blocks.0.dwconv.weight' in k or 'temporal_blocks.0.dw.weight' in k:
                cfg["temporal_kernel"] = sd[k].shape[2]
                break

    cfg["attn"] = False  # Force off for inference
    return cfg

def load_model(name, device, precision):
    backend_lbl = _backend_label(device)
    cache_key = f"{name}::{backend_lbl}::{precision}"
    if cache_key in MODEL_CACHE:
        model = MODEL_CACHE[cache_key]
        return model.to(device, non_blocking=True)

    _p = _models_dir(_LATENT_UPSCALE_FOLDER) / name
    if not _p.exists():
        _p = _models_dir() / name
    if not _p.exists():
        raise FileNotFoundError(f"Model file not found: {name}（{_LATENT_UPSCALE_FOLDER}/ 下）")
    path = str(_p)

    raw_sd = _load_raw_sd(path)
    up_sd = _extract_upscaler_sd(raw_sd)
    cfg = _detect_arch(up_sd)

    resizer_kwargs = {
        "use_dual_scale": cfg["use_dual_scale"], "use_coord": cfg["use_coord"],
        "use_se": cfg["use_se"], "se_reduction": cfg["se_reduction"],
        "use_large_kernel": cfg["use_large_kernel"], "large_kernel_size": cfg["large_kernel_size"],
        "large_kernel_every": cfg["large_kernel_every"],
        "use_post_refine": cfg["use_post_refine"], "post_refine_layers": cfg["post_refine_layers"],
        "dual_embed_freq": cfg["dual_embed_freq"],
        "embed_dim": cfg["embed_dim"],
        "tier_dim": cfg.get("tier_dim", 0),                  # 【2026-11-05】0 = 无档位，32 = 支持锐度档位
        "learned_upsample_ks": cfg["learned_upsample_ks"],   # 【2026-09-21】空列表 → 纯插值
    }

    model = VideoLatentResizer(
        in_channels=cfg["in_channels"], in_blocks=cfg["in_blocks"], out_blocks=cfg["out_blocks"],
        channels=cfg["channels"], dropout=cfg["dropout"], attn=cfg["attn"],
        temporal_every=cfg["temporal_every"],
        use_multiscale_temporal=cfg["use_multiscale_temporal"],
        temporal_kernel_sizes=cfg["temporal_kernel_sizes"],
        temporal_kernel=cfg["temporal_kernel"],
        **resizer_kwargs,
    )

    missing, unexpected = model.load_state_dict(up_sd, strict=False)
    # 【v12 新增】strict=False 会静默跳过缺失/多余的键：如果缺的是 embed 或 temporal 权重，
    # 模型照常能跑、也不报错，但输出完全是错的。这里直接硬失败。
    if missing:
        preview = "\n".join(f"      - {k}" for k in missing[:20])
        raise RuntimeError(
            f"[MinimaxH3-2D] 权重与模型结构不匹配：{len(missing)}/{len(up_sd)} 个键未加载。\n"
            f"      strict=False 会让这些层保持随机初始化，输出结果无意义。\n"
            f"      缺失键（最多 20 个）:\n{preview}\n"
            f"      请确认权重版本与训练脚本 Q-latent-2d-v12.py 一致。"
        )
    if unexpected:
        print(f"[MinimaxH3-2D] ⚠️ 权重含 {len(unexpected)} 个未使用的多余键: {unexpected[:5]}")
    else:
        print(f"[MinimaxH3-2D] 🔒 权重校验通过：{len(up_sd)} 个键全部匹配")

    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}.get(precision, torch.float32)
    model = model.to(device).eval().requires_grad_(False)
    if dtype != torch.float32:
        model = model.to(dtype)

    MODEL_CACHE[cache_key] = model

    arch_info = []
    arch_info.append(f"Emb{cfg['embed_dim']}")
    if cfg.get("tier_dim"):
        arch_info.append(f"Tier{cfg['tier_dim']}")
    if cfg["use_dual_scale"]: arch_info.append("DualScale")
    if cfg["use_coord"]: arch_info.append("CoordConv")
    if cfg["use_se"]: arch_info.append("SE")
    if cfg["use_large_kernel"]: arch_info.append(f"LK{cfg['large_kernel_size']}")
    if cfg["use_post_refine"]: arch_info.append("PostRefine")
    if cfg["use_multiscale_temporal"]: arch_info.append(f"MSTemp{cfg['temporal_kernel_sizes']}")
    else: arch_info.append(f"Temp{cfg['temporal_kernel']}")
    if cfg["learned_upsample_ks"]:
        arch_info.append(f"LearnedPS{cfg['learned_upsample_ks']}")
    arch_info.append("LocalEnsemble" if USE_LOCAL_ENSEMBLE else "Bilinear")

    print(f"[MinimaxH3-2D] ✅ Loaded: {name}")
    print(f"  Params: {sum(p.numel() for p in model.parameters()):,} | "
          f"Arch: {' + '.join(arch_info)} | "
          f"Backend: {backend_lbl} | Precision: {precision}")
    return model


# ==========================================
# ComfyUI Node
# ==========================================


def _h3_upscaler_load(device, precision="fp16"):
    """加载 LBH-123 2D upscaler（源码自带 load_model：从 state dict 自动推断
    全部架构开关，避免手写构造参数与权重不匹配——exec 2278 缺 170 键教训）。"""
    return load_model(MODEL_FILENAME_2D, device, precision)


def _h3_upscaler_apply_norm(src5d, scale_h, scale_w, tier=2, precision="fp16"):
    """归一化域直接放大。

    ⚠ 口径（exec 2288 全粉红噪声教训）：社区 execute 是
        s_norm = (s_raw - mean) / std ; out = model(s_norm) ; out*std + mean
    即**模型吃归一化域**。H3 的 src5d 本身就是归一化域（VAE latents_mean/std），
    所以直接喂 resizer、输出即归一化域——绝不能先反归一化（会炸成噪声）。
    """
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.float16 if precision == "fp16" else (
        torch.bfloat16 if precision == "bf16" else torch.float32)
    mean, std = _make_norm_tensors(dev, dt)
    x = src5d.to(device=dev, dtype=dt, copy=True)
    resizer = _h3_upscaler_load(dev, precision)
    try:
        with torch.inference_mode():
            # **二次归一化**（exec 2289 粉红噪声根因，2026-12-09 实测定论）：
            # ComfyUI 的 H3 VAE encode 已输出归一化 latent（vae.py encode 末尾
            # (mean-latents_mean)/latents_std，且 latent_format scale_factor=1.0
            # 恒等）→ ComfyUI LATENT 就是归一化域。社区节点对它再做一次
            # (s-mean)/std，即模型训练时吃的是**二次归一化**输入。
            # 我们直接喂 src5d 等于少做这一次 → 输出爆炸（std 7.7 / min -60）。
            # 实测：喂二次归一化后输出 std 1.28，与输入同域，正常。
            x2 = (x - mean) / std
            _h = int(round(x.shape[3] * float(scale_h)))
            _w = int(round(x.shape[4] * float(scale_w)))
            out2 = resizer(x2, target_hw=(_h, _w), tier=tier,
                           enable_chunking=True, chunk_frames=64)
            out = out2 * std + mean   # 回到 src5d（归一化域）
    finally:
        # upscaler 用完必须下卡：364MB 常驻 + 768×1344 二采激活会 OOM
        # （exec 2293/2294 实测）
        try:
            resizer.to("cpu")
        except Exception:
            pass
        torch.cuda.empty_cache()
        import gc as _gc
        _gc.collect()
    return out.float().cpu()


USE_LOCAL_ENSEMBLE = False

# 上采样路径自证：把「这次实际走的是学习型还是回退到插值」打到控制台。
# 背景：_upsample_mid 在倍率不是整数 k 时会静默回退到 bilinear，从外部无法分辨，
#       容易误判成「学习型效果和插值一样」。同一倍率只打一次，避免时间分块刷屏。
_UP_PATH_LOGGED = set()


def _log_up_path(desc, s):
    key = round(float(s), 4)
    if key in _UP_PATH_LOGGED:
        return
    _UP_PATH_LOGGED.add(key)
    print(f"[MinimaxH3-2D] 上采样路径: {desc} | 目标倍率 {float(s):.4f}")

# 时间分块的块长（帧）。上下文额外需要 ±感受野（v12 = 24 帧），单块前向实际帧数为
# chunk + 48。显存不够可下调（如 16），代价是多跑几块。
CHUNK_FRAMES = 32

# ==========================================
# Minimax H3 latent normalization stats (24 channels)
# ==========================================
LATENTS_MEAN = [
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264
]
LATENTS_STD = [
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
    2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523
]



MODEL_FILENAME_2D = "minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors"
VAE_DOWNSAMPLE = 16
CHUNK_FRAMES = 32
_LATENT_UPSCALE_FOLDER = "h3-upscaler"


def _prepare_img2img(pipe, inpaint_video, *, num_frames=0, height=0,
                     width=0, want_audio=True, seed=42):
    """源视频 → (画布 packed 源 latent, 源音频 latent, canvas_h, canvas_w)。

    为真 img2img 通路准备「x0」：只做 VAE 编码，不加噪——加噪与 timestep
    截断在 SetTimesteps 阶段联动完成（那里才知道最终的 t_start）。

    音频：audio_vae posterior.mode()（官方 ref2va 口径，不加噪），归一化后
    转成 PrepareLatents 期望的 (2, C, n) 形状；长度按目标 num_frames 对齐
    （pad 复制末帧 / trim），因为序列布局按 num_audio_latents 预留行数。
    """
    import numpy as np
    import torch
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        patchify_video_latents)
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
        align_num_frames, audio_latent_num_frames)

    vdata = inpaint_video
    audio, sample_rate = None, None
    # ── LATENT 直连（社区二采实践：一采 latent 空间直接精修，免 VAE decode/
    # encode 往返 ~100s 且零往返损失）。h3_latent 对象的 latents 是归一化
    # 空间 5D (1,C,t,h,w)——与下方像素路径产出的 src5d 同空间同语义；
    # audio_latents 是 (2, C_audio, n)，转 channel-major (2n, C) 行布局。
    if isinstance(vdata, dict) and vdata.get("kind") == "h3_latent":
        src5d = vdata["latents"].float()
        audio_lat = None
        alat = vdata.get("audio_latents")
        if want_audio and alat is not None and getattr(pipe, "audio_vae", None) is not None:
            a = alat.float()
            if a.dim() == 3:  # (2, C, n) → channel-major (2n, C)
                audio_lat = a.permute(0, 2, 1).reshape(-1, a.shape[1]).contiguous()
        elif want_audio:
            print("[minimax-h3] img2img(latent): 一采 latent 无音轨，音频全新生成",
                  flush=True)
        torch.cuda.empty_cache()
        print(f"[minimax-h3] img2img 准备（latent 直连）：src5d="
              f"{tuple(src5d.shape)}"
              f"{' + 音轨 ' + str(tuple(audio_lat.shape)) if audio_lat is not None else ''}",
              flush=True)
        return {"src5d": src5d, "audio_latents": audio_lat,
                "canvas_h": int(height), "canvas_w": int(width),
                "patch_size": tuple(getattr(pipe, "patch_size", (1, 2, 2)))}
    if isinstance(vdata, dict) and vdata.get("frames"):
        frames = list(vdata["frames"])
        audio = vdata.get("audio")
        sample_rate = vdata.get("sample_rate")
    else:
        path = (vdata or {}).get("path")
        if not path:
            raise ValueError("minimax.h3.sample(img2img): inpaint_video 无 frames/path")
        d = _decode_video_reference(path)
        frames, audio, sample_rate = d["frames"], d.get("audio"), d.get("sample_rate")
    if not frames:
        raise ValueError("minimax.h3.sample(img2img): 源视频无有效帧")

    # 画布：显式 h/w 优先，否则跟随源视频（与 inpaint 同口径）
    mult = int(getattr(pipe, "canvas_multiple", 32) or 32)
    if int(height) > 0 and int(width) > 0:
        canvas_w, canvas_h = int(width), int(height)
    else:
        w0, h0 = frames[0].size
        canvas_w = max(mult, int(round(w0 / mult)) * mult)
        canvas_h = max(mult, int(round(h0 / mult)) * mult)
    frames = [_resize_cover(f, canvas_w, canvas_h) for f in frames]
    want_n = int(num_frames) if int(num_frames) > 0 else len(frames)
    aligned = align_num_frames(want_n, 17, 5)
    if len(frames) > aligned:
        frames = frames[:aligned]
    while len(frames) < aligned:
        frames.append(frames[-1])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    vae = pipe.vae
    pixels = torch.from_numpy(
        np.stack([np.asarray(f) for f in frames])
    ).permute(3, 0, 1, 2).unsqueeze(0).to(device)  # (1,3,T,H,W) uint8
    pixel_mean = torch.tensor(pipe.pixel_mean, device=device,
                              dtype=torch.bfloat16).view(1, -1, 1, 1, 1)
    pixel_std = torch.tensor(pipe.pixel_std, device=device,
                             dtype=torch.bfloat16).view(1, -1, 1, 1, 1)
    pixels_f = (pixels.to(torch.bfloat16).div(255.0) - pixel_mean) / pixel_std
    del pixels
    with torch.no_grad():
        posterior = vae.encode(pixels_f, return_dict=False)[0]
        latent = posterior.sample(generator=torch.Generator().manual_seed(
            int(getattr(pipe, "keyframe_encode_seed", 42))))
    del pixels_f, posterior
    if device.type == "cuda":
        torch.cuda.empty_cache()
    lm = torch.as_tensor(vae.config.latents_mean, dtype=torch.float32,
                         device="cpu").view(1, -1, 1, 1, 1)
    ls = torch.as_tensor(vae.config.latents_std, dtype=torch.float32,
                         device="cpu").view(1, -1, 1, 1, 1)
    src5d = ((latent.float().cpu() - lm) / ls)  # (1,C,t,h,w) fp32 cpu

    # ── 音轨（可选） ──
    audio_lat = None
    if want_audio and audio is not None and getattr(pipe, "audio_vae", None) is not None:
        avec = pipe.audio_vae
        wav = audio if torch.is_tensor(audio) else torch.as_tensor(audio)
        wav = wav.float()
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        elif wav.shape[0] > 2:
            wav = wav[:2]
        wav = _resample_linear(wav, int(sample_rate or 32000),
                               int(getattr(pipe, "audio_sampling_rate", 32000) or 32000))
        with torch.no_grad():
            aposterior = avec.encode(wav[:, None].to(device), return_dict=False)[0]
        # 官方口径：先 transpose(1,2) → (2,T,C)，再按最后一维归一化
        alat = aposterior.mode().float().cpu().transpose(1, 2)
        am = torch.as_tensor(avec.config.latents_mean, dtype=torch.float32).view(1, 1, -1)
        asd = torch.as_tensor(avec.config.latents_std, dtype=torch.float32).view(1, 1, -1)
        alat = (alat - am) / asd
        target_n = int(audio_latent_num_frames(
            aligned, fps=float(getattr(pipe, "fps", 24) or 24)))
        n = int(alat.shape[1])
        if n >= target_n:
            alat = alat[:, :target_n, :]
        else:  # pad：复制末帧（音轨比目标短时）
            pad = alat[:, -1:, :].repeat(1, target_n - n, 1)
            alat = torch.cat([alat, pad], dim=1)
        # channel-major 行布局（与 PrepareLatents 的 audio_rows 同构：
        # (2,C,n) → (2*n, C)，前 n 行声道 0、后 n 行声道 1）
        audio_lat = alat.reshape(-1, alat.shape[-1]).contiguous()
    elif want_audio:
        print("[minimax-h3] img2img: 源视频无音轨，音频仍全新生成", flush=True)

    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[minimax-h3] img2img 准备：{len(frames)} 帧 {canvas_w}x{canvas_h} "
          f"src5d={tuple(src5d.shape)}"
          f"{' + 音轨 ' + str(tuple(audio_lat.shape)) if audio_lat is not None else ''}",
          flush=True)
    return {"src5d": src5d, "audio_latents": audio_lat,
            "canvas_h": canvas_h, "canvas_w": canvas_w,
            "patch_size": tuple(getattr(pipe, "patch_size", (1, 2, 2)))}


def _install_img2img_truncate(pipe, ctx, keep_ratio, num_steps=5):
    """patch SetTimestepsStep.__call__：按 keep_ratio 构造 img2img 的
    sigma schedule，并把生成行/音频行换成 scale_noise(源, t_start, 原噪声)。

    语义：keep_ratio = 保留的源强度。sigma_start = 1 - keep（噪声水平），
    起点 latent = keep·源 + (1-keep)·噪声（H3 约定 x_t = t·x0 + (1-t)·noise，
    t = 1-σ）。schedule 从 sigma_start 走指数 shift 降到 0（与官方同族，
    只是起点提前），评估步数 ≈ 原步数 × keep。

    ⚠ 不能用「截断官方 schedule」实现：shift=12 把 5 步的 timesteps 全压到
    ≤0.2（首采实证 t_start=0.077 = 92% 噪声 ≈ 重新生成）。必须显式构造。

    ⚠ timesteps / audio_timesteps / row_timestep_plan / latents /
    audio_latents 都是 PipelineState.values 的中间输出（BlockState
    AttributeError 教训）。直接改 values。

    返回 restore 函数。
    """
    import torch
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        MiniMaxH3SetTimestepsStep,)

    cls = MiniMaxH3SetTimestepsStep
    orig = cls.__call__
    zctx = ctx

    def _inverse_shift(sig, s):
        # shift(σ_raw) = s·σ_raw/(1+(s-1)·σ_raw) = sig → σ_raw
        return float(sig) / (float(s) - (float(s) - 1.0) * float(sig))

    def patched(self, components, state):
        components, state = orig(self, components, state)
        device = components._execution_device
        vals = state.values
        keep = float(zctx.get("keep", keep_ratio))
        keep = max(0.05, min(0.95, keep))
        sigma_start = 1.0 - keep
        _ts0 = vals.get("timesteps")
        n_orig = 0 if _ts0 is None else len(_ts0)
        n_eval2 = max(2, min(int(round(max(1, n_orig) * keep)) + 1, 60))
        sv = float(getattr(components.scheduler, "_shift", 12.0) or 12.0)
        sa = float(getattr(components.audio_scheduler, "_shift", 3.0) or 3.0)
        # 视频 schedule：raw linspace(σ_raw, 0, n+1) → shift → 严格递减至 0
        raw0 = _inverse_shift(sigma_start, sv)
        raw = torch.linspace(raw0, 0.0, n_eval2 + 1, dtype=torch.float32)
        sig_v = sv * raw / (1 + (sv - 1) * raw)
        components.scheduler.set_timesteps(sigmas=sig_v, device=device)
        # 音频 schedule 同构（shift 不同）
        raw_a0 = _inverse_shift(sigma_start, sa)
        raw_a = torch.linspace(raw_a0, 0.0, n_eval2 + 1, dtype=torch.float32)
        sig_a = sa * raw_a / (1 + (sa - 1) * raw_a)
        components.audio_scheduler.set_timesteps(sigmas=sig_a, device=device)
        ts = components.scheduler.timesteps
        ats = components.audio_scheduler.timesteps
        vals["timesteps"] = ts
        vals["audio_timesteps"] = ats
        vals["row_timestep_plan"] = [
            tuple(
                tensor.to(device)
                for tensor in self.build_row_timesteps(
                    vals["video_indices"], vals["audio_indices"],
                    int(vals.get("num_condition_video_rows") or 0),
                    int(vals.get("num_condition_audio_rows") or 0),
                    int(vals["text_indices"].numel()),
                    float(timestep), float(audio_timestep),
                    max(float(timestep), components.keyframe_noise_aug),
                    1.0,
                )
            )
            for timestep, audio_timestep in zip(ts, ats)
        ]
        t_start = float(1.0 - sigma_start)  # = keep（清洁度）
        # 生成行替换为「源 + 噪声」起点
        n_cond = int(vals.get("num_condition_video_rows") or 0)
        lat = vals["latents"]
        gen_rows = lat[n_cond:]
        src_packed = zctx["src_packed"].to(device=gen_rows.device,
                                          dtype=gen_rows.dtype)
        if src_packed.shape[0] != gen_rows.shape[0]:
            raise ValueError(
                f"img2img: 源 latent 行数 {src_packed.shape[0]} 与生成行 "
                f"{gen_rows.shape[0]} 不匹配（源视频尺寸/帧数须与生成参数一致）")
        noise_v = vals.get("_img2img_noise")
        if noise_v is None:
            noise_v = torch.randn_like(gen_rows)
        noised = (t_start * src_packed + (1.0 - t_start) * noise_v)
        vals["latents"] = torch.cat([lat[:n_cond], noised], dim=0) if n_cond > 0 else noised

        # 音频：源音频加噪到同一 t（保留音效语义）
        alat = zctx.get("audio_latents")
        if alat is not None and vals.get("audio_latents") is not None:
            n_ca = int(vals.get("num_condition_audio_rows") or 0)
            acur = vals["audio_latents"]
            gen_a = acur[n_ca:]
            asrc = alat.to(device=gen_a.device, dtype=gen_a.dtype)
            if asrc.shape[0] == gen_a.shape[0]:
                noise_a = vals.get("_img2img_noise_audio")
                if noise_a is None:
                    noise_a = torch.randn_like(gen_a)
                anoised = (t_start * asrc + (1.0 - t_start) * noise_a)
                vals["audio_latents"] = (torch.cat([acur[:n_ca], anoised], dim=0)
                                         if n_ca > 0 else anoised)
                print(f"[minimax-h3] img2img: 音频走同一 t={t_start:.3f} 起点"
                      "（保留原音效）", flush=True)
            else:
                print(f"[minimax-h3] img2img: 音频行数不匹配 "
                      f"({asrc.shape[0]} vs {gen_a.shape[0]})，音频全新生成",
                      flush=True)

        zctx["t_start"] = t_start
        print(f"[minimax-h3] img2img: keep={keep:.2f} σ_start={sigma_start:.3f} "
              f"t_start={t_start:.3f}，评估 {n_eval2} 次"
              f"（原 {n_orig} 步 schedule 重建）", flush=True)
        return components, state

    cls.__call__ = patched
    return lambda: setattr(cls, "__call__", orig)


def _sched_value(ctx, step_i):
    """按 mask_schedule 计算当前步的保留强度（0=不保留/全生成，1=全冻结）。

    对应 ComfyUI `denoise_mask_function(sigma, denoise_mask, extra_options)`：
    把「保留强度」表达为采样进度的函数。内置曲线：

    - ``linear``（默认）：``soft0 → 1.0`` 线性升温
      早期步用源结构锚住姿态，末步纯生成不留残影
    - ``cosine``：``soft0 → 1.0`` 余弦缓入（前期锚定更久，适合姿态复杂素材）
    - ``window``：仅在 ``[start, end]`` 进度区间内按 ``soft0`` 保留，
      区间外完全放开——等价 Wan-Animate 2 的 pose_start_percent/
      pose_end_percent（「动作在早期就定型，0.7 后可放松细节」）
    - ``const``：恒为 ``soft0``（旧行为，容易留残影，仅调试用）
    """
    soft0 = float(ctx.get("soft_alpha", 1.0))
    if soft0 >= 1.0 or step_i is None:
        return soft0
    total = max(1, int(ctx.get("num_steps", 0) or 0))
    frac = min(1.0, max(0.0, step_i / max(1, total - 1)))
    mode = str(ctx.get("mask_schedule", "linear")).lower()

    if mode == "const":
        return soft0
    if mode == "cosine":
        import math
        w = 0.5 - 0.5 * math.cos(math.pi * frac)   # 0→1 缓入
        return soft0 + (1.0 - soft0) * w
    if mode == "window":
        start = float(ctx.get("window_start", 0.0))
        end = float(ctx.get("window_end", 1.0))
        if frac < start or frac > end:
            return 1.0        # 区间外：完全放开（纯生成）
        span = max(1e-6, end - start)
        w = min(1.0, (frac - start) / span)
        return soft0 + (1.0 - soft0) * w
    # linear（默认）
    return soft0 + (1.0 - soft0) * frac


class _H3ProgressHook:
    """采样进度 + 进度卡片预览：包装 MiniMaxH3DenoiseLoopWrapper.loop_step。

    与 video.sample 的 preview_cb 同口径（画布体验对齐 video-gen）：
    每步结束 `job.set_progress(cur, total)`；preview_every>0 时把
    `preview.progress_card`（纯渲染进度卡片，零模型开销）写入 PreviewBuffer，
    画布经节点 stdout 的 FLOWX_PREVIEW 地址拉取 /preview/{job_id}。
    H3 视频 latent 是 3D 联合音视频 packed 序列，无法廉价投影成图（同
    video.sample 结论），故用进度卡片。

    进度口径：total = steps + 2 —— 0=prepare（inpaint/img2img/guide 准备）、
    1=准备完成（进入 pipe 内部 encode）、2..=denoise 步（step i → 2+i）、
    total=采样收尾（_op_sample 置满）。

    与 _InpaintHook / _FunControlHook 的叠加：三者都 patch 同一个
    loop_step。本 hook 保存安装时的 cls.loop_step（可能是被别的 hook 包装过的
    版本）并在 restore 时恢复；用法 = 在外层先装后卸（try/finally LIFO），
    内层 hook 的 install/restore 不受影响。
    """

    def __init__(self, total, base=1, preview_every=0):
        self.total = max(1, int(total))
        self.base = int(base)   # denoise 首步进度点 = base + i + 1
        self.every = int(preview_every or 0)
        self._cls = None
        self._orig = None

    def install(self):
        from diffusers.modular_pipelines.minimax_h3.denoise import (
            MiniMaxH3DenoiseLoopWrapper)
        self._cls = MiniMaxH3DenoiseLoopWrapper
        self._orig = self._cls.loop_step
        hook = self
        orig = self._orig

        def patched(loop_self, components, block_state, i, t):
            out = orig(loop_self, components, block_state, i=i, t=t)
            try:
                hook._report(i)
            except Exception as e:  # 进度/预览失败绝不影响采样
                print(f"[minimax-h3] progress hook 上报失败（忽略）: {e}",
                      flush=True)
            return out

        self._cls.loop_step = patched
        return self

    def _report(self, i):
        job = execution.current()
        if job is None:
            return  # 同步 /op 调用无 job 上下文：不录进度/预览
        cur = min(self.total, self.base + int(i) + 1)
        job.set_progress(cur, self.total)
        if self.every > 0:
            steps_total = max(1, self.total - self.base)
            rec = preview.recorder_for(job.id, self.every)
            if rec.want(int(i), steps_total):
                rec.push_pil(preview.progress_card(cur, self.total),
                             cur / max(1, self.total))

    def restore(self):
        if self._cls is not None and self._orig is not None:
            self._cls.loop_step = self._orig


class _InpaintHook:
    """MiniMaxH3DenoiseLoopWrapper.loop_step 的 monkeypatch 混合器。"""

    def __init__(self, ctx):
        self.ctx = ctx

    def install(self):
        from diffusers.modular_pipelines.minimax_h3.denoise import (
            MiniMaxH3DenoiseLoopWrapper)
        self._cls = MiniMaxH3DenoiseLoopWrapper
        self._orig = self._cls.loop_step
        hook = self

        def patched(loop_self, components, block_state, i, t):
            ctx = hook.ctx
            import torch
            dev, dt = block_state.latents.device, block_state.latents.dtype
            if ctx.get("_gpu_src") is None:  # 缓存：勿每步重复 H2D
                ctx["_gpu_src"] = ctx["src_packed"].to(device=dev, dtype=dt)
                ctx["_gpu_mask"] = torch.from_numpy(ctx["mask_packed"]).to(
                    device=dev, dtype=dt)
            mask_t = ctx["_gpu_mask"]
            n_cond = int(getattr(block_state, "num_condition_video_rows", 0)
                         or 0)
            # latents 是 2D (rows, dim)——denoise.py:229 直切
            # latents[nc:]（noise_pred 才是 3D (1,rows,dim)，别搞混）。
            rows_total = block_state.latents.shape[0]
            gen_rows = rows_total - n_cond
            if gen_rows != ctx["src_packed"].shape[0]:
                raise ValueError(
                    f"inpaint: 生成行数 {gen_rows} 与源 latent "
                    f"{ctx['src_packed'].shape[0]} 不匹配（源视频尺寸/帧数"
                    f"须与生成参数一致）")
            if i == 0 and ctx["noise_eps"] is None:
                # 捕获与生成区同一份初始噪声（所有条件共用同一 RNG 流，
                # 对齐 ComfyUI minimax `_cond_video_rows` 的注释语义）
                ctx["noise_eps"] = block_state.latents[n_cond:].clone()

            if bool(ctx.get("native", 0)):
                # ══ 原生 inpaint（ComfyUI denoise_mask 机制的逐行移植）══
                # 回拉钩子的根治替代：旧方案每步强制拉回保留区，但模型被
                # 告知「所有 token 都在流 σ」——干净内容挂着噪声标签，分布
                # 外输入导致遮罩内生成崩塌（碎玻璃/几何马赛克纹理，2020
                # 纯 ref2va 实验证实与 LoRA 无关，根因在栈）。
                # 原生机制三件套（comfy-src/minimax/model.py:637-700）：
                # ① 保留行时间戳钉在 max(t, 0.999)（=cond 行的
                #    keyframe_noise_aug，"just short of clean"）——
                #    模型知道保留区是干净的；
                # ② 保留行速度置零（out *= denoise_mask）——永不更新，
                #    无需每步回拉；
                # ③ 初始值 = aug·src+(1-aug)·noise（与钉住值语义一致）。
                init_s = float(ctx.get("init_strength", 1.0))
                if i == 0:
                    aug = float(ctx.get("cond_aug", 0.999))
                    injected = (aug * ctx["_gpu_src"]
                                + (1.0 - aug) * ctx["noise_eps"])
                    cur = block_state.latents[n_cond:]
                    if init_s >= 1.0:
                        gen_init = cur  # 纯噪声（默认）
                    else:
                        # **掩码背景初始化**（Wan-Animate replace 语义，
                        # exec 1945 机制移植）：生成区从「带人形黑洞/
                        # 马赛克的背景 latent」部分加噪起步，而不是纯
                        # 噪声——模型看得见"被遮住的人形"，洞形引导
                        # 姿态、马赛克块带原人物色彩统计作锚。配
                        # inpaint_video 接 video.bg_erase(black/mosaic)。
                        gen_init = ((1.0 - init_s) * ctx["_gpu_src"]
                                    + init_s * ctx["noise_eps"])
                    block_state.latents[n_cond:] = (
                        gen_init * mask_t + injected * (1.0 - mask_t))
                # 步前快照：step 后按行恢复（见下方"恢复"注释）
                pre_rows = block_state.latents[n_cond:].clone()
                # 逐行时间戳：改写本步 row_timestep_plan
                unique_t, t_idx = block_state.row_timestep_plan[i]
                row_t = unique_t[t_idx].clone()
                dif = getattr(block_state, "denoiser_input_fields", None)
                vidx = (dif.get("video_indices")
                        if isinstance(dif, dict) else None)
                if vidx is None:  # 兜底：video 行在打包序列最前
                    vidx = torch.arange(rows_total, device=row_t.device)
                gen_pos = vidx[n_cond:].to(row_t.device)
                preserved = (mask_t.squeeze(1) < 0.5).to(row_t.device)
                # pin 与 before_denoise 的 cond 行表达式逐字一致：
                # max(float(t), keyframe_noise_aug=0.999)
                row_t[gen_pos[preserved]] = max(float(t), 0.999)
                if init_s < 1.0:
                    # 生成行诚实标签（ComfyUI 连续 mask 语义："mask
                    # value m puts a row at sigma = m * sigma_stream,
                    # label = 1 - m·σ"）：行内容噪声是 init_s·σ_stream
                    # （timesteps=1-σ 约定 → σ_stream=1-t），标签如实
                    # 反映，避免"内容比标签干净"的分布外错配。
                    row_t[gen_pos[~preserved]] = (
                        1.0 - init_s * (1.0 - float(t)))
                new_unique, new_idx = torch.unique(
                    row_t, sorted=True, return_inverse=True)
                block_state.row_timestep_plan[i] = (new_unique, new_idx)
                components, block_state = hook._orig(
                    loop_self, components, block_state, i=i, t=t)
                # **冻结恢复**（2022 背景涂污事故修复）：loop_step 里
                # denoiser 和 scheduler step 是顺序执行的整体，步后拿到的
                # noise_pred 已经被消费过——"速度置零"写在步后是无效操作。
                # 而且 t=0.999 的钉住行在 x0 形式更新 x'=r·x+(1-r)·x0_est
                # 下仍会每步向模型重估的 x0 漂移（=背景涂污的根因）。
                # ComfyUI 的 out *= denoise_mask 本质是"保留行零更新"，
                # 与其等价的正确实现 = 步后把保留行恢复为步前快照。
                lat = block_state.latents[n_cond:]
                block_state.latents[n_cond:] = (
                    lat * mask_t + pre_rows * (1.0 - mask_t))
            else:
                # **输入混合**（对齐 ComfyUI KSamplerX0Inpaint：模型前向前把
                # 保留区拉回条件强度）——模型因此看到"保留区是干净的"，
                # 而不是只看输出被覆盖。
                hook._mix(block_state, components, n_cond, mask_t,
                          sigma_idx=0, step_i=i, phase="in")
                components, block_state = hook._orig(
                    loop_self, components, block_state, i=i, t=t)
                # **输出混合**：预测结果里保留区强制回到条件强度
                hook._mix(block_state, components, n_cond, mask_t,
                          sigma_idx=None, step_i=i, phase="out")
            # 末步：decode 前把 VAE 挪回卡（inpaint 期间被挪 CPU 让显存）
            if i == len(block_state.timesteps) - 1 and ctx.get("_vae_cpu"):
                components.vae.to("cuda")
                if getattr(components, "audio_vae", None) is not None:
                    components.audio_vae.to("cuda")
            return components, block_state

        hook._orig = self._orig
        self._cls.loop_step = patched
        return self

    def _mix(self, block_state, components, n_cond, mask_t, sigma_idx,
             step_i=None, phase="out"):
        """遮罩外拉回源轨迹；遮罩内按 soft/lock 参数调节源约束强度。

        统一成一个 effective_mask 计算（遮罩内生成权重）：
        - 硬 inpaint（soft=1.0）：eff = mask（遮罩内全自由）
          ⚠ 真机实测：人物替换场景下姿态会严重漂移（直立施法→俯身跪伏）。
        - **推荐档位 soft=0.7**：soft **schedule** 线性升温
          （第0步 0.7 锚源结构 → 最后一步 1.0 纯生成）——前期锁姿态、
          后期不留残影。⚠ 恒定 soft 会每步注入源人物轮廓→重影。
        - 方案② lock：前 lock 步 eff = 0（全图拉回源）。
          ⚠ 实测对 turbo 8 步蒸馏 LoRA 有害：跳过前几步破坏蒸馏轨迹
          → 身份注入失效；且锁步结束时有重影。默认关闭，不推荐。
        """
        ctx = self.ctx
        sched = components.scheduler
        sigmas = getattr(sched, "sigmas", None)
        if sigmas is None:
            return
        idx = sigma_idx if sigma_idx is not None else int(
            getattr(sched, "_step_index", 0) or 0)
        idx = max(0, min(int(idx), len(sigmas) - 1))
        sig = float(sigmas[idx])
        src = ctx["_gpu_src"]
        # **条件注入强度（对齐 ComfyUI minimax VISUAL_COND_TIMESTEP=0.999）**
        # ComfyUI 原话：「preserved regions run at the cond timestep, inject
        # them at cond strength」+ `_cond_video_rows` 里
        #   r = aug * r + (1 - aug) * noise
        # 即保留区用**固定 aug**（0.999，几乎干净）注入，**与当前采样 σ
        # 无关**。旧实现用 (1-σ)·src + σ·noise 会随步加噪：σ≈1 时源几乎被
        # 噪声淹没 → 早期步丢信息 → 只能靠 soft<1 多放源进来，而恒定混合
        # 又留残影（真机 A/B 两难）。aug 模式从根上消除这个矛盾。
        aug = float(ctx.get("cond_aug", 0.999))
        if aug >= 1.0:
            injected = src
        elif aug >= 0.0:
            injected = aug * src + (1.0 - aug) * ctx["noise_eps"]
        else:  # aug<0：兼容旧行为（按 sigma 加噪），供 A/B 对比
            injected = (1.0 - sig) * src + sig * ctx["noise_eps"]

        # ── 有效 mask = mask × 强度曲线（**回调化**，对齐 ComfyUI 的
        # `denoise_mask_function(sigma, mask, ...)` 设计：mask 是 sigma 的
        # 函数，而不是硬编码曲线。这样"何时放开保留区"可插拔，
        # 与 Wan-Animate 2 的 pose_start_percent/pose_end_percent 同源。
        # 内置三种曲线（mask_schedule）：
        #   linear（默认）  soft0 → 1.0 线性升温（前期锚结构、后期纯生成）
        #   cosine          余弦缓入，前期锚定更久
        #   window          只在 [start,end] 区间作用，区间外完全放开
        #                    （= Wan-Animate2 的 pose_start/end_percent 语义）
        soft_i = _sched_value(ctx, step_i)
        eff = mask_t * soft_i
        # ── 方案② lock：前 N 步全图冻结（实测对 turbo 蒸馏 LoRA 有害：
        # 跳过前几步会破坏 8 步蒸馏轨迹 → 身份注入失效，默认关闭）
        lock_steps = int(ctx.get("lock_steps", 0) or 0)
        if lock_steps > 0 and step_i is not None and step_i < lock_steps:
            eff = eff * 0.0  # 全图冻结：完全跟源轨迹

        cur = block_state.latents[n_cond:]
        block_state.latents[n_cond:] = cur * eff + injected * (1.0 - eff)

    def restore(self):
        self._cls.loop_step = self._orig


class _FunControlHook:
    """Fun ControlNet 注入：包装 MiniMaxH3DenoiseLoopWrapper.loop_step。

    机制（对齐 ComfyUI MiniMaxH3FunControlPatch）：
    ① 每个采样步在原始 loop_step 外层加注入开关：sigma ∈ [end,start]
       时激活，外则跳过（映射 start/end_percent → ComfyUI sigma 语义
       = H3 的 1-timestep）；
    ② 激活时 pristine transformer forward（原 loop_step 的 denoiser 原样走）
       + 控制流按 injection_layers 逐层注入 skip（after_proj(c)×strength，
       音频行置零）；非激活时 pristine 原样，不跑控制网。
    
    激活窗的 sigma 来自 block_state.timesteps[i]（H3 的视频 sigma 序列，
    t ∈ [0,1]，timestep = 1 - sigma），与 ComfyUI percent_to_sigma(
    shift=12.0) 同口径：σ_t = 12(1-t)/(12(1-t)+t)。
    
    非激活步：只跑 pristine（不占用控制网显存），等效无控制。"""

    def __init__(self, ctx):
        self.ctx = ctx
        self.patch = None

    def install(self, pipe):
        from diffusers.modular_pipelines.minimax_h3.denoise import (
            MiniMaxH3DenoiseLoopWrapper)

        ctx = self.ctx
        patch = ctx["_patch"]
        self.patch = patch
        tr = getattr(pipe, "transformer_ref", None)
        if tr is None:
            tr = pipe.transformer
        patch._tr = tr
        # 预计算布局位置（packed 序列：文本 + 条件/参考视频 + 目标音频 + 目标视频）
        ctx["_layout"] = None
        patch._audio_positions = None
        patch._video_positions = None
        patch._video_update_mask = None
        self._cls = MiniMaxH3DenoiseLoopWrapper
        self._orig = self._cls.loop_step
        hook = self

        def patched(loop_self, components, block_state, i, t):
            patch = hook.patch
            ctx = hook.ctx
            # 延迟初始化：首个激活步编码控制 latent（此时画布/行数已定）
            if ctx["_layout"] is None:
                hook._init_layout(components, block_state, i, t)

            # H3 的视频 sigma 序列 = block_state.timesteps（t ∈ [0,1]，
            # timestep = 1 - sigma）。不是步索引 i——用错会导致只有第一步
            # 激活（exec 2328 实证：动作不精确，控制只注入了首帧）。
            timesteps = getattr(block_state, "timesteps", None)
            if timesteps is not None and i < len(timesteps):
                t_val = float(timesteps[i].item() if hasattr(timesteps[i], "item")
                              else timesteps[i])
                sigma = hook._sigma_of(block_state, t_val)
            else:
                sigma = hook._sigma_of(block_state, float(t) if t is not None else 0.0)
            start = hook._sigma_of(block_state, ctx["start"], is_percent=True)
            end = hook._sigma_of(block_state, ctx["end"], is_percent=True)
            active = end <= sigma <= start

            if not active:
                # 非激活：pristine 原样（不注入、不跑控制网）
                return hook._orig(loop_self, components, block_state, i=i, t=t)

            # 激活步：install transformer patch（替换 forward 为控制版）
            tr = patch._tr
            if not getattr(patch, "_installed", False):
                print(f"[minimax-h3] fun diag rows={patch.control_latent_rows.shape} "
                      f"layers={len(patch.layers)}", flush=True)
                patch.install(tr)
            try:
                out = hook._orig(loop_self, components, block_state, i=i, t=t)
            finally:
                # 每步都卸载：forward 方法替换是原地副作用，残留会在
                # 下一步非激活时仍然触发（乃至污染后续 gen）——用完即还原
                patch.restore()
            return out

        hook._orig = self._orig
        self._cls.loop_step = patched
        return self

    def _packed_positions(self, block_state):
        """从 packed 序列结构推 (video_positions, update_mask, audio_positions)。

        build_packed_sequence 返回 num_condition_video_rows（条件行数），
        目标视频 = 打包序列尾部 num_target_video_rows 行；音频行 =
        sequence_length - num_target_video_rows - num_condition_video_rows
        - num_text_tokens 的区间（ref2va 含参考音频，fl2va 只有目标音频）。
        update_mask = 目标视频行（True）。"""
        import torch

        ctx = self.ctx
        dif = getattr(block_state, "denoiser_input_fields", {}) or {}
        video_indices = dif.get("video_indices")
        audio_indices = dif.get("audio_indices")
        n_cond = int(getattr(block_state, "num_condition_video_rows", 0) or 0)
        target_rows = self.ctx["_target_video_rows"]
        if video_indices is not None:
            video_positions = video_indices.cpu()
            update = torch.zeros(video_positions.shape[0], dtype=torch.bool)
            update[n_cond:n_cond + target_rows] = True
        else:
            # 兜底：fl2va 打包 [text | cond video | target audio | target video]
            text_len = int(getattr(block_state, "num_text_tokens", 0) or 0)
            n_audio = int(getattr(block_state, "num_audio_latents", 0) or 0) * 2
            video_positions = torch.arange(
                text_len + n_cond + n_audio,
                text_len + n_cond + n_audio + target_rows)
            update = torch.ones(video_positions.shape[0], dtype=torch.bool)
        audio_positions = (audio_indices.cpu()
                           if audio_indices is not None else None)
        return video_positions, update, audio_positions

    def _init_layout(self, components, block_state, i, t):
        """首步初始化：编码控制 latent → 行数对齐 → patch.prepare_control。"""
        import torch
        from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
            video_latent_num_frames)

        ctx = self.ctx
        pipe = ctx["pipe"]
        # loop_step 的 block_state 无 height/width 字段（画布是 before_denoise
        # 的布局属性，不进 denoise 的 BlockState）。优先用调用方传的显式
        # height/width（_gen_execute kwargs）；否则用控制视频自身尺寸兜底
        # （契约：控制视频须与生成画布一致——v1 强校验）
        canvas_h = int(ctx.get("height") or 0)
        canvas_w = int(ctx.get("width") or 0)
        if canvas_h <= 0 or canvas_w <= 0:
            cv = ctx.get("control_video")
            if isinstance(cv, dict) and cv.get("frames"):
                canvas_w, canvas_h = cv["frames"][0].size
        if canvas_h <= 0 or canvas_w <= 0:
            raise ValueError("minimax.h3: fun control 未拿到生成画布"
                             "（height/width 未显式给定时由 layout 填）")
        rows_per_frame = (canvas_h // 16 // 2) * (canvas_w // 16 // 2)
        latent_frames = video_latent_num_frames(
            int(ctx.get("num_frames") or 125), 17, 5)
        target_rows = latent_frames * rows_per_frame
        ctx["_target_video_rows"] = target_rows
        patch = ctx["_patch"]
        patch.prepare_control(
            ctx["control_video"], pipe, canvas_h, canvas_w,
            num_target_video_rows=target_rows,
            num_audio_rows=int(getattr(block_state, "num_audio_latents", 0)
                               or 0) * 2)
        if patch.control_latent_rows is None:
            raise ValueError("minimax.h3: prepare_control 后 "
                             "control_latent_rows 仍为 None（_init_layout 未完成）")
        print(f"[minimax-h3] fun control init rows="
              f"{patch.control_latent_rows.shape[0]} patch_id={id(patch)}",
              flush=True)
        ctx["_layout"] = True

    def _sigma_of(self, block_state, value, is_percent=False):
        """percent → sigma（ComfyUI ModelSamplingFlow percent_to_sigma，
        shift=12）：σ = 12(1-p)/(12(1-p)+p)。timesteps 序列的 sigma = 1-t。"""
        if is_percent:
            p = float(value)
            if p <= 0.0:
                return 1.0
            if p >= 1.0:
                return 0.0
            return 12.0 * (1.0 - p) / (12.0 * (1.0 - p) + p)
        # timestep（H3 的 t ∈ [0,1]）→ sigma = 1 - t
        return 1.0 - float(value)

    def restore(self):
        self._cls.loop_step = self._orig
        if self.patch is not None:
            self.patch.restore()


def _install_ancestral_step(pipe, eta, s_noise=1.0):
    """把 pipe.scheduler.step 换成 ancestral（ComfyUI er_sde 语义）版本。

    动机：H3 官方/akatz 人物替换配方用 er_sde（Euler 随机搅动）——
    纯 Euler η=0 的确定性轨迹里，遮罩内生成被 patch 硬边界反复"纠正"，
    高频妥协纹理（碎片/豹纹）没有机会在多步间重新协商。ancestral
    每步注入新噪声，让各块反复重试（k-diffusion sample_euler_ancestral）。

    数学（对齐 k-diffusion get_ancestral_step，适配 H3 的 data-ward
    velocity：denoised = x + σ_t·v，σ∈[0,1]，x=(1-σ)·x0+σ·ε）：
      σ_up   = min(σ_next, η·√(σ_next²·(σ²−σ_next²)/σ²))
      σ_down = √(σ_next² − σ_up²)      # 确定性段只走到 σ_down
      x'     = (σ_down/σ)·x + (1−σ_down/σ)·x0   # Euler 混合（同原式）
      x_next = x' + σ_up·ε_new          # 补新噪声
    方差守恒 σ_down²+σ_up²=σ_next²，边际分布与确定性版一致——
    只改变"路径"，不改变目标噪声水平。末步 σ_next=0 自动退化为纯 Euler。
    只换视频 scheduler；audio_scheduler 保持确定性（音频不需要搅动）。
    """
    import torch
    sched = pipe.scheduler
    orig_step = sched.step
    eta = float(eta)
    s_noise = float(s_noise)

    def ancestral_step(model_output, timestep, sample, return_dict=False):
        if not isinstance(timestep, torch.Tensor):
            timestep = torch.tensor(timestep, dtype=sample.dtype,
                                    device=sample.device)
        timestep = timestep.to(device=sample.device, dtype=sample.dtype)
        if sched._step_index is None:
            sched._step_index = (sched.index_for_timestep(timestep)
                                 if sched._begin_index is None
                                 else sched._begin_index)
        sft = 1 - timestep
        while sft.ndim < sample.ndim:
            sft = sft.unsqueeze(-1)
        denoised = sample + sft * model_output
        cd = (torch.float32 if sample.dtype in (torch.float16, torch.bfloat16)
              else sample.dtype)
        sig = float(sched.sigmas[sched._step_index])
        sig_n = float(sched.sigmas[sched._step_index + 1])
        s_up = 0.0
        s_down = sig_n
        if eta > 0.0 and sig_n > 0.0 and sig > sig_n:
            s_up = min(sig_n, eta * (sig_n ** 2 * (sig ** 2 - sig_n ** 2)
                                     / sig ** 2) ** 0.5)
            s_down = (sig_n ** 2 - s_up ** 2) ** 0.5
        ratio = s_down / sig
        prev = (ratio * sample.to(cd)
                + (1.0 - ratio) * denoised.to(cd))
        if s_up > 0.0:
            prev = prev + s_noise * s_up * torch.randn(
                prev.shape, dtype=cd, device=prev.device)
        prev = prev.to(dtype=sample.dtype)
        sched._step_index += 1
        return (prev,)

    sched.step = ancestral_step  # 实例属性遮蔽类方法，restore 用 orig 恢复
    return sched, orig_step


# ---------------------------------------------------------------------------
# Add Guide（ComfyUI MiniMaxH3AddGuide 移植，2026-12）：
# 多帧画面 + 音轨「锚定」到目标视频时间轴的任意像素帧位置——长视频续写的
# 正解（替代末帧单帧续接：运动惯性 + 音轨语义都能续上）。
#
# 机制（comfy-src/nodes_minimax_h3.py MiniMaxH3AddGuide +
# comfy-src/minimax/model_master.py PackedLayout 逐行对拍）：
# - 引导帧数对齐 17k+5（>=5 帧向下裁；<5 帧退化单帧；22 帧 = 7 latent token）
# - 时间锚：cond_t = text_len + (5/3) * frame_idx；视频块内每 latent 帧的
#   rotary 时间 = 从 cond_t 起的 (5/3)*(1,4,4,4,4) spans 前缀和；音频行从同一
#   cond_t 起 1.0/latent（24fps * 5/3 = 40 latent/s 对齐），w 钉目标宽度网格两端
# - 条件值：画面 center-crop 到目标画布 → 视频 VAE 编码（seed 42）→ 加噪到
#   aug=0.999；音轨 → 音频 VAE posterior.mode()（不采样、不加噪，
#   AUDIO_COND_TIMESTEP=1.0）→ 归一化 → channel-major 打包
# - 条件行永不去噪：布局把引导行计为前导条件行（num_condition_video/audio_
#   rows），denoise 循环只写 latents[nc:]，AfterDenoise 丢弃条件行——
#   diffusers 侧这三个环节**本来就通用**（ref2va 布局已有多帧块+音频条件行），
#   只需推广 fl2va/t2va 布局步骤 + 注入条件值。
# - 引导不进文本侧（无 <Picture> vision token，与 ComfyUI Add Guide 一致）。
# - 音频裁剪：max_rt = floor(目标 audio_latents - (5/3)*frame_idx)。
#
# diffusers 侧 patch 点（5 处，全部「无引导时委派原实现」，零行为变化）：
#   1. MiniMaxH3PrepareLayoutStep.__call__：把引导描述符合并进
#      keyframe_anchors（dict 项，原实现只认 first/last 字符串）
#   2. MiniMaxH3PrepareLayoutStep.build_packed_sequence：推广版布局构建器
#      （多帧条件块 + 音频条件行 + 任意像素锚）
#   3. MiniMaxH3PrepareLatentsStep.__call__（t2va 链）：生成噪声后前置注入
#      引导行（fl2va 链有 condition_rows 时跳过，由 4/5 注入）
#   4. MiniMaxH3PrepareConditionLatentsStep.__call__（fl2va 链）：引导视频行
#      追加到 condition_rows（先临时减去引导行数过官方校验，注入后恢复）
#   5. MiniMaxH3FL2VAPrepareLatentsStep.__call__（fl2va 链）：引导音频行前
#      置到 audio_latents
# ---------------------------------------------------------------------------

_GUIDE_FRAME_RESCALE = 5.0 / 3.0    # 每像素帧的 rotary 时间单位
_GUIDE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)  # 17k+5 网格 ↔ latent token 映射


def _guide_align_frames(n):
    """引导帧数对齐 17k+5（>=5 向下裁；<5 退化单帧，ComfyUI 同口径）。"""
    n = int(n)
    if n < 5:
        return 1
    while n % 17 != 5:
        n -= 1
    return n


def _resize_cover(img, width, height):
    """PIL 版 aspect-preserving cover crop（ComfyUI _resize 的 center 模式）。"""
    w, h = img.size
    if (w, h) == (width, height):
        return img
    scale = max(width / w, height / h)
    nw, nh = max(width, round(w * scale)), max(height, round(h * scale))
    img = img.resize((nw, nh))
    x0, y0 = (nw - width) // 2, (nh - height) // 2
    return img.crop((x0, y0, x0 + width, y0 + height))


def _resample_linear(wav, sr, target_sr):
    """(C, N) torch 波形线性插值重采样（引导音轨 <1s，线性足够）。"""
    import torch
    if int(sr) == int(target_sr):
        return wav
    n_new = max(1, int(round(wav.shape[-1] * float(target_sr) / float(sr))))
    idx = torch.linspace(0, wav.shape[-1] - 1, n_new)
    i0 = idx.floor().long()
    frac = (idx - i0.to(idx.dtype)).to(wav.dtype)
    i1 = (i0 + 1).clamp(max=wav.shape[-1] - 1)
    return torch.lerp(wav[..., i0], wav[..., i1], frac)


from contextlib import contextmanager as _contextmanager


@_contextmanager
def _ref_canvas_override(pipe, height, width, ref_edge=0):
    """参考画布对齐目标尺寸（Viggle 训练布局；exec 2049~2057 + 2237 实锤）：
    diffusers 默认把参考图归一到发布画布（短边 2048！）——每图 VAE latent
    ~29k token，多参考时 denoise 注意力序列翻倍，24G 卡必 OOM。按目标
    尺寸覆盖三配置，退出恢复。FrozenDict 双存储（dict 项 + 实例属性），
    两处都必须绕过 frozen 检查直接写。height/width 任一缺失时不动。

    ref_edge>0：参考图短边保持该值（高清参考，用户 2026-12-09 反馈脸部
    参考被缩到 480 后身份信号缩水、采样期脸部崩坏）。max_pixels 同步放宽到
    ref_edge²——否则 1024² 脸部特写仍被 max_pixels 压缩。生成画布由调用
    kwargs 显式给定不受影响；代价是条件 vision token 增多（480→768 约
    3.6k→9.2k/4 图，denoise 序列 +25% 左右，sequential offload 可承受）"""
    import collections as _cl
    _th, _tw = int(height or 0), int(width or 0)
    if not (_th and _tw):
        yield
        return
    _se = min(_th, _tw)
    _re = int(ref_edge) if int(ref_edge) > 0 else _se
    _keys = (("canvas_short_edge", _se),
             ("canvas_max_pixels", max(_th * _tw, _re * _re)),
             ("reference_image_short_edge", _re))
    _backup = {}
    for _k, _v in _keys:
        try:
            _backup[_k] = pipe.config.get(_k)
        except Exception:
            _backup[_k] = getattr(pipe.config, _k, None)
        _cl.OrderedDict.__setitem__(pipe.config, _k, _v)
        object.__setattr__(pipe.config, _k, _v)
    try:
        yield
    finally:
        for _k, _v in _backup.items():
            if _v is None:
                continue
            _cl.OrderedDict.__setitem__(pipe.config, _k, _v)
            object.__setattr__(pipe.config, _k, _v)


def _prepare_guides(pipe, guide_video, guide_frame_idx, num_frames,
                    height, width, seed, op_name="minimax.h3.sample"):
    """引导视频（尾段画面+音轨）→ 布局描述符 + 打包条件行。

    返回 (guides, canvas_h, canvas_w)。guides 每项：
      frame_idx: 解析后的锚点像素帧（负索引已换算）
      vt/rt:     视频 latent 帧数 / 音频 latent 帧数（编码实际产出）
      video_rows: (vt*rows_per_frame, dim) fp32 cpu——已加噪 0.999 并 patchify
      audio_rows: (rt*2, C) fp32 cpu——干净（不噪）channel-major，或 None
    """
    import math

    import numpy as np
    import torch
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        patchify_video_latents)
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
        audio_latent_num_frames, video_latent_num_frames)
    from diffusers.utils.torch_utils import randn_tensor

    # —— 解码引导视频（对象 frames 形态或落盘路径）——
    vdata = guide_video
    if isinstance(vdata, dict) and vdata.get("frames"):
        frames = list(vdata["frames"])
        audio, sample_rate = vdata.get("audio"), vdata.get("sample_rate")
    elif isinstance(vdata, dict) and vdata.get("path"):
        d = _decode_video_reference(vdata["path"])
        frames, audio, sample_rate = d["frames"], d["audio"], d["sample_rate"]
    else:
        raise ValueError(f"{op_name}: guide_video 对象无 frames/path"
                         "（须为 load-video / video-trim 的输出）")
    if not frames:
        raise ValueError(f"{op_name}: guide_video 无有效帧")

    # —— 画布：显式 h/w 优先；否则跟随引导视频尺寸（续写场景 = 源视频画布，
    # 引导段本就是上一段的产物，尺寸已在 32 网格上）——
    mult = int(getattr(pipe, "canvas_multiple", 32) or 32)
    if int(height) > 0 and int(width) > 0:
        canvas_w, canvas_h = int(width), int(height)
    else:
        w0, h0 = frames[0].size
        canvas_w = max(mult, int(round(w0 / mult)) * mult)
        canvas_h = max(mult, int(round(h0 / mult)) * mult)

    # —— 帧数对齐 + 锚点解析（ComfyUI 逐字口径）——
    n = _guide_align_frames(len(frames))
    frames = [_resize_cover(f, canvas_w, canvas_h) for f in frames[:n]]
    num_frames = int(num_frames)
    resolved = int(guide_frame_idx)
    if resolved < 0:
        resolved = num_frames + resolved
    if resolved < 0 or (resolved + n > num_frames and n > 1):
        raise ValueError(
            f"{op_name}: {n} 帧的引导段锚在 frame_idx={guide_frame_idx}"
            f"（解析为 {resolved}）超出目标视频的 {num_frames} 帧")
    if n == 1 and resolved >= num_frames:
        raise ValueError(
            f"{op_name}: frame_idx {guide_frame_idx} 超出目标视频的"
            f" {num_frames} 帧")

    # —— 视频 VAE 编码（bf16 内联，与 _prepare_inpaint 同径：官方 fp32 路径
    # 峰值 ~13G 必爆；官方收尾本就 round fp16，精度口径不变）——
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    vae = pipe.vae
    pixels = torch.from_numpy(
        np.stack([np.asarray(f) for f in frames])
    ).permute(3, 0, 1, 2).unsqueeze(0).to(device)  # (1,3,T,H,W) uint8
    pixel_mean = torch.tensor(pipe.pixel_mean, device=device,
                              dtype=torch.bfloat16).view(1, -1, 1, 1, 1)
    pixel_std = torch.tensor(pipe.pixel_std, device=device,
                             dtype=torch.bfloat16).view(1, -1, 1, 1, 1)
    pixels_f = (pixels.to(torch.bfloat16).div(255.0) - pixel_mean) / pixel_std
    del pixels
    with torch.no_grad():
        posterior = vae.encode(pixels_f, return_dict=False)[0]
        latent = posterior.sample(generator=torch.Generator().manual_seed(
            int(getattr(pipe, "keyframe_encode_seed", 42))))
    del pixels_f, posterior
    latent = latent.to(torch.float16).float().cpu()
    lm = torch.as_tensor(vae.config.latents_mean, dtype=torch.float32,
                         device="cpu").view(1, -1, 1, 1, 1)
    ls = torch.as_tensor(vae.config.latents_std, dtype=torch.float32,
                         device="cpu").view(1, -1, 1, 1, 1)
    latent = (latent - lm) / ls
    if device.type == "cuda":
        torch.cuda.empty_cache()

    vt = int(latent.shape[2])
    if n >= 5:
        expect_vt = video_latent_num_frames(
            n, int(pipe.vae_frames_per_chunk), int(pipe.vae_latents_per_chunk))
        if vt != expect_vt:
            raise ValueError(
                f"{op_name}: 引导 {n} 帧编码出 {vt} 个 latent 帧，"
                f"应为 {expect_vt}（17k+5 网格）")

    # —— 加噪到 0.999 并 patchify（官方 PrepareConditionLatents 同径；
    # 噪声用请求 seed 派生的独立生成器，不动请求 RNG 流的官方抽取顺序）——
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1000)
    noise = randn_tensor(latent.shape, generator=gen, device=device,
                         dtype=torch.float32)
    aug = float(getattr(pipe, "keyframe_noise_aug", 0.999))
    noised = pipe.scheduler.scale_noise(latent.to(device), aug, noise)
    video_rows = patchify_video_latents(
        noised, tuple(pipe.patch_size)).float().cpu()
    del latent, noise, noised

    # —— 音轨编码（ref2va 编码路径逐字口径：posterior.mode() 不采样、
    # 不加噪——AUDIO_COND_TIMESTEP=1.0 完全干净；归一化后 channel-major）——
    audio_rows, rt = None, 0
    if audio is not None and getattr(pipe, "audio_vae", None) is not None:
        target_at = audio_latent_num_frames(
            num_frames, fps=float(getattr(pipe, "fps", 24) or 24))
        max_rt = math.floor(target_at - _GUIDE_FRAME_RESCALE * resolved)
        if max_rt < 1:
            raise ValueError(
                f"{op_name}: frame_idx={guide_frame_idx} 已越过目标视频"
                "音轨末尾，引导音频无处锚定")
        avec = pipe.audio_vae
        wav = audio if torch.is_tensor(audio) else torch.as_tensor(audio)
        wav = wav.float()
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        if wav.shape[0] == 1:  # 单声道 → 双声道（布局按立体声 2 声道打包）
            wav = wav.repeat(2, 1)
        elif wav.shape[0] > 2:
            wav = wav[:2]
        wav = _resample_linear(wav, int(sample_rate or 32000),
                               int(getattr(pipe, "audio_sampling_rate", 32000)
                                   or 32000))
        with torch.no_grad():
            posterior = avec.encode(wav[:, None].to(device),
                                    return_dict=False)[0]
        # 官方口径（encoders.py:722-763 逐字）：先 transpose(1,2) 成
        # (2, T, C)，再按 channel 维归一化（mean/std 是 per-channel 常数，
        # view(1,1,-1) 落在最后一维）。⚠ 顺序不能反——先归一化会把
        # (1,1,C) 广播到 T 轴上报 "size mismatch at dimension 2"
        # （2238 首轮实踩：T=38 vs C=32）。
        alat = posterior.mode().float().cpu().transpose(1, 2)  # (2, T, C)
        am = torch.as_tensor(avec.config.latents_mean,
                             dtype=torch.float32).view(1, 1, -1)
        asd = torch.as_tensor(avec.config.latents_std,
                              dtype=torch.float32).view(1, 1, -1)
        alat = (alat - am) / asd
        rt = min(int(alat.shape[1]), int(max_rt))
        alat = alat[:, :rt, :]
        audio_rows = alat.reshape(-1, alat.shape[-1])
        # (2,rt,C) → (2*rt, C) channel-major：前 rt 行声道 0，后 rt 行声道 1

    print(f"[minimax-h3] guide: {n} 帧 @{resolved}（vt={vt}）"
          f"{' + 音轨 ' + str(rt) + ' latent' if rt else ''} "
          f"画布 {canvas_w}x{canvas_h} aug={aug}", flush=True)
    return ([{"frame_idx": resolved, "vt": vt, "rt": rt,
              "video_rows": video_rows, "audio_rows": audio_rows}],
            canvas_h, canvas_w)


_GUIDE_PATCHED = False


def _ensure_guide_patches():
    """安装 Add Guide 的 5 处 diffusers patch（幂等；无引导时全部委派原实现）。

    布局数学与 ComfyUI PackedLayout 逐行对拍（minimax/model_master.py:386-470）；
    关键帧 first/last 分支保留官方 diffusers 原公式（双精度 pairwise 求和）。
    """
    global _GUIDE_PATCHED
    if _GUIDE_PATCHED:
        return
    import numpy as np
    import torch
    from diffusers.modular_pipelines.minimax_h3 import before_denoise as _bd

    LayoutStep = _bd.MiniMaxH3PrepareLayoutStep
    # ⚠ 真·原实现存根挂在 diffusers 模块命名空间（跨插件文件共享）：
    # 多版本插件同驻内存时，若各自从类方法捕获 orig，patch 会层层叠加
    # （旧版 _layout_call 挂进新版 orig 链 → 锚点翻倍/引导行前置两次）。
    # 共享存根保证重复 patch 只覆盖不叠加。首次安装的进程里存根即真原实现；
    # 重启后 diffusers 模块全新，存根重建。（exec 2238 复盘实踩）
    shared = getattr(_bd, "_flowx_guide_orig", None)
    if shared is None:
        shared = {
            "build": LayoutStep.build_packed_sequence,
            "layout_call": LayoutStep.__call__,
            "prep_call": _bd.MiniMaxH3PrepareLatentsStep.__call__,
            "cond_call": _bd.MiniMaxH3PrepareConditionLatentsStep.__call__,
            "fl2va_call": _bd.MiniMaxH3FL2VAPrepareLatentsStep.__call__,
        }
        _bd._flowx_guide_orig = shared
    orig_build = shared["build"]
    orig_layout_call = shared["layout_call"]
    _RES = _GUIDE_FRAME_RESCALE
    _FPL = _GUIDE_FRAMES_PER_LATENT

    def _build_generalized(text_token_tags, num_latent_frames, latent_height,
                           latent_width, num_audio_latents, patch_size,
                           audio_channels, audio_tag, video_tag,
                           keyframe_anchors=()):
        guides = [a["guide"] for a in keyframe_anchors
                  if isinstance(a, dict) and "guide" in a]
        if not guides:
            return orig_build(text_token_tags, num_latent_frames,
                              latent_height, latent_width, num_audio_latents,
                              patch_size, audio_channels, audio_tag,
                              video_tag, keyframe_anchors)
        base = [a for a in keyframe_anchors
                if not (isinstance(a, dict) and "guide" in a)]
        _, patch_h, patch_w = patch_size
        rows_per_frame = (latent_height // patch_h) * (latent_width // patch_w)
        num_text_tokens = text_token_tags.shape[0]
        n_cond_v = (len(base) + sum(int(g["vt"]) for g in guides)) \
            * rows_per_frame
        n_cond_a = sum(int(g["rt"]) for g in guides) * audio_channels
        num_audio_rows = num_audio_latents * audio_channels
        num_video_rows = num_latent_frames * rows_per_frame
        sequence_length = (num_text_tokens + n_cond_v + n_cond_a
                           + num_audio_rows + num_video_rows)

        # 布局：[text | 条件视频行(关键帧+引导) | 条件音频行 | 目标音频 | 目标视频]
        # 条件行在两个流里都保持「前导」约定（denoise 只写 [nc:]，
        # AfterDenoise 丢前导行——下游全通用，无需再改）。
        cond_v_start = num_text_tokens
        cond_a_start = cond_v_start + n_cond_v
        audio_start = cond_a_start + n_cond_a
        video_start = audio_start + num_audio_rows

        position_ids = torch.zeros(sequence_length, 3, dtype=torch.float64)
        position_ids[:num_text_tokens, 0] = torch.arange(
            num_text_tokens, dtype=torch.float64)
        frame_grid, width_grid = _bd._frame_position_grid(
            latent_height, latent_width, patch_h, patch_w)

        # 关键帧（first/last 单帧）：官方公式原样保留
        row = cond_v_start
        for anchor in base:
            if anchor == "first":
                anchor_time = float(num_text_tokens)
            elif anchor == "last":
                spans = np.ones(num_latent_frames, dtype=np.float64) * _RES
                for offset in range(len(_FPL)):
                    spans[offset::len(_FPL)] *= _FPL[offset]
                anchor_time = (float(num_text_tokens)
                               + float(spans.sum()) - _RES)
            else:
                raise ValueError(
                    f"keyframe anchor 须为 'first'/'last'，得到 {anchor!r}")
            rows = slice(row, row + rows_per_frame)
            position_ids[rows, 0] = anchor_time
            position_ids[rows, 1:] = frame_grid
            row += rows_per_frame

        # 引导视频块（多帧）：cond_t = text_len + (5/3)*frame_idx，
        # 块内时间 = 从 cond_t 起的 spans 前缀和（ComfyUI _video_grid 同式）
        guide_times = []
        for g in guides:
            anchor_time = float(num_text_tokens) + _RES * float(g["frame_idx"])
            guide_times.append(anchor_time)
            vt = int(g["vt"])
            n = vt * rows_per_frame
            rows = slice(row, row + n)
            tgrid = _bd._temporal_position_grid(vt, anchor_time)  # (vt,) fp64
            position_ids[rows, 0] = tgrid.repeat_interleave(rows_per_frame)
            position_ids[rows, 1:] = frame_grid.repeat(vt, 1)
            row += n

        # 引导音频块：与视频块共享同一锚点时间原点（channel-major，
        # w 钉目标宽度网格两端，ComfyUI _audio_grid 同式）
        row = cond_a_start
        for g, anchor_time in zip(guides, guide_times):
            rt = int(g["rt"])
            if rt <= 0:
                continue
            rows = slice(row, row + rt * audio_channels)
            _bd._fill_audio_positions(position_ids, rows, rt, anchor_time,
                                      width_grid, audio_channels)
            row += rt * audio_channels

        # 目标音频/视频行：官方公式原样（仅起点平移）
        audio_time = float(num_text_tokens) + torch.arange(
            num_audio_latents, dtype=torch.float64)
        position_ids[audio_start:video_start, 0] = audio_time.repeat(
            audio_channels)
        position_ids[audio_start:video_start, 2] = torch.cat(
            [torch.full((num_audio_latents,), float(width_grid[0]),
                        dtype=torch.float64),
             torch.full((num_audio_rows - num_audio_latents,),
                        float(width_grid[-1]), dtype=torch.float64)])
        video_position_ids = torch.empty(num_latent_frames, rows_per_frame, 3,
                                         dtype=torch.float64)
        video_position_ids[:, :, 0] = _bd._temporal_position_grid(
            num_latent_frames, float(num_text_tokens))[:, None]
        video_position_ids[:, :, 1:] = frame_grid[None]
        position_ids[video_start:] = video_position_ids.reshape(-1, 3)

        video_indices = torch.cat([
            torch.arange(cond_v_start, cond_a_start),
            torch.arange(video_start, sequence_length)])
        audio_indices = torch.arange(cond_a_start, video_start)
        text_indices = torch.arange(num_text_tokens)
        print(f"[minimax-h3] GUIDE-DIAG layout: seq={sequence_length} "
              f"text={num_text_tokens} n_cond_v={n_cond_v} "
              f"n_cond_a={n_cond_a} video_idx={int(video_indices.numel())} "
              f"audio_idx={int(audio_indices.numel())}", flush=True)

        token_tags = torch.empty(sequence_length, dtype=torch.long)
        token_tags[text_indices] = text_token_tags.to(torch.long)
        token_tags[audio_indices] = audio_tag
        token_tags[video_indices] = video_tag

        return (position_ids, token_tags, video_indices, audio_indices,
                text_indices, n_cond_v, n_cond_a)

    LayoutStep.build_packed_sequence = staticmethod(_build_generalized)

    def _layout_call(self, components, state):
        guides = getattr(components, "_h3_guides", None)
        if not guides:
            return orig_layout_call(self, components, state)
        bs = self.get_block_state(state)
        anchors = list(getattr(bs, "keyframe_anchors", None) or ())
        anchors += [{"guide": g} for g in guides]
        # ⚠ get_block_state 每次新建 BlockState 视图（modular_pipeline.py:585）：
        # 往视图里写属性会随视图丢弃，orig __call__ 重新 get_block_state 拿不到
        # → 必须 state.set 持久化（PipelineState.set，exec 2238 第五轮实踩）。
        # 也不能用 self.set_block_state：它校验本步 intermediate_outputs
        # （num_latent_frames 等此刻还没算出来）。
        state.set("keyframe_anchors", tuple(anchors))
        return orig_layout_call(self, components, state)

    LayoutStep.__call__ = _layout_call

    # t2va 链注入点：无 condition_rows 步骤，生成噪声后直接前置引导行
    PrepStep = _bd.MiniMaxH3PrepareLatentsStep
    orig_prep_call = shared["prep_call"]

    def _prep_call(self, components, state):
        components, state = orig_prep_call(self, components, state)
        guides = getattr(components, "_h3_guides", None)
        if not guides:
            return components, state
        bs = self.get_block_state(state)
        if getattr(bs, "condition_rows", None) is not None:
            # fl2va 链：引导视频行由 PrepareConditionLatents 注入
            return components, state
        dev = bs.latents.device
        bs.latents = torch.cat(
            [g["video_rows"].to(dev) for g in guides] + [bs.latents])
        print(f"[minimax-h3] GUIDE-DIAG prep(t2va): latents="
              f"{tuple(bs.latents.shape)} ncv="
              f"{state.get('num_condition_video_rows')}",
              flush=True)
        arows = [g["audio_rows"] for g in guides
                 if g.get("audio_rows") is not None]
        if arows:
            bs.audio_latents = torch.cat(
                [a.to(bs.audio_latents.device) for a in arows]
                + [bs.audio_latents])
        self.set_block_state(state, bs)
        return components, state

    PrepStep.__call__ = _prep_call

    # fl2va 链注入点①：引导视频行追加到 condition_rows。
    # 官方步骤末尾校验「打包行数 == 布局预留行数」——布局里引导行已计入，
    # 先临时减去让官方校验只看关键帧部分，注入后恢复完整计数。
    CondStep = _bd.MiniMaxH3PrepareConditionLatentsStep
    orig_cond_call = shared["cond_call"]

    def _cond_call(self, components, state):
        guides = getattr(components, "_h3_guides", None)
        if not guides:
            return orig_cond_call(self, components, state)
        bs = self.get_block_state(state)
        full = int(bs.num_condition_video_rows)
        gv = sum(int(g["video_rows"].shape[0]) for g in guides)
        bs.num_condition_video_rows = full - gv
        self.set_block_state(state, bs)
        components, state = orig_cond_call(self, components, state)
        bs = self.get_block_state(state)
        dev = bs.condition_rows.device
        bs.condition_rows = torch.cat(
            [bs.condition_rows]
            + [g["video_rows"].to(dev) for g in guides])
        bs.num_condition_video_rows = full
        self.set_block_state(state, bs)
        return components, state

    CondStep.__call__ = _cond_call

    # fl2va 链注入点②：引导音频行前置于 audio_latents（FL2VA 原步骤只拼
    # 视频侧 condition_rows，音频行不动——在这里补上）
    FLStep = _bd.MiniMaxH3FL2VAPrepareLatentsStep
    orig_fl_call = shared["fl2va_call"]

    def _fl_call(self, components, state):
        components, state = orig_fl_call(self, components, state)
        guides = getattr(components, "_h3_guides", None)
        if not guides:
            return components, state
        arows = [g["audio_rows"] for g in guides
                 if g.get("audio_rows") is not None]
        if not arows:
            return components, state
        bs = self.get_block_state(state)
        bs.audio_latents = torch.cat(
            [a.to(bs.audio_latents.device) for a in arows]
            + [bs.audio_latents])
        self.set_block_state(state, bs)
        return components, state

    FLStep.__call__ = _fl_call

    _GUIDE_PATCHED = True
    print("[minimax-h3] Add Guide patches 已安装（布局/注入 5 处）", flush=True)


def _sz_path(p):
    """文件/目录体积（目录递归 walk）。"""
    if os.path.isdir(p):
        return sum(os.path.getsize(os.path.join(dp, f))
                   for dp, _, fs in os.walk(p) for f in fs)
    return os.path.getsize(p)


def _arm_offload(module, device, offload, name):
    """逐层 offload hook + _execution_device sentinel 一体化挂载。

    sentinel：diffusers 靠组件的 _hf_hook.execution_device 推断执行设备
    （真机读源码确认）；没有 _hf_hook 的组件会回落 pipe.device=cpu →
    input_ids 留在 cpu 撞上已上卡的 embedding（index_select 设备冲突）。
    挂 sentinel 指明 cuda；无 pre_forward 属性，encoders.py 的手动 hook
    触发安全跳过。
    """
    if device.type != "cuda":
        return module
    if offload == "sequential":
        module = _sequential_offload(module, device, name)

    class _ExecDeviceSentinel:
        execution_device = "cuda"
    module._hf_hook = _ExecDeviceSentinel()
    return module


def register(registry):
    def _cond_apply(pipe, cond, references, image, last_image, height, width,
                    op_name="minimax.h3.gen"):
        """cond 校验 + 应用（预编码 / Viggle 冻结文本），返回 (prompt, restore_fn)。

        cond 是 h3-text-encode 的唯一产物——gen/sample 自身不再带编码路径
        （职责拆分：编码=encode，采样=gen/sample，解码=gen/decode）。
        restore_fn 必须在 finally 里调用（恢复 text_encoder 与冻结类补丁，
        异常也不能残留——否则后续执行会拿上一轮的 embeds 当条件）。
        """
        import collections as _cl

        import torch

        if cond is None:
            raise ValueError(
                f"{op_name}: cond 必填（接 h3-text-encode 的 cond 输出；"
                "编码职责已从本算子移除）")
        if not isinstance(cond, dict) or cond.get("kind") != "h3":
            raise ValueError(
                f"{op_name}: cond 不是 h3 编码产物"
                "（须来自 minimax.h3.encode）")
        cmode = cond.get("mode")
        if cmode == "ref2va" and not references:
            raise ValueError(
                f"{op_name}: cond 是 ref2va 编码，本次未给 references")
        if cmode == "fl2va" and image is None and last_image is None:
            raise ValueError(
                f"{op_name}: cond 是 fl2va 编码，本次未给 image/last_image")
        for _k, _gv in (("height", height), ("width", width)):
            _cv, _gv = int(cond.get(_k) or 0), int(_gv or 0)
            if _cv and _gv and _cv != _gv:
                raise ValueError(
                    f"{op_name}: cond 的 {_k}={_cv} 与本次 {_k}={_gv} 不一致"
                    "（keyframe 的 vision token 数会变，条件失效）")
        prompt = cond.get("prompt") or ""
        if not prompt:
            raise ValueError(f"{op_name}: cond 缺 prompt 原文")
        _ensure_exec_device_robust()
        restore_te = pipe.text_encoder
        restore_frozen = None
        if cond.get("frozen"):
            # **冻结文本（Viggle-Animate，2026-11-24）**：ref2va 文本
            # 编码块会把参考像素过 Qwen3-VL 视觉编码器拼进呈现（124 帧
            # 视频参考直接 OOM，且与 Viggle finetune 训练分布不符——
            # 训练时参考只以 VAE latent 行进入 transformer，文本侧是
            # 固定 362 token）。类级补丁绕过整个块：prompt_embeds/tags
            # 直接用冻结文件。参考的 VAE 编码在独立的
            # Ref2VAReferenceEncoderStep 照常运行。
            from diffusers.modular_pipelines.minimax_h3.encoders import (
                MiniMaxH3Ref2VATextEncoderStep)
            _fz_emb = cond["prompt_embeds"]
            _fz_tag = cond.get("text_token_tags")
            _orig_step_call = MiniMaxH3Ref2VATextEncoderStep.__call__

            def _frozen_step_call(self, components, state,
                                  _e=_fz_emb, _t=_fz_tag):
                bs = self.get_block_state(state)
                # 与正常路径同口径：embeds 搬到执行设备 + conditioner
                # dtype（exec 2046 的 mat1 cpu/cuda 冲突教训）
                _dev = getattr(components, "_execution_device", "cpu")
                _dt = components.text_encoder.dtype
                bs.prompt_embeds = _e.to(device=_dev, dtype=_dt)
                bs.text_token_tags = (
                    _t if _t is not None else
                    torch.ones(_e.shape[-2], dtype=torch.long))
                self.set_block_state(state, bs)
                return components, state

            MiniMaxH3Ref2VATextEncoderStep.__call__ = _frozen_step_call
            # 参考 VAE 编码的官方 fp32 路径在长视频参考下必 OOM
            # （exec 2049：124 帧驱动视频 encode_vae_condition 峰值
            # ~13G+）。换 bf16 变体——与 inpaint 的 exec 1953 同款
            # 修复：官方收尾本就 round fp16，数值口径不变。
            from diffusers.modular_pipelines.minimax_h3 import (
                encoders as _h3_enc_mod)
            _orig_evc = _h3_enc_mod.encode_vae_condition

            def _evc_bf16(vae, pixels, pixel_mean, pixel_std,
                          encode_seed=42):
                latents_mean = torch.tensor(
                    vae.config.latents_mean).view(1, -1, 1, 1, 1)
                latents_std = torch.tensor(
                    vae.config.latents_std).view(1, -1, 1, 1, 1)
                pixel_mean = torch.tensor(
                    pixel_mean, device=pixels.device).view(1, -1, 1, 1, 1)
                pixel_std = torch.tensor(
                    pixel_std, device=pixels.device).view(1, -1, 1, 1, 1)
                pixels = ((pixels.to(torch.bfloat16).div(255.0)
                           - pixel_mean.to(torch.bfloat16))
                          / pixel_std.to(torch.bfloat16))
                print(f"[minimax-h3] ref encode 输入 "
                      f"{tuple(pixels.shape)} {pixels.dtype}，编码前 "
                      f"alloc={torch.cuda.memory_allocated() / 2**30:.2f}G "
                      f"reserved={torch.cuda.memory_reserved() / 2**30:.2f}G",
                      flush=True)
                with torch.no_grad():
                    # exec 2056 实锤：缺 no_grad 时逐 chunk 中间激活
                    # 被梯度图挂住累积 → 15G 平台 → 尾 chunk OOM
                    posterior = vae.encode(pixels, return_dict=False)[0]
                    latents = posterior.sample(
                        generator=torch.Generator().manual_seed(
                            encode_seed))
                latents = latents.to(torch.float16).float().cpu()
                return (latents - latents_mean) / latents_std

            _h3_enc_mod.encode_vae_condition = _evc_bf16
            # 参考编码步外包 empty_cache（exec 2054 实锤：pipe 内
            # 参考编码撞上碎片化 reserved 池，23.3G OOM——inpaint 的
            # 同款编码在 empty_cache 后 6.5G 基线可过）
            from diffusers.modular_pipelines.minimax_h3.encoders import (
                MiniMaxH3Ref2VAReferenceEncoderStep)
            _orig_refenc_call = (
                MiniMaxH3Ref2VAReferenceEncoderStep.__call__)

            def _refenc_call_cached(self, components, state):
                torch.cuda.empty_cache()
                try:
                    return _orig_refenc_call(self, components, state)
                finally:
                    torch.cuda.empty_cache()

            MiniMaxH3Ref2VAReferenceEncoderStep.__call__ = (
                _refenc_call_cached)
            # **画布口径对齐 Viggle 训练布局**（exec 2049~2057 连串
            # OOM 的总根因）：diffusers setup 把参考视频归一到**发布
            # 画布**（短边 768 / max_pixels 768×1344；图 2048 短边），
            # 768×1344×124 帧的 VAE encode 在 24G 卡结构性必爆。
            # Viggle（ComfyUI）训练时参考嵌在**目标画布短边**上——
            # 按目标尺寸覆盖三配置，显存与训练分布双赢。
            _th, _tw = int(height or 0), int(width or 0)
            _cfg_backup = {}
            if _th and _tw:
                _se = min(_th, _tw)
                for _ck, _cv in (
                        ("canvas_short_edge", _se),
                        ("canvas_max_pixels", _th * _tw),
                        ("reference_image_short_edge", _se)):
                    try:
                        _cfg_backup[_ck] = pipe.config.get(_ck)
                    except Exception:
                        _cfg_backup[_ck] = getattr(pipe.config, _ck, None)
                    # FrozenDict 双重存储（dict 项 + 实例属性），
                    # setup 走的是属性访问——两处都必须直接绕过
                    # __setitem__/__setattr__ 的 frozen 检查写
                    _cl.OrderedDict.__setitem__(pipe.config, _ck, _cv)
                    object.__setattr__(pipe.config, _ck, _cv)
                print(f"[minimax-h3] 参考画布对齐目标：短边 {_se} "
                      f"max_pixels {_th * _tw}（Viggle 布局）", flush=True)

            def _restore_frozen():
                try:
                    from diffusers.modular_pipelines.minimax_h3.encoders \
                        import MiniMaxH3Ref2VATextEncoderStep
                    MiniMaxH3Ref2VATextEncoderStep.__call__ = _orig_step_call
                    from diffusers.modular_pipelines.minimax_h3 import (
                        encoders as _h3_enc_mod2)
                    _h3_enc_mod2.encode_vae_condition = _orig_evc
                    MiniMaxH3Ref2VAReferenceEncoderStep.__call__ = (
                        _orig_refenc_call)
                    for _ck, _cv in _cfg_backup.items():
                        if _cv is None:
                            continue
                        _cl.OrderedDict.__setitem__(pipe.config, _ck, _cv)
                        object.__setattr__(pipe.config, _ck, _cv)
                except Exception:
                    pass

            restore_frozen = _restore_frozen
            print(f"[minimax-h3] {op_name} 用冻结文本 cond（tokens="
                  f"{cond.get('num_text_tokens')}，TE/呈现全跳过，"
                  f"参考 VAE 编码 bf16）", flush=True)
        else:
            pipe.text_encoder = _PrecomputedTextEncoder(
                cond["prompt_embeds"])
            print(f"[minimax-h3] {op_name} 用预编码 cond（{cmode} "
                  f"tokens={cond.get('num_text_tokens')}）", flush=True)

        def _restore():
            # 预编码 cond 的临时 text_encoder 必须恢复（异常也不能残留，
            # 否则后续执行会拿上一轮的 embeds 当条件）
            pipe.text_encoder = restore_te
            if restore_frozen is not None:
                restore_frozen()

        return prompt, _restore

    def _gen_execute(pipe, prompt, image, last_image, num_frames, seed, steps,
                     references, height, width, inpaint_video, inpaint_mask,
                     inpaint_soft, inpaint_lock, inpaint_aug, inpaint_native,
                     inpaint_init, mask_schedule, window_start, window_end,
                     mask_threshold, mask_smooth, mask_feather,
                     sampler, eta, out_keys, op_name="minimax.h3.gen",
                     guide_video=None, guide_frame_idx=0,
                     inpaint_mode="mix", img2img_audio=1,
                     inpaint_latent=None, ref_short_edge=0,
                     img2img_upscale=0.0, img2img_upscale_tier=2,
                     control_video=None, fun_control=None,
                     fun_strength=1.0, fun_start=0.0, fun_end=1.0,
                     preview_every=0):
        """采样公共体（gen/sample 共享）：ref 校验 → inpaint 准备 → 帧数对齐
        → pipe 执行（er_sde / inpaint hook）→ 返回 (out, seed, aligned)。"""
        import random

        import torch
        from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
            align_num_frames)

        # ref2va：references JSON 列表 [{'type':'image|video|audio','id':'<对象id>'}]
        # —— 与 image/last_image 互斥（官方 Auto blocks 的分流优先级是
        # references > keyframes > 纯文本）
        refs = _build_references(references) if references else None
        if refs and (image is not None or last_image is not None):
            raise ValueError(
                f"{op_name}: references 与 image/last_image 互斥"
                "（ref2va 与 fl2va 是两个 checkpoint 分区）")
        if refs and getattr(pipe, "transformer_ref", None) is None:
            raise ValueError(
                f"{op_name}: 当前模型不是 ref2va 装配"
                "（load 时 transformer 需选 *_ref2va_* 权重）")

        # 局部编辑（人物替换）：源视频 latent + SAM 遮罩 → denoise 每步
        # 遮罩外拉回源轨迹（Relay denoise-mask 语义）。尺寸/帧数必须与
        # 生成参数一致（hook 首次调用时校验行数）。
        # 只给 inpaint_video 不给遮罩 = **全帧二次采样（V2V）**：遮罩
        # 按全白处理，配合 inpaint_soft + mask_schedule=const 控制重绘
        # 强度——无裁切/贴回接缝，治 FaceFix 裁片方案的边界闪动。
        inpaint_ctx = None
        _img2img_mode = str(inpaint_mode or "mix").lower() == "img2img"
        if inpaint_latent is not None:
            # LATENT 直连模式：必须 img2img，且忽略 inpaint_video
            if not _img2img_mode:
                raise ValueError(
                    f"{op_name}: inpaint_latent 需配合 inpaint_mode=img2img"
                    "（latent 直连走真重采样通路）")
            if inpaint_video is not None:
                print(f"[minimax-h3] {op_name}: inpaint_latent 优先，"
                      "忽略 inpaint_video", flush=True)
                inpaint_video = None
        if inpaint_video is not None and not _img2img_mode:
            # **mmgp 默认设备污染（2026-11-21 三连崩根因实锤）**：
            # Kontext 的 mmgp profile 结束时 torch.set_default_device(
            # 'cuda')（offload.py:3920，故意保留）→ 进程内后续所有
            # torch.tensor(list)（无 device 参数）产出 cuda tensor——
            # 官方 encode_vae_condition 的 latents_mean 因此变 cuda，
            # 与 .cpu() 的 latents 相减报 "two devices"（1950/1952/1954
            # 三连）。H3 自己的 tensor 创建全带显式 device，恢复 cpu 安全。
            torch.set_default_device("cpu")
            # **官方 encode_vae_condition 同款坑（exec 1953 完整栈实锤）**：
            # diffusers 在某些加载路径把 vae.config.latents_mean/std 物化
            # 成 cuda buffer（VAE 常驻 cuda），官方 `torch.tensor(config.
            # latents_mean)` 保留 cuda → 与 .cpu() 后的 latents 相减报
            # "two devices cuda:0 and cpu"。钉回 list（幂等）。
            def _to_float_list(_v, _name):
                if isinstance(_v, torch.Tensor):
                    return _v.detach().cpu().tolist(), "tensor"
                if isinstance(_v, (list, tuple)):
                    out, dirty = [], False
                    for _x in _v:
                        if isinstance(_x, torch.Tensor):
                            out.append(float(_x.detach().cpu()))
                            dirty = True
                        else:
                            out.append(float(_x))
                    if dirty:
                        return out, "list-of-tensor"
                return _v, None
            for _attr in ("latents_mean", "latents_std"):
                _v = getattr(pipe.vae.config, _attr, None)
                _nv, _kind = _to_float_list(_v, _attr)
                if _kind:
                    setattr(pipe.vae.config, _attr, _nv)
                    print(f"[minimax-h3] vae.config.{_attr} 钉回 float list"
                          f"（原为 {_kind}）", flush=True)
                else:
                    print(f"[minimax-h3] vae.config.{_attr} 类型 "
                          f"{type(_v).__name__}（无需修）", flush=True)
            inpaint_ctx = _prepare_inpaint(
                pipe, inpaint_video, inpaint_mask,
                soft_alpha=inpaint_soft, lock_ratio=inpaint_lock,
                num_steps=int(steps), cond_aug=inpaint_aug,
                mask_schedule=mask_schedule, window_start=window_start,
                window_end=window_end, mask_threshold=mask_threshold,
                mask_smooth=mask_smooth, mask_feather=mask_feather,
                native=inpaint_native, init_strength=inpaint_init)

        # ── 真 img2img（V2V 重采样正解，2026-12-08）──
        # 旧 V2V 走 inpaint hook「每步掺源」= 分布外输入 → 结构崩塌。
        # img2img 改为：起点 latent = scale_noise(src, t_start, noise)，
        # schedule 截断到 t>=t_start，全程自由去噪（不挂 hook）。
        img2img_ctx = None
        if _img2img_mode and (inpaint_video is not None or inpaint_latent is not None):
            if inpaint_mask is not None:
                raise ValueError(
                    f"{op_name}: inpaint_mode=img2img 不接受 inpaint_mask"
                    "（img2img 是全帧重采样；局部编辑请用 inpaint_mode=mix）")
            torch.set_default_device("cpu")
            img2img_ctx = _prepare_img2img(
                pipe, inpaint_latent if inpaint_latent is not None else inpaint_video,
                num_frames=num_frames,
                height=height, width=width,
                want_audio=bool(int(img2img_audio)))
            # 画布未显式给定时跟随源视频（否则官方默认画布与源尺寸不符，
            # 行数校验会直接报错）
            if int(height) <= 0 and int(width) <= 0:
                height = img2img_ctx["canvas_h"]
                width = img2img_ctx["canvas_w"]
            from diffusers.modular_pipelines.minimax_h3.before_denoise import (
                patchify_video_latents as _patchify_v)
            _dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            src5d = img2img_ctx["src5d"]
            import gc as _gc2
            _gc2.collect()
            torch.cuda.empty_cache()
            up_s = float(img2img_upscale or 0)
            if up_s > 1.0:
                # latent 神经放大（LBH-123 2D）：单 job 内完成「一采 latent →
                # 放大 → 二采」，零对象传递（独立 Upscale 节点的输出对象在同
                # 执行内 404 的绕行，exec 2272）。画布须调用方显式给大图。
                _sh = int(height) / (src5d.shape[3] * 16) if int(height) > 0 else up_s
                _sw = int(width) / (src5d.shape[4] * 16) if int(width) > 0 else up_s
                t0u = __import__("time").time()
                src5d = _h3_upscaler_apply_norm(src5d, _sh, _sw,
                                                tier=int(img2img_upscale_tier or 2))
                print(f"[minimax-h3] img2img: latent 放大 "
                      f"{src5d.shape[3]}x{src5d.shape[4]} -> {src5d.shape[3] if False else round(src5d.shape[3])} latent"
                      f"（{_sh:.2f}x/{_sw:.2f}x tier={img2img_upscale_tier}）"
                      f" {__import__('time').time()-t0u:.1f}s", flush=True)
            img2img_ctx["src5d"] = src5d
            img2img_ctx["src_packed"] = _patchify_v(
                src5d.to(_dev), img2img_ctx["patch_size"])
            if _dev.type == "cuda":
                torch.cuda.empty_cache()

        # ── Fun ControlNet（深度/结构控制，v1 纯控制视频路径）──
        # 与 inpaint 互斥（控制分支的 mask/source 拼接是 inpaint 专用，
        # v1 只实现纯控制视频——inpaint 与控制叠加是后续阶段）；与
        # guide_video 同理。画布必须与控制视频一致（prepare 时校验行数）。
        fun_ctx = None
        if fun_control is not None:
            if control_video is None:
                raise ValueError(
                    f"{op_name}: fun_control 需配合 control_video 接线")
            if inpaint_ctx is not None or guide_video is not None:
                raise ValueError(
                    f"{op_name}: fun_control 与 inpaint/guide 暂不支持叠加（v1）")
            if float(fun_strength) <= 0:
                print(f"[minimax-h3] fun_strength={fun_strength} 跳过控制网", flush=True)
            else:
                torch.set_default_device("cpu")
                info = fun_control.get("info", {})
                _fc_patch = _FunControlPatch(
                    fun_control["model"], info,
                    strength=float(fun_strength))
                fun_ctx = {
                    "control_video": control_video,
                    "fun_control": fun_control,
                    "strength": float(fun_strength),
                    "start": float(fun_start),
                    "end": float(fun_end),
                    "pipe": pipe,
                    "_patch": _fc_patch,
                    "height": int(height or 0),
                    "width": int(width or 0),
                    "num_frames": int(num_frames),
                }

        seed = seed if seed >= 0 else random.randint(0, 2**32 - 1)
        gen = torch.Generator(device="cpu").manual_seed(seed)

        # 帧数对齐（17n+5，视频 VAE 的 chunk 契约；5~15 秒 = 125~365 帧）
        aligned = align_num_frames(int(num_frames), 17, 5)
        if aligned != num_frames:
            print(f"[minimax-h3] num_frames {num_frames} -> {aligned}"
                  "（17n+5 对齐）", flush=True)
        secs = aligned / H3_FPS
        if not (pipe.min_duration - 1e-6 <= secs <=
                pipe.max_duration + 1e-6):
            raise ValueError(
                f"{op_name}: 时长 {secs:.1f}s 超出 H3 范围 "
                f"[{pipe.min_duration:g}, {pipe.max_duration:g}] 秒")

        kwargs = {"prompt": prompt, "num_frames": aligned,
                  "num_inference_steps": int(steps), "generator": gen}
        if refs:
            kwargs["references"] = refs
        if image is not None:
            kwargs["image"] = image
        if last_image is not None:
            kwargs["last_image"] = last_image
        # 画布自定义（0=官方默认 16:9 768p；须 32 的倍数，总量 ≤ 768×1344）
        if int(height) > 0:
            kwargs["height"] = int(height)
        if int(width) > 0:
            kwargs["width"] = int(width)

        # Add Guide（长视频续写）：上一段尾 22 帧画面+音轨锚定到本段开头。
        # 与 references 互斥（ref2va 链布局是另一套，v1 不支持）；与 inpaint
        # 暂不支持叠加（v1 单变量纪律——inpaint hook 的行偏移逻辑与引导
        # 条件行的组合未验证）。
        guides = None
        if guide_video is not None:
            if refs:
                raise ValueError(
                    f"{op_name}: guide_video 与 references 互斥"
                    "（ref2va 链无引导布局）")
            if inpaint_ctx is not None:
                raise ValueError(
                    f"{op_name}: guide_video 与 inpaint 暂不支持叠加（v1）")
            _ensure_guide_patches()
            # 同 inpaint 的 mmgp 默认设备污染防御（encode 路径会建张量）
            torch.set_default_device("cpu")
            try:
                guides, g_h, g_w = _prepare_guides(
                    pipe, guide_video, guide_frame_idx, aligned,
                    height, width, seed, op_name)
            except Exception:
                import traceback as _tb
                print(f"[minimax-h3] {op_name} 引导准备异常完整栈："
                      + chr(10) + _tb.format_exc(), flush=True)
                raise
            pipe._h3_guides = guides
            # 画布未显式给定时跟随引导视频尺寸（续写场景 = 源视频画布）；
            # 显式给定时引导已被 resize 到该画布（_prepare_guides 内）
            if not (int(height) > 0 and int(width) > 0):
                kwargs["height"], kwargs["width"] = g_h, g_w

        job = execution.current()
        total_pg = int(steps) + 2  # 细粒度：prepare / encode 完成 / denoise 步
        if job is not None:
            job.set_progress(0, total_pg)

        if execution.check_cancelled is not None:
            execution.check_cancelled()
        # er_sde（ComfyUI 官方人物替换配方的采样器）：把视频 scheduler
        # 的 step 换成 ancestral 版本（末步自动退化为 Euler）。
        sampler = str(sampler or "euler").lower()
        anc = None
        if sampler in ("er_sde", "ancestral", "euler_ancestral"):
            anc = _install_ancestral_step(pipe, eta=float(eta))
            print(f"[minimax-h3] sampler=er_sde eta={float(eta):g}（视频路，"
                  f"音频保持确定性）", flush=True)
        _phook = None
        try:
            if job is not None:
                job.set_progress(1, total_pg)  # 准备完成：进入 pipe 内部 encode
                _phook = _H3ProgressHook(
                    total_pg, base=1,
                    preview_every=int(preview_every or 0)).install()
            if img2img_ctx is not None:
                _restore_ts = _install_img2img_truncate(
                    pipe, img2img_ctx, float(inpaint_soft), num_steps=int(steps))
                try:
                    out = pipe(output=out_keys, **kwargs)
                finally:
                    _restore_ts()
            elif inpaint_ctx is not None:
                hook = _InpaintHook(inpaint_ctx).install()
                try:
                    out = pipe(output=out_keys, **kwargs)
                finally:
                    hook.restore()
            elif fun_ctx is not None:
                fhook = _FunControlHook(fun_ctx).install(pipe)
                try:
                    out = pipe(output=out_keys, **kwargs)
                finally:
                    fhook.restore()
            else:
                out = pipe(output=out_keys, **kwargs)
        except Exception:
            import traceback as _tb
            print(f"[minimax-h3] {op_name} 异常完整栈：" + chr(10)
                  + _tb.format_exc(), flush=True)
            raise
        finally:
            if _phook is not None:
                _phook.restore()  # 外层先装后卸（内层 hook 已在各自 finally 恢复）
            if anc is not None:
                anc[0].step = anc[1]  # 恢复确定性 scheduler.step
            if guides is not None:
                pipe._h3_guides = None  # 引导 stash 用完即清（异常也不残留）
        if execution.check_cancelled is not None:
            execution.check_cancelled()
        return out, seed, aligned


    import os as _os

    registry = _VersionedRegistry(registry, OP_VERSION)

    @registry.register(
        "h3.lora_load",
        inputs={"model": "MODEL", "lora": "STRING", "lora_scale": "FLOAT"},
        outputs={"lora_config": "STRING"},
        description="H3 LoRA 统一入口（配置校验 + 归一化，独立节点版）。"
                    "lora 支持逗号分隔多挂，每项可带 @强度："
                    "'minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors@1.0,"
                    "h3_character_swap_v1.5.safetensors@1.0'。输出配置串接到"
                    " minimax-h3-transformer-load 的 lora 参数（直接填，"
                    "真正的合并发生在 TrLoad 装配时）。akatz character-swap "
                    "官方配方：Ref2VA INT8 base + swap_v1.5@1.0 + "
                    "fl2v_turbo_8step@1.0，8 步 CFG1。")
    def _op_lora_load(model=None, lora="", lora_scale=1.0):
        items = []
        for raw in str(lora or "").split(","):
            raw = raw.strip()
            if not raw:
                continue
            # 语法：name@strength（H3 惯例 @；也兼容 :strength）
            path, _, st = raw.rpartition("@")
            if not path or "@" not in raw:
                path, st = raw, ""
            if not st:
                path, _, st2 = raw.rpartition(":")
                if path and "." in st2:
                    try:
                        st = str(float(st2))
                    except ValueError:
                        path, st = raw, ""
                else:
                    path, st = raw, ""
            try:
                sc = float(st) if st else float(lora_scale)
            except ValueError:
                path, sc = raw, float(lora_scale)
            p = path if _os.path.isabs(path) else _os.path.join(
                H3_DIR, "loras", path.strip())
            if not _os.path.isfile(p):
                raise FileNotFoundError(f"h3.lora_load: LoRA 不存在: {p}")
            items.append(f"{_os.path.basename(p)}@{sc:g}")
        cfg = ",".join(items)
        print(f"[h3.lora_load] {len(items)} 项 -> {cfg[:200]}", flush=True)
        return {"lora_config": cfg}

    @registry.register(
        "h3.lora_apply",
        inputs={"transformer": "TRANSFORMER", "lora": "STRING",
                "lora_scale": "FLOAT"},
        outputs={"transformer": "TRANSFORMER"},
        description="H3 LoRA 真·挂载（独立节点）：对已加载的 transformer 组件"
                    "原地挂 LoRA 旁路。安全性：add_lora 走 register_buffer，"
                    "随模块被 offload hook 整体搬运，offload 武装后挂载也安全。"
                    "幂等：同一组件重复挂同名@同强度自动跳过（防节点重跑叠加"
                    "导致效果翻倍）。接法：TrLoad -> lora_apply -> Pipe。"
                    "注意：合并不可逆——要换不同 LoRA 组合，需先驱逐组件"
                    "（/model/unload 或重启服务）再重跑 TrLoad。")
    def _op_lora_apply(transformer, lora="", lora_scale=1.0):
        m = transformer["model"]
        applied = getattr(m, "_flowx_loras_applied", None)
        if applied is None:
            applied = set()
            m._flowx_loras_applied = applied
        todo = []
        for item in str(lora or "").split(","):
            item = item.strip()
            if not item:
                continue
            name, _, s = item.partition("@")
            scale = float(s) if s else float(lora_scale)
            sig = f"{_os.path.basename(name.strip())}@{scale:g}"
            if sig in applied:
                print(f"[h3.lora_apply] 跳过（已挂载）: {sig}", flush=True)
                continue
            todo.append((item, sig))
        for item, sig in todo:
            _attach_loras(m, item, float(lora_scale))
            applied.add(sig)
        print(f"[h3.lora_apply] 新挂 {len(todo)} 项，组件累计 {len(applied)} 项",
              flush=True)
        return {"transformer": transformer}



    # ============ 拆分装配算子（SD 风：组件各自加载/设置，pipe 组装）============
    # 缓存键带组件前缀（minimax-h3:tr:/te:/vae:/pipe:），与一体版
    # minimax-h3:<...> 互不冲突。组件常驻 model_manager LRU（跨执行复用：
    # 换 VAE 不重装 32GB transformer）。pipe est=0——组件已各自记账，不重复计。

    @registry.register(
        "minimax.h3.transformer_load",
        inputs={"transformer": "STRING", "dtype": "STRING",
                "offload": "STRING"},
        outputs={"transformer": "TRANSFORMER"},
        description="H3 transformer 组件加载（int8 反量化 + 逐层 offload + "
                    "sentinel）。文件名含 ref2va 自动标记参考分区。"
                    "LoRA 挂载走独立节点 h3.lora_apply（TrLoad 之后、Pipe 之前）")
    def _op_tr_load(transformer="minimax_h3_fl2va_int8_convrot.safetensors",
                    dtype="bf16", offload="sequential"):
        import torch

        key = f"minimax-h3:tr:{transformer}|{dtype}|{offload}"
        models = _models()
        if key in models._pipes:
            return {"transformer": models.get(key)}
        tr_path = _require_file(
            os.path.join(H3_DIR, "diffusion_models", transformer), "transformer")
        t0 = time.time()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        m = _build_transformer(tr_path, dtype)
        m = _arm_offload(m, device, offload, "transformer")
        est = _sz_path(tr_path)
        print(f"[minimax-h3] transformer ready {time.time()-t0:.1f}s "
              f"({'ref2va' if 'ref2va' in transformer else 'fl2va/t2va'})",
              flush=True)
        return {"transformer": _register(
            key, {"model": m, "is_ref": "ref2va" in transformer},
            est, "MiniMaxH3Transformer3DModel", offload_mode=offload)}

    @registry.register(
        "minimax.h3.fun_control_load",
        inputs={"controlnet": "STRING", "dtype": "STRING",
                "offload": "STRING"},
        outputs={"fun_control": "CONTROL_NET"},
        description="H3 Fun ControlNet-Union 加载（pruned int8 convrot，"
                    "curve-form，与 pruned 底座同族）。支持 Depth/Canny/Pose/"
                    "HED/MLSD/Scribble/Layout/Gray 共 8 种控制视频；2.0 版控制"
                    "注入层从 5 层翻倍到 10 层（[0,5,10,...,45]），空间贴合度"
                    "优于 1.0。offload=sequential 逐层 offload（~4.2GB int8 "
                    "常驻 CPU，注入层逐块上卡）。")
    def _op_fun_control_load(
            controlnet="minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors",
            dtype="bf16", offload="sequential"):
        import torch

        key = f"minimax-h3:fun:{controlnet}|{dtype}|{offload}"
        models = _models()
        if key in models._pipes:
            return {"fun_control": models.get(key)}
        path = _require_file(
            os.path.join(H3_DIR, "model_patches", controlnet), "fun controlnet")
        t0 = time.time()
        m, info = _build_fun_controlnet(path)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        m = _arm_offload(m, device, offload, "fun_controlnet")
        est = _sz_path(path)
        print(f"[minimax-h3] fun controlnet ready（{len(info['injection_layers'])}"
              f" 层注入，curve={info['curve']}） {time.time()-t0:.1f}s", flush=True)
        return {"fun_control": _register(
            key, {"model": m, "info": info}, est, "MiniMaxH3FunControlNet",
            offload_mode=offload)}

    @registry.register(
        "minimax.h3.fun_control_apply",
        inputs={"model": "MODEL", "fun_control": "CONTROL_NET",
                "control_video": "VIDEO", "strength": "FLOAT",
                "start_percent": "FLOAT", "end_percent": "FLOAT"},
        outputs={"model": "MODEL"},
        description="H3 Fun ControlNet 应用：把控制网绑定到 MODEL（零拷贝——"
                    "model 是 pipe 句柄，patch 在 gen 执行时按 sigma 窗激活）。"
                    "strength=1.0 满强度；start/end_percent 是 sigma 窗口"
                    "（ComfyUI 语义：控制只在 σ∈[end,start] 步注入，深度视频"
                    "纹理被压制时调低 end 让控制在中后期退出）。control_video"
                    "必须与生成帧数/画布严格一致（17n+5 帧、同 H×W）。")
    def _op_fun_control_apply(model, fun_control, control_video,
                              strength=1.0, start_percent=0.0,
                              end_percent=1.0):
        if float(strength) <= 0:
            return {"model": model}
        info = fun_control.get("info", {})
        if not info:
            raise ValueError(
                "minimax.h3.fun_control_apply: fun_control 缺 info"
                "（须来自 minimax.h3.fun_control_load）")
        # 绑定是惰性的：pipe 对象不变，把绑定信息挂到 pipe 属性上，
        # gen/sample 读取它时现编 patch（避免在 apply 时重复编码控制视频——
        # gen 会再编码一次。这里只校验格式，实际编码延后到采样首步）。
        bind = {"fun_control": fun_control,
                "control_video": control_video,
                "strength": float(strength),
                "start_percent": float(start_percent),
                "end_percent": float(end_percent)}
        model._h3_fun_bind = bind
        print(f"[minimax-h3] fun control 已绑定（strength={strength} "
              f"sigma=[{end_percent},{start_percent}] layers={info['injection_layers']}）",
              flush=True)
        return {"model": model}

    @registry.register(
        "minimax.h3.te_load",
        inputs={"text_encoder": "STRING", "dtype": "STRING",
                "offload": "STRING", "te_proj": "STRING",
                "te_proj_base": "STRING", "te_proj_quant": "STRING",
                "te_proj_tap": "INT"},
        outputs={"text_encoder": "TEXT_ENCODER"},
        description="H3 文本塔组件加载：默认 Qwen3VL-32B int8（+逐层 offload）。"
                    "te_proj 非空则改用**投影 TE**（Qwen3-VL-4B + ClipProj 投影"
                    "矩阵冒充 32B）：磁盘/内存 27GB→3.6GB，代价是 prompt 细部"
                    "指定会丢（发布方 cos_test 0.81，视频锐度实测 −2%）。"
                    "投影 TE 是**原理性近似**，不能用同 seed 逐字节一致验证")
    def _op_te_load(text_encoder="qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                    dtype="bf16", offload="sequential", te_proj="",
                    te_proj_base="Qwen/Qwen3-VL-4B-Instruct",
                    te_proj_quant="bnb-4bit", te_proj_tap=0):
        import torch

        te_proj = (te_proj or "").strip()
        if te_proj:
            key = (f"minimax-h3:te-proj:{te_proj}|{te_proj_base}"
                   f"|{te_proj_quant}|{te_proj_tap}")
            models = _models()
            if key in models._pipes:
                return {"text_encoder": models.get(key)}
            proj_path = _resolve_proj(te_proj)
            base = _resolve_base(te_proj_base)
            t0 = time.time()
            m = _build_projected_te(proj_path, base, te_proj_quant, te_proj_tap)
            tok, proc = _build_tokenizer_processor()
            est = _sz_path(proj_path) + _sz_path(base)
            print(f"[minimax-h3] text encoder（投影）ready {time.time()-t0:.1f}s",
                  flush=True)
            return {"text_encoder": _register(
                key, {"model": m, "tokenizer": tok, "processor": proc,
                      "is_proj": True, "proj_tap": int(te_proj_tap or 0)},
                est, "Qwen3VLProjectedTextEncoder", offload_mode="none")}

        key = f"minimax-h3:te:{text_encoder}|{dtype}|{offload}"
        models = _models()
        if key in models._pipes:
            return {"text_encoder": models.get(key)}
        te_path = _require_file(
            os.path.join(H3_DIR, "text_encoders", text_encoder), "text_encoder")
        t0 = time.time()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        m = _build_text_encoder(te_path, dtype)
        tok, proc = _build_tokenizer_processor()
        m = _arm_offload(m, device, offload, "text_encoder")
        est = _sz_path(te_path)
        print(f"[minimax-h3] text encoder ready {time.time()-t0:.1f}s",
              flush=True)
        return {"text_encoder": _register(
            key, {"model": m, "tokenizer": tok, "processor": proc,
                  "is_proj": False},
            est, "Qwen3VLTextEncoder", offload_mode=offload)}

    @registry.register(
        "minimax.h3.vae_load",
        inputs={"video_vae": "STRING", "audio_vae": "STRING",
                "dtype": "STRING", "device": "STRING"},
        outputs={"vae": "VAE"},
        description="H3 双 VAE 组件加载（video diffusers 目录优先 + audio 官方权"
                    "重）。device=cuda 上卡常驻（decode 快一个量级）；cpu 省显存")
    def _op_vae_load(video_vae="vae-diffusers",
                     audio_vae="minimax_h3_audio_vae_official.safetensors",
                     dtype="bf16", device="cuda"):
        import torch

        key = f"minimax-h3:vae:{video_vae}|{audio_vae}|{dtype}|{device}"
        models = _models()
        if key in models._pipes:
            return {"vae": models.get(key)}
        vae_path = os.path.join(H3_DIR, video_vae)
        if not os.path.isdir(vae_path):
            vae_path = _require_file(
                os.path.join(H3_DIR, "vae", video_vae), "video_vae")
        avae_path = _require_file(
            os.path.join(H3_DIR, "vae", audio_vae), "audio_vae")
        t0 = time.time()
        dev = torch.device(
            "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        v = _build_video_vae(vae_path, dtype)
        a = _build_audio_vae(avae_path, dtype)
        if dev.type == "cuda":
            v = v.to(dev)
            a = a.to(dev)
        est = _sz_path(vae_path) + _sz_path(avae_path)
        print(f"[minimax-h3] VAE ready {time.time()-t0:.1f}s ({dev})",
              flush=True)
        return {"vae": _register(key, {"video": v, "audio": a}, est, "H3VAEs")}

    @registry.register(
        "minimax.h3.pipe",
        inputs={"transformer": "TRANSFORMER", "text_encoder": "TEXT_ENCODER",
                "vae": "VAE", "shift_video": "FLOAT", "shift_audio": "FLOAT"},
        outputs={"model": "MODEL"},
        description="H3 管道组装（register_components + 双 scheduler）。"
                    "shift_video/audio 默认官方 12.0/3.0——shift 控动态范围")
    def _op_pipe(transformer, text_encoder, vae,
                 shift_video=12.0, shift_audio=3.0):
        from diffusers import MiniMaxH3ModularPipeline

        is_ref = bool(transformer.get("is_ref"))
        pipe = MiniMaxH3ModularPipeline()
        sched, asched = _build_schedulers(
            shift_video=float(shift_video), shift_audio=float(shift_audio))
        pipe.register_components(
            text_encoder=text_encoder["model"],
            vae=vae["video"],
            audio_vae=vae["audio"],
            tokenizer=text_encoder["tokenizer"],
            processor=text_encoder["processor"],
            scheduler=sched,
            audio_scheduler=asched,
            **({"transformer_ref": transformer["model"]} if is_ref
               else {"transformer": transformer["model"]}),
        )
        key = (f"minimax-h3:pipe:{id(transformer['model']):x}|"
               f"{id(text_encoder['model']):x}|{id(vae['video']):x}|"
               f"{shift_video}|{shift_audio}")
        print(f"[minimax-h3] pipe assembled ({'ref2va' if is_ref else 'fl2va'} "
              f"shift={shift_video}/{shift_audio})", flush=True)
        # est=0：组件已各自记账
        return {"model": _register(key, pipe, 0, "MiniMaxH3ModularPipeline")}

    # ==================== 文本编码（独立算子：prompt → COND） ====================
    # 与 SD 的 sd.clip.encode 对齐：把编码从 gen 里拆出来，供
    # ①同一 prompt 多次生成复用编码 ②接 cond 类算子 ③投影 TE 走同一条路。
    # 实现上**复用 diffusers 的 block**（before_encode + text_encoder），
    # 不自己复刻 token/vision 拼接 —— fl2va 的 `<Picture i>: ` 标签、ref2va
    # 的 references 归一化都在那里，复刻必然随 diffusers 版本漂移。

    @registry.register(
        "minimax.h3.encode",
        inputs={"model": "MODEL", "prompt": "STRING",
                "image": "IMAGE", "last_image": "IMAGE",
                "references": "STRING", "height": "INT", "width": "INT",
                "text_cond_file": "STRING", "num_frames": "INT"},
        outputs={"cond": "COND", "image": "IMAGE", "last_image": "IMAGE"},
        description="H3 文本编码（prompt → COND）：按 image/last_image/references "
                    "自动分派 t2va / fl2va / ref2va 三种呈现方式，输出 "
                    "prompt_embeds + text_token_tags。image/last_image 原样透传"
                    "（gen 还要用它们做 latent 编码）——画布上一条线进、两条线出。"
                    "同一 prompt 多次生成可复用同一 cond，省掉重复编码。"
                    "开投影 TE 后本算子产出近似条件（不能逐字节验证）")
    def _op_encode(model, prompt="", image=None, last_image=None,
                   references="", height=0, width=0, text_cond_file="",
                   num_frames=0, ref_short_edge=0):
        from diffusers.modular_pipelines import PipelineState

        if text_cond_file:
            # **Viggle-Animate 冻结文本条件**（2026-11-24）：
            # fixed_embed_fwd_anyframe.safetensors = 训练时固定 prompt 经
            # Qwen3-VL 预编码的 362 token。Viggle finetune 全程用它替代
            # 文本编码器——参考不经 VLM 呈现，只以 VAE latent 行进入
            # transformer（与 finetune 的训练分布一致；ComfyUI 插件
            # ViggleTextCondLoader 同款）。给了它就不再跑 before_encode +
            # text_encoder，TE 完全不参与。
            from safetensors import safe_open
            path = text_cond_file
            if not os.path.isabs(path):
                path = os.path.join(H3_DIR, path)
            if not os.path.isfile(path):
                raise ValueError(
                    f"minimax.h3.encode: text_cond_file 不存在: {path}")
            with safe_open(path, framework="pt", device="cpu") as f:
                embeds = f.get_tensor("prompt_embeds")
                tags = f.get_tensor("text_token_tags")
            if embeds is None or tags is None:
                raise ValueError(
                    "minimax.h3.encode: text_cond_file 缺 prompt_embeds / "
                    "text_token_tags 张量")
            cond = {"kind": "h3", "mode": "ref2va", "frozen": True,
                    "prompt": prompt or "<viggle frozen text>",
                    "prompt_embeds": embeds,
                    "text_token_tags": tags,
                    "num_text_tokens": int(embeds.shape[-2]),
                    "height": int(height or 0), "width": int(width or 0)}
            print(f"[minimax-h3] encode VIGGLE 冻结文本 "
                  f"tokens={cond['num_text_tokens']}（TE 未参与）", flush=True)
            return {"cond": cond, "image": image, "last_image": last_image}

        _ensure_exec_device_robust()
        pipe = model
        if not prompt:
            raise ValueError(
                "minimax.h3.encode: prompt 必填（H3 是强文本引导模型）")
        refs = _build_references(references) if references else None
        if refs and (image is not None or last_image is not None):
            raise ValueError(
                "minimax.h3.encode: references 与 image/last_image 互斥"
                "（ref2va 与 fl2va 是两个 checkpoint 分区）")
        if refs and getattr(pipe, "transformer_ref", None) is None:
            raise ValueError(
                "minimax.h3.encode: 当前模型不是 ref2va 装配"
                "（load 时 transformer 需选 *_ref2va_* 权重）")
        mode = "ref2va" if refs else (
            "fl2va" if (image is not None or last_image is not None) else "t2va")

        state = PipelineState()
        state.set("prompt", prompt)
        if int(num_frames) > 0:
            # 视频参考的 ref2va 计划需要生成帧数（17n+5 对齐与参考归一化）
            state.set("num_frames", int(num_frames))
        if image is not None:
            state.set("image", image)
        if last_image is not None:
            state.set("last_image", last_image)
        if refs:
            state.set("references", refs)
        if int(height) > 0:
            state.set("height", int(height))
        if int(width) > 0:
            state.set("width", int(width))

        t0 = time.time()
        blocks = pipe.blocks.sub_blocks
        # **bf16 参考编码补丁（2026-12-07，主 ref2va 路径同款修复）**：
        # before_encode 里的参考 VAE 编码走官方 encode_vae_condition
        # （强制 fp32，单参考峰值 ~13G）——2 参考勉强活、7 参考（视频+
        # 6 图）在 24G 卡必 OOM（exec 2237 S04Encode 三连实锤）。Viggle
        # 分支（见 _op_sample frozen 段）同款修复：bf16 + no_grad +
        # 步外 empty_cache；官方收尾本就 round fp16，数值口径不变。
        from diffusers.modular_pipelines.minimax_h3 import (
            encoders as _h3_enc_mod)
        _orig_evc = _h3_enc_mod.encode_vae_condition

        def _evc_bf16(vae, pixels, pixel_mean, pixel_std,
                      encode_seed=42):
            latents_mean = torch.tensor(
                vae.config.latents_mean).view(1, -1, 1, 1, 1)
            latents_std = torch.tensor(
                vae.config.latents_std).view(1, -1, 1, 1, 1)
            pixel_mean = torch.tensor(
                pixel_mean, device=pixels.device).view(1, -1, 1, 1, 1)
            pixel_std = torch.tensor(
                pixel_std, device=pixels.device).view(1, -1, 1, 1, 1)
            pixels = ((pixels.to(torch.bfloat16).div(255.0)
                       - pixel_mean.to(torch.bfloat16))
                      / pixel_std.to(torch.bfloat16))
            with torch.no_grad():
                posterior = vae.encode(pixels, return_dict=False)[0]
                latents = posterior.sample(
                    generator=torch.Generator().manual_seed(encode_seed))
            latents = latents.to(torch.float16).float().cpu()
            return (latents - latents_mean) / latents_std

        from diffusers.modular_pipelines.minimax_h3.encoders import (
            MiniMaxH3Ref2VAReferenceEncoderStep)
        _orig_refenc_call = MiniMaxH3Ref2VAReferenceEncoderStep.__call__

        def _refenc_call_cached(self, components, state):
            torch.cuda.empty_cache()
            try:
                return _orig_refenc_call(self, components, state)
            finally:
                torch.cuda.empty_cache()

        if refs:
            _h3_enc_mod.encode_vae_condition = _evc_bf16
            MiniMaxH3Ref2VAReferenceEncoderStep.__call__ = (
                _refenc_call_cached)
        try:
            # 参考画布对齐目标（默认 2048 短边 → 多参考显存炸弹，
            # 见 _ref_canvas_override docstring）
            with _ref_canvas_override(pipe, height, width,
                                      ref_edge=int(ref_short_edge or 0)):
                for name in ("before_encode", "text_encoder"):
                    blk = blocks[name]
                    _, state = blk(pipe, state)
        finally:
            if refs:
                _h3_enc_mod.encode_vae_condition = _orig_evc
                MiniMaxH3Ref2VAReferenceEncoderStep.__call__ = (
                    _orig_refenc_call)
        embeds = state.get("prompt_embeds")
        if embeds is None:
            raise ValueError("minimax.h3.encode: 编码未产出 prompt_embeds")
        tags = state.get("text_token_tags")
        cond = {"kind": "h3", "mode": mode, "prompt": prompt,
                "prompt_embeds": embeds.detach().to("cpu"),
                "text_token_tags": (tags.detach().to("cpu")
                                    if tags is not None else None),
                "num_text_tokens": int(embeds.shape[-2]),
                "height": int(height or 0), "width": int(width or 0)}
        print(f"[minimax-h3] encode {mode} tokens={cond['num_text_tokens']} "
              f"{time.time()-t0:.1f}s", flush=True)
        # image/last_image 透传：gen 还要用它们做 keyframe latent 编码
        return {"cond": cond, "image": image, "last_image": last_image}


    @registry.register(
        "minimax.h3.sample",
        inputs={"model": "MODEL", "cond": "COND",
                "image": "IMAGE", "last_image": "IMAGE",
                "references": "STRING",
                "guide_video": "VIDEO", "guide_frame_idx": "INT",
                "inpaint_video": "VIDEO", "inpaint_mask": "VIDEO",
                "inpaint_soft": "FLOAT", "inpaint_lock": "FLOAT",
                "inpaint_aug": "FLOAT", "inpaint_native": "INT",
                "inpaint_init": "FLOAT",
                "mask_schedule": "STRING",
                "window_start": "FLOAT", "window_end": "FLOAT",
                "mask_threshold": "FLOAT", "mask_smooth": "INT",
                "mask_feather": "INT",
                "inpaint_mode": "STRING", "img2img_audio": "INT",
                "inpaint_latent": "LATENT",
                "img2img_upscale": "FLOAT", "img2img_upscale_tier": "INT",
                "control_video": "VIDEO",
                "num_frames": "INT", "seed": "INT", "steps": "INT",
                "height": "INT", "width": "INT",
                "sampler": "STRING", "eta": "FLOAT",
                "preview_every": "INT"},
        outputs={"latent": "LATENT", "seed": "INT"},
        description="MiniMax-H3 采样（gen 的拆分段）：编码条件 → 去噪循环 → "
                    "音视频联合 LATENT（不解码）。**cond 必填**（接 "
                    "h3-text-encode）。输出 latent 接 minimax.h3.decode；"
                    "复用同一 cond 多次采样时省掉重复编码与重复解码路径。"
                    "fl2va/t2va/ref2va/inpaint 全部支持（参数与 gen 同口径）。"
                    "分钟级任务，请经 POST /jobs 异步执行。"
                    "guide_video（Add Guide，长视频续写）：把上一段尾 22 帧画面"
                    "+0.917s 音轨锚定到本段 frame_idx（默认 0=开头），运动惯性"
                    "与音轨语义连续，拼接时裁掉本段前 22 帧即可（ComfyUI "
                    "MiniMaxH3AddGuide 移植；与 references/inpaint 互斥）"
                    "inpaint_mode=img2img：真 img2img 重采样（V2V 正解）——"
                    "起点 latent=scale_noise(源, t_start, 噪声) + schedule 截断，"
                    "全程自由去噪不掺源（旧 mix 每步掺源会导致结构崩塌）。"
                    "此时 inpaint_soft = 保留强度（0=全新生成 / 1=不重绘）；"
                    "img2img_audio=1 让音频走同一 t 起点（保留原音效）。"
                    "inpaint_latent（LATENT 直连，社区二采实践）：一采 Sample.latent 直接接入，"
                    "跳过 VAE decode/encode 往返（省 ~100s 且零往返损失）；优先级高于 inpaint_video。")
    def _op_sample(model, cond=None, image=None, last_image=None,
                   num_frames=125,
                   seed=-1, steps=4, preview_every=0, references="",
                   height=0, width=0, guide_video=None, guide_frame_idx=0,
                   inpaint_video=None, inpaint_mask=None,
                   inpaint_soft=1.0, inpaint_lock=0.0, inpaint_aug=0.999,
                   inpaint_native=0, inpaint_init=1.0,
                   mask_schedule="linear", window_start=0.0, window_end=1.0,
                   mask_threshold=0.5, mask_smooth=3, mask_feather=0,
                   inpaint_mode="mix", img2img_audio=1,
                   inpaint_latent=None, ref_short_edge=0,
                   img2img_upscale=0.0, img2img_upscale_tier=2,
                   sampler="euler", eta=1.0, control_video=None):
        pipe = model
        # Fun ControlNet 绑定（fun_control_apply 挂的 pipe 属性）
        _fun_bind = getattr(pipe, "_h3_fun_bind", None)
        _fun_control = None
        _fun_strength = 1.0
        _fun_start = 0.0
        _fun_end = 1.0
        if _fun_bind is not None:
            _fun_control = _fun_bind["fun_control"]
            _fun_strength = _fun_bind["strength"]
            _fun_start = _fun_bind["start_percent"]
            _fun_end = _fun_bind["end_percent"]
            if control_video is None:
                control_video = _fun_bind["control_video"]
        prompt, restore = _cond_apply(pipe, cond, references, image,
                                      last_image, height, width,
                                      op_name="minimax.h3.sample")
        t0 = time.time()
        # 编码期残留的 reserved 池先清掉（exec 2237 S04Sample OOM：编码后
        # 22G allocated，denoise 起步即爆——inpaint 入口同款防线）
        torch.cuda.empty_cache()
        try:
            # 参考画布对齐目标（多参考时默认 2048 短边是显存炸弹）
            with _ref_canvas_override(pipe, height, width,
                                      ref_edge=int(ref_short_edge or 0)):
                out, seed, aligned = _gen_execute(
                    pipe, prompt, image, last_image, num_frames, seed, steps,
                    references, height, width, inpaint_video, inpaint_mask,
                    inpaint_soft, inpaint_lock, inpaint_aug, inpaint_native,
                    inpaint_init, mask_schedule, window_start, window_end,
                    mask_threshold, mask_smooth, mask_feather, sampler, eta,
                    out_keys=["latents", "audio_latents"],
                    op_name="minimax.h3.sample",
                    guide_video=guide_video, guide_frame_idx=guide_frame_idx,
                    inpaint_mode=inpaint_mode, img2img_audio=img2img_audio,
                    inpaint_latent=inpaint_latent,
                    ref_short_edge=ref_short_edge,
                    img2img_upscale=img2img_upscale,
                    img2img_upscale_tier=img2img_upscale_tier,
                    control_video=control_video,
                    fun_control=_fun_control,
                    fun_strength=_fun_strength,
                    fun_start=_fun_start, fun_end=_fun_end,
                    preview_every=preview_every)
        finally:
            restore()

        lat = out["latents"].detach().cpu()
        alat = out["audio_latents"].detach().cpu()
        job = execution.current()
        if job is not None:
            job.set_progress(int(steps) + 2, int(steps) + 2)
        latent_obj = {
            "kind": "h3_latent",
            "latents": lat,
            "audio_latents": alat,
            "fps": H3_FPS,
            "seed": seed,
            "height": int(height or 0),
            "width": int(width or 0),
            "num_frames": aligned,
        }
        print(f"[minimax-h3] sample done in {time.time()-t0:.1f}s "
              f"latents={tuple(lat.shape)} audio_latents={tuple(alat.shape)} "
              f"seed={seed}", flush=True)
        return {"latent": latent_obj, "seed": seed}

    @registry.register(
        "minimax.h3.decode",
        inputs={"model": "MODEL", "latent": "LATENT", "silent": "INT"},
        outputs={"video": "VIDEO", "seed": "INT"},
        description="MiniMax-H3 解码（gen 的拆分段）：音视频联合 LATENT → VIDEO"
                    "（双 VAE 解码 + ImageNet 反归一化 + 32kHz 立体声，"
                    "落盘自动 mux 进 mp4）。逐行复刻官方 "
                    "MiniMaxH3VideoDecodeStep / AudioDecodeStep 的数学口径。"
                    "silent=1 静音模式：跳过 audio_vae 解码，输出无音轨纯视频 mp4。"
                    "model 用于取 vae/audio_vae 组件（pipe 已在模型池常驻，"
                    "复用不重载）")
    def _op_decode(model, latent, silent=0):
        import torch

        pipe = model
        if not isinstance(latent, dict) or "latents" not in latent:
            raise ValueError(
                "minimax.h3.decode: latent 不是 h3 采样产物"
                "（须来自 minimax.h3.sample）")
        device = getattr(pipe, "_execution_device", None)
        if device is None:
            device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu")
        t0 = time.time()
        silent = bool(int(silent or 0))
        job = execution.current()

        def _prog(cur_i, tot_i):
            """decode 阶段进度 + 进度卡片（与 sample 同款画布反馈）。"""
            if job is None:
                return
            job.set_progress(cur_i, tot_i)
            try:
                preview.recorder_for(job.id, 1).push_pil(
                    preview.progress_card(cur_i, tot_i),
                    cur_i / max(1, tot_i))
            except Exception as e:
                print(f"[minimax-h3] decode 进度卡片失败（忽略）: {e}",
                      flush=True)

        _prog(0, 2)

        # 视频解码（= MiniMaxH3VideoDecodeStep 逐行口径）：
        # 反归一化 → vae.decode → ImageNet 反归一化 → postprocess
        lat = latent["latents"].to(device)
        vm = torch.tensor(pipe.vae.config.latents_mean,
                          device=device).view(1, -1, 1, 1, 1)
        vs = torch.tensor(pipe.vae.config.latents_std,
                          device=device).view(1, -1, 1, 1, 1)
        with torch.no_grad():
            video = pipe.vae.decode(lat * vs + vm, return_dict=False)[0]
            pm = torch.tensor(pipe.pixel_mean, device=device).view(1, -1, 1, 1, 1)
            ps = torch.tensor(pipe.pixel_std, device=device).view(1, -1, 1, 1, 1)
            video = (video.float() * ps + pm).clamp(0, 1)
            frames_b = pipe.video_processor.postprocess_video(
                video, output_type="pil")
            _prog(1, 2)
            # 音频解码（= MiniMaxH3AudioDecodeStep 逐行口径）：
            # 反归一化 → audio_vae.decode → (2,1,N) permute
            # silent=1 跳过（tela audio=none 同款语义：不写音轨，
            # video 对象不带 audio/sample_rate → 服务端 encode_mp4 产出无声 mp4）
            audio = None
            if not silent:
                alat = latent["audio_latents"].to(device)
                am = torch.tensor(pipe.audio_vae.config.latents_mean,
                                  device=device).view(1, -1, 1)
                as_ = torch.tensor(pipe.audio_vae.config.latents_std,
                                   device=device).view(1, -1, 1)
                audio = pipe.audio_vae.decode(
                    alat * as_ + am,
                    return_dict=False)[0].float().permute(1, 0, 2)

        sr = int(getattr(pipe, "audio_sampling_rate", 32000) or 32000)
        frames = frames_b[0] if isinstance(frames_b, (list, tuple)) and \
            frames_b and isinstance(frames_b[0], (list, tuple)) else frames_b
        _prog(2, 2)
        video_obj = {"frames": list(frames), "fps": H3_FPS}
        if audio is not None:
            video_obj["audio"] = audio
            video_obj["sample_rate"] = sr
        print(f"[minimax-h3] decode done in {time.time()-t0:.1f}s "
              f"frames={len(video_obj['frames'])} "
              f"{'silent' if silent else f'sr={sr}'}", flush=True)
        return {"video": video_obj,
                "seed": int(latent.get("seed") or -1)}

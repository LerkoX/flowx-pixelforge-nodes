"""MOSS-Image 算子族：OpenMOSS 5B 单流 DiT（T2I + i2i + Edit LoRA）。

模型事实（对拍 OpenMOSS-Team/MOSS-Image-SFT 官方 diffusers 仓库）：
- transformer: MOSSImageTransformer（42 层 dim3072 heads24，latent_channels=128，
  text_dim=4096，bf16 ≈10GB）。类定义来自模型仓库自带的
  `pipeline_moss_image.py`（diffusers custom pipeline，Apache-2.0）——
  本族运行时从模型目录加载该文件，并给 MOSSImageTransformer 打上
  参考图条件（edit）补丁。
- text_encoder: Qwen3.5-9B（transformers AutoModel，bf16 ≈16.8GB）+ Qwen2Tokenizer。
- vae: AutoencoderKLFlux2（config latent_channels=32，patch_size 2×2；
  transformer 的 128 通道 latent ↔ VAE 32 通道 latent 是 2×2 unshuffle +
  BatchNorm 逆标准化：decode 端见官方 pipeline；encode 端见 _encode_latent
  （公式取自 moss-image-gateway 实证，真机做 VAE 往返验证））。
- scheduler: MOSSImageScheduler（FlowMatchEuler，shift=5，V2 nearest-grid）。
- 采样默认：50 步 / CFG 3.0 / 负分支 skip 第 22 层（uncond_skip_layers=22）/
  分辨率 16 的倍数 / 初始噪声 fp32（官方 pipeline 口径）。
- 权重布局（MOSS_DIR，默认 /models/moss-image；优先共享盘软链）：
    <model>/                 官方 Diffusers 仓库（MOSS-Image-SFT）
        pipeline_moss_image.py  transformer/  text_encoder/  tokenizer/
        vae/  scheduler/  model_index.json
    loras/<file>.safetensors  LoRA（MOSS-Image-Edit：moss-edit-lora 格式，
        rank64/alpha64，键 layers.N.proj.{q,k,v,o,ffn_down,ffn_up_gate}.lora_{A,B}）

三种任务：
- T2I：官方 pipeline（自然语言 / tag / JSON Layout prompt）。
- i2i：VAE encode 输入图 → clean latent → SDEdit x_t=(1-σ)x0+σ·noise →
  scheduler 尾部切片（同 moss-image-gateway _prepare_img2img）。
- edit：MOSS-Image-Edit LoRA（merge 进基础权重）+ 参考图条件，按 ComfyUI 官方
  `index_timestep_zero_text_start` 契约（f5f 实证）：
    · 参考图 latent 作为额外 tokens 拼在序列尾部（t=0 modulation）
    · RoPE 4 轴：参考 i 在 r=i+1、f=0、h/w 居中（主序列 image f=text_len）
    · 逐层参考 tokens 的 KV 预计算缓存（q_norm/k_norm+rope 后），每步 attention
      时 concat 到 k/v
    · MOSS-Image-Edit 格式**不喂图给 VLM**（只编码编辑指令文本）
    · 权重：Comfy-Org/MOSS-Image loras/moss_image_edit_lora_rank_64_bf16.safetensors

显存/内存（3080Ti 12GB + 32GB RAM 目标）：transformer bf16 ≈10GB、TE bf16
≈16.8GB → 两者 sequential 逐层 offload（comfy_quant._sequential_offload），
VAE fp32 250MB 常驻上卡。
"""

import json
import os
import random
import time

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


OP_VERSION = "41e071f62a8d"
OP_FAMILY = "moss_image"  # 必须等于本文件 stem（gate J 校验）

MOSS_DIR = os.environ.get("MOSS_IMAGE_DIR", "/models/moss-image")
DEFAULT_MODEL = "MOSS-Image-SFT"

_CUSTOM_MOD_CACHE = {}
_REF_PATCHED = {}


class _VersionedRegistry:
    """包装注册表：族内注册名一律带上版本后缀。"""

    def __init__(self, inner, version):
        self._inner = inner
        self._version = version

    def register(self, name, inputs, outputs, description=""):
        return self._inner.register(f"{name}@{self._version}", inputs, outputs,
                                    description)


# ---------------------------------------------------------------------------
# 公共 helper（与 qwen_image.py 同款语义，保持各族一致）
# ---------------------------------------------------------------------------

def _models():
    from app.main import models
    return models


def _register(key, obj, est_bytes, arch, offload_mode="none",
              vram_bytes=None):
    """注册常驻对象（走 model_manager.register_external 统一口径）。

    est_bytes 是权重体积，不是显存需求：sequential offload 时权重在 CPU、
    显存峰值只是「最大单层 + 激活」。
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
        raise ValueError(f"moss_image: 缺 {what}（{path}）")
    return path


def _size(p):
    if not p:
        return 0
    if os.path.isdir(p):
        return sum(os.path.getsize(os.path.join(dp, f))
                   for dp, _, fs in os.walk(p) for f in fs)
    return os.path.getsize(p) if os.path.isfile(p) else 0


def _model_root(model):
    if not model:
        model = DEFAULT_MODEL
    if os.path.isabs(model):
        return model
    return os.path.join(MOSS_DIR, model)


def _resolve_model_path(root, subdir, name):
    """解析组件路径：空=root/subdir；绝对路径直接用；相对名依次试
    root/subdir/name、MOSS_DIR/subdir/name、root/name。"""
    if not name:
        return os.path.join(root, subdir)
    if os.path.isabs(name):
        return name
    for cand in (os.path.join(root, subdir, name),
                 os.path.join(MOSS_DIR, subdir, name),
                 os.path.join(root, name)):
        if os.path.exists(cand):
            return cand
    return os.path.join(root, subdir, name)


def _resolve_lora(root, name):
    if os.path.isabs(name):
        return name
    for cand in (os.path.join(MOSS_DIR, "loras", name),
                 os.path.join(root, "loras", name),
                 os.path.join(MOSS_DIR, name),
                 os.path.join(root, name)):
        if os.path.exists(cand):
            return cand
    return os.path.join(MOSS_DIR, "loras", name)


def _dtype(dtype, default="bf16"):
    import torch
    d = (dtype or default).lower()
    if d in ("bf16", "bfloat16", "auto"):
        return torch.bfloat16
    if d in ("fp16", "float16", "half"):
        return torch.float16
    if d in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"moss_image: dtype 须为 bf16/fp16/fp32，得 {dtype}")


def _offload(module, device, offload, name):
    """sequential / cuda / none + _execution_device sentinel（同 qwen_image）。"""
    if device.type != "cuda":
        return module
    mode = str(offload or "sequential").lower()
    if mode in ("cuda", "full"):
        try:
            module.to(device)
            print(f"[moss-image] {name} 全量上卡（offload=cuda）", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[moss-image] {name} 全量上卡失败({type(e).__name__}) → "
                  f"退回 sequential", flush=True)
            module = _sequential_offload(module, device, name)
        return module
    if mode != "sequential":
        return module  # none：不挂假 sentinel
    module = _sequential_offload(module, device, name)

    class _ExecDeviceSentinel:
        execution_device = "cuda"
    module._hf_hook = _ExecDeviceSentinel()
    return module


# ---------------------------------------------------------------------------
# 自定义 pipeline 加载 + 参考图条件补丁（MOSSImageTransformer）
# ---------------------------------------------------------------------------

def _install_ref_support(mod):
    """给模型仓库 p里自带的 MOSSImageTransformer 打参考图条件补丁（幂等）。

    参考 ComfyUI 官方 comfy/ldm/moss_image/model.py 的
    index_timestep_zero_text_start 契约（MOSS-Image-Edit LoRA 训练格式）。
    """
    if id(mod) in _REF_PATCHED:
        return
    import torch
    import torch.nn.functional as F

    _rotate = mod._rotate
    _situ = mod._situ

    def _attn(q, k, v, rope, heads, extra_kv=None):
        shape = (*q.shape[:2], heads, q.shape[-1] // heads)
        q4 = _rotate(q.reshape(shape), rope).transpose(1, 2)
        k4 = _rotate(k.reshape(shape), rope).transpose(1, 2)
        v4 = v.reshape(shape).transpose(1, 2)
        if extra_kv is not None:
            k4 = torch.cat((k4, extra_kv[0].to(k4.dtype)), dim=2)
            v4 = torch.cat((v4, extra_kv[1].to(v4.dtype)), dim=2)
        return F.scaled_dot_product_attention(
            q4.to(v4.dtype), k4.to(v4.dtype), v4).transpose(1, 2).flatten(2)

    def _block(layer, x, rope, modulation, extra_kv=None, kv_out=None):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = \
            modulation.unbind(1)
        y = layer.norm1(x) * (1 + scale_a[:, None]) + shift_a[:, None]
        dtype = layer.proj["q"].weight.dtype
        y = y.to(dtype)
        q = layer.q_norm(layer.proj["q"](y).unflatten(
            -1, (layer.heads, -1))).flatten(2)
        k = layer.k_norm(layer.proj["k"](y).unflatten(
            -1, (layer.heads, -1))).flatten(2)
        v = layer.proj["v"](y)
        if kv_out is not None:
            shape = (*k.shape[:2], layer.heads, k.shape[-1] // layer.heads)
            kv_out[0].copy_(_rotate(k.reshape(shape), rope).transpose(1, 2))
            kv_out[1].copy_(v.reshape(shape).transpose(1, 2))
        x = x + layer.proj["o"](
            _attn(q, k, v, rope, layer.heads, extra_kv)) * gate_a[:, None]
        y = layer.norm2(x) * (1 + scale_f[:, None]) + shift_f[:, None]
        hidden, gate = layer.proj["ffn_up_gate"](y.to(dtype)).chunk(2, -1)
        return x + layer.proj["ffn_down"](_situ(hidden, gate)) * gate_f[:, None]

    def _time_embed(self, times):
        half = self.config.freq_dim // 2
        freq = 10000 ** (-torch.arange(
            half, device=times.device, dtype=torch.float64) / half)
        phase = times.double()[:, None] * freq
        embedding = torch.cat((phase.cos(), phase.sin()), -1).float()
        return self.time_embedding(
            embedding.to(self.time_embedding[0].weight.dtype)).float()

    def _ref_coords(shapes, device):
        parts = []
        for i, (h, w) in enumerate(shapes):
            ys = (torch.arange(h, device=device, dtype=torch.float32)
                  - (h - 1) / 2).repeat_interleave(w)
            xs = (torch.arange(w, device=device, dtype=torch.float32)
                  - (w - 1) / 2).repeat(h)
            c = torch.zeros(h * w, 4, device=device, dtype=torch.float32)
            c[:, 0] = i + 1
            c[:, 1] = 0.0
            c[:, 2] = ys
            c[:, 3] = xs
            parts.append(c)
        if not parts:
            return torch.zeros(0, 4, device=device, dtype=torch.float32)
        return torch.cat(parts, 0)

    def _rope_from_coords(rope, coords, device):
        # 参考图保持训练频率（base），不参与 Scale-RoPE（Comfy 同款）
        bands = rope._default_bands(device)
        phase = coords.to(device=device).unsqueeze(-1) * bands
        return torch.cat((phase.sin(), phase.cos()), -2).flatten(
            -2).unsqueeze(0)

    def _forward(self, hidden_states, timestep, encoder_hidden_states,
                 encoder_attention_mask=None, return_dict=True,
                 skip_layers=None, ref_kv=None):
        skip_layers = mod._validate_skip_layers(skip_layers, len(self.layers))
        if hidden_states.ndim != 4 or \
                hidden_states.shape[1] != self.config.latent_channels:
            raise ValueError(
                'hidden_states must be [B, latent_channels, H, W].')
        batch, _, height, width = hidden_states.shape
        if encoder_hidden_states.ndim != 3 or \
                encoder_hidden_states.shape[0] != batch:
            raise ValueError(
                'encoder_hidden_states must be [B, S, text_dim].')
        mask = encoder_attention_mask
        if mask is None:
            mask = torch.ones(encoder_hidden_states.shape[:2],
                              dtype=torch.bool,
                              device=hidden_states.device)
        if mask.shape != encoder_hidden_states.shape[:2] or \
                not torch.all((mask == 0) | (mask == 1)):
            raise ValueError(
                'encoder_attention_mask must be a binary [B, S] mask.')
        times = torch.as_tensor(timestep, device=hidden_states.device,
                                dtype=torch.float32).reshape(-1).expand(batch)
        time = _time_embed(self, times)
        mod_t = self.shared_block_modulation(
            time.to(self.shared_block_modulation.weight.dtype)).view(
                batch, 6, -1)
        head = self.video_head_modulation(
            time.to(self.video_head_modulation.weight.dtype)).view(
                batch, 2, -1)
        outputs = []
        for index in range(batch):
            context = encoder_hidden_states[
                index:index + 1, mask[index].bool()]
            if context.shape[1] == 0:
                raise ValueError(
                    'Each sample needs at least one valid text token.')
            video = hidden_states[index:index + 1].flatten(2).transpose(1, 2)
            video = self.video_embedder(
                video.to(self.video_embedder.weight.dtype).contiguous())
            rope = self.rope(height, width, context.shape[1],
                             hidden_states.device).to(video.dtype)
            text = self.text_embedder(context, rope[:, height * width:])
            x = torch.cat((video, text), 1)
            for layer_index, layer in enumerate(self.layers):
                if layer_index in skip_layers:
                    continue
                ek = None
                if ref_kv is not None:
                    rk, rv = ref_kv[layer_index]
                    if rk.shape[0] > 1:
                        ek = (rk[index:index + 1], rv[index:index + 1])
                    else:
                        ek = (rk, rv)
                x = _block(layer, x, rope, mod_t[index:index + 1],
                           extra_kv=ek)
            x = self.final_norm_video(
                x[:, :height * width].to(
                    self.final_norm_video.weight.dtype))
            x = x * (1 + head[index:index + 1, 1, None]) + \
                head[index:index + 1, 0, None]
            x = self.final_linear_video(
                x.to(self.final_linear_video.weight.dtype))
            outputs.append(x.transpose(1, 2).reshape(
                1, -1, height, width))
        sample = torch.cat(outputs)
        if return_dict:
            return mod.Transformer2DModelOutput(sample=sample)
        return (sample,)

    def precompute_ref_kv(self, ref_latents):
        """参考图 latent 列表 [B,128,h,w] → 每层 (k,v) [B,heads,N_ref,dh]。

        t=0 modulation；RoPE r=i+1、f=0、h/w 居中；参考 tokens 只 attend
        自身（每层 kv 缓存），主序列每步 attention 时 concat 进来。
        """
        if not ref_latents:
            return None
        B = max(r.shape[0] for r in ref_latents)
        device = ref_latents[0].device
        refs = [r if r.shape[0] == B else r.expand(B, -1, -1, -1)
                for r in ref_latents]
        shapes = [tuple(r.shape[-2:]) for r in refs]
        toks = []
        for r in refs:
            x = r.flatten(2).transpose(1, 2).to(
                self.video_embedder.weight.dtype)
            toks.append(self.video_embedder(x))
        x = torch.cat(toks, dim=1)
        rope = _rope_from_coords(
            self.rope, _ref_coords(shapes, device), device).to(x.dtype)
        zero = torch.zeros(B, device=device, dtype=torch.float32)
        ref_time = _time_embed(self, zero)
        ref_mod = self.shared_block_modulation(
            ref_time.to(self.shared_block_modulation.weight.dtype)).view(
                B, 6, -1)
        nh = self.config.num_heads
        dh = self.config.dim // nh
        n_tok = x.shape[1]
        kv = []
        for layer in self.layers:
            out_k = torch.empty(B, nh, n_tok, dh, device=device,
                                dtype=x.dtype)
            out_v = torch.empty(B, nh, n_tok, dh, device=device,
                                dtype=x.dtype)
            x = _block(layer, x, rope, ref_mod, kv_out=(out_k, out_v))
            kv.append((out_k, out_v))
        return kv

    mod.MOSSImageTransformer.forward = _forward
    mod.MOSSImageTransformer.precompute_ref_kv = precompute_ref_kv
    _REF_PATCHED[id(mod)] = True


def _moss_mod(model):
    """加载模型仓库自带的 pipeline_moss_image.py（diffusers custom pipeline）。

    按需从 <model>/pipeline_moss_image.py 加载（HF 官方仓库自带），并打补丁。
    缓存 per 路径。
    """
    import importlib.util
    import sys

    root = _model_root(model)
    cands = [os.path.join(root, "pipeline_moss_image.py"),
             os.path.join(root, "transformer", "pipeline_moss_image.py"),
             os.path.join(root, "scheduler", "pipeline_moss_image.py")]
    for cand in cands:
        if os.path.isfile(cand):
            if cand in _CUSTOM_MOD_CACHE:
                return _CUSTOM_MOD_CACHE[cand]
            name = f"flowx_moss_custom_{abs(hash(cand)) & 0xFFFFFFFF:x}"
            spec = importlib.util.spec_from_file_location(name, cand)
            mod = importlib.util.module_from_spec(spec)
            sys.modules.setdefault(name, mod)
            spec.loader.exec_module(mod)
            _install_ref_support(mod)
            _CUSTOM_MOD_CACHE[cand] = mod
            return mod
    raise ValueError(
        f"moss_image: 缺 pipeline_moss_image.py（{root}）——请使用官方 "
        f"diffusers 仓库布局（OpenMOSS-Team/MOSS-Image-SFT：transformer/"
        f" text_encoder/ tokenizer/ vae/ scheduler/ + pipeline_moss_image.py）")


# ---------------------------------------------------------------------------
# 组件构建
# ---------------------------------------------------------------------------

def _peek_safetensors_keys(path, max_scan=None):
    """读 safetensors 头部键列表（不载权重）。"""
    import struct

    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return list(header.keys())


def _materialize_meta(model):
    """meta 初始化后的模型 → CPU 实张量（保留原本就非 meta 的 buffer）。

    torch 2.13 不允许对 meta 参数直接 `.data = tensor`（incompatible
    tensor type）——先 to_empty 再 copy_ 是稳妥路径。
    """
    keep = {name: buf for name, buf in model.named_buffers()
            if buf.device.type != "meta"}
    model = model.to_empty(device="cpu")
    for name, buf in keep.items():
        parent_path, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        parent._buffers[attr] = buf
    return model


def _load_transformer_stream(path, mod, cfg_path, dt):
    """Comfy-Org 单文件（q/k/v 融合为 proj.qkv.weight）→ 流式加载到
    MOSSImageTransformer（meta 初始化，逐个张量赋值，不额外占一份 10GB）。

    键名比对（真机 check_keys）：qkv 按行 chunk(3) 拆回 q/k/v 后与
    diffusers 状态词典 463/463 全匹配（含 rope.bands）。
    """
    import torch
    from safetensors import safe_open

    cfg = {}
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    old_dt = torch.get_default_dtype()
    torch.set_default_dtype(dt)
    try:
        with torch.device("meta"):
            tr = mod.MOSSImageTransformer(
                dim=int(cfg.get("dim", 3072)),
                ffn_dim=int(cfg.get("ffn_dim", 8192)),
                num_heads=int(cfg.get("num_heads", 24)),
                num_layers=int(cfg.get("num_layers", 42)),
                text_dim=int(cfg.get("text_dim", 4096)),
                freq_dim=int(cfg.get("freq_dim", 256)),
                latent_channels=int(cfg.get("latent_channels", 128)),
                rope_base=float(cfg.get("rope_base", 10000.0)))
    finally:
        torch.set_default_dtype(old_dt)
    tr = _materialize_meta(tr.eval())
    names = set(tr.state_dict().keys())
    missing = set(names)
    missing.discard("rope.bands")  # 派生 buffer，forward 会重算
    n = 0
    unexpected = []
    with safe_open(path, framework="pt", device="cpu") as f:
        for k in f.keys():
            if k == "rope.bands":
                continue
            if k.endswith(".proj.qkv.weight"):
                t = f.get_tensor(k)
                base = k[:-len("qkv.weight")]
                q, kk, v = t.chunk(3, dim=0)
                for suf, sub in (("q.weight", q), ("k.weight", kk),
                                 ("v.weight", v)):
                    mk = base + suf
                    if mk not in names:
                        unexpected.append(mk)
                        continue
                    tr.get_parameter(mk).data.copy_(sub.to(dtype=dt))
                    missing.discard(mk)
                    n += 1
                del t, q, kk, v
                continue
            if k not in names:
                unexpected.append(k)
                continue
            tr.get_parameter(k).data.copy_(f.get_tensor(k).to(dtype=dt))
            missing.discard(k)
            n += 1
    # rope.bands 重置为 fp32 派生值（不带入文件里的 buffer）
    tr.rope.bands = tr.rope._default_bands(torch.device("cpu"))
    if missing:
        raise ValueError(
            f"moss_image: transformer 缺 {len(missing)} 个权重键："
            f"{sorted(missing)[:5]}")
    print(f"[moss-image] transformer 流式加载 {n} 张量（Comfy 单文件，"
          f"qkv 拆分；忽略 {len(unexpected)} 键）", flush=True)
    return tr


def _build_transformer(model, transformer="", dtype="bf16"):
    dt = _dtype(dtype)
    mod = _moss_mod(model)
    root = _model_root(model)
    path = _resolve_model_path(root, "transformer", transformer)
    _require_file(path, "transformer 目录")
    # 单文件（或目录里唯一的 symlink≥1 文件）且为 Comfy 融合 qkv 格式？
    st_file = None
    if os.path.isfile(path):
        st_file = path
    else:
        cand = os.path.join(path, "diffusion_pytorch_model.safetensors")
        if os.path.isfile(cand):
            st_file = cand
        else:
            shards = sorted(f for f in os.listdir(path)
                            if f.endswith(".safetensors"))
            if len(shards) == 1:
                st_file = os.path.join(path, shards[0])
    tr = None
    if st_file:
        keys = set(_peek_safetensors_keys(st_file))
        if any(k.endswith(".proj.qkv.weight") for k in keys):
            tr = _load_transformer_stream(
                st_file, mod, os.path.join(path, "config.json")
                if os.path.isdir(path) else
                os.path.join(root, "transformer", "config.json"), dt)
    if tr is None:
        tr = mod.MOSSImageTransformer.from_pretrained(path, torch_dtype=dt)
        tr = tr.eval()
    n_meta = sum(1 for p in tr.parameters() if p.device.type == "meta")
    if n_meta:
        raise ValueError(
            f"moss_image: transformer 加载后仍有 {n_meta} 个 meta 参数——"
            f"权重未真正灌入")
    return tr, path


def _load_te_stream(te_dir, wpath, dt):
    """Comfy-Org 单文件 TE（键带 model. 前缀 + mtp.*）→ transformers
    Qwen3_5Model 流式加载（meta 初始化）：剥 model. 前缀、跳 mtp.*、
    忽略 lm_head.weight。"""
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModel

    cfg = AutoConfig.from_pretrained(te_dir)
    old_dt = torch.get_default_dtype()
    torch.set_default_dtype(dt)
    try:
        with torch.device("meta"):
            try:
                te = AutoModel.from_config(cfg, dtype=dt)
            except TypeError:
                te = AutoModel.from_config(cfg, torch_dtype=dt)
    finally:
        torch.set_default_dtype(old_dt)
    te = _materialize_meta(te.eval())
    names = set(te.state_dict().keys())
    missing = set(names)
    n = skipped = unexpected = 0
    with safe_open(wpath, framework="pt", device="cpu") as f:
        for k in f.keys():
            mk = k
            if mk.startswith("mtp."):
                skipped += 1
                continue
            if mk.startswith("model."):
                mk = mk[len("model."):]
            if mk not in names:
                unexpected += 1
                if unexpected <= 5:
                    print(f"[moss-image] te 忽略键 {k}", flush=True)
                continue
            t = f.get_tensor(k).to(dtype=dt)
            try:
                te.get_parameter(mk).data.copy_(t)
            except AttributeError:
                te.get_buffer(mk).data.copy_(t)
            missing.discard(mk)
            n += 1
    if missing:
        raise ValueError(
            f"moss_image: text_encoder 缺 {len(missing)} 个权重键："
            f"{sorted(missing)[:5]}")
    print(f"[moss-image] text_encoder 流式加载 {n} 张量（跳过 mtp "
          f"{skipped}，忽略 {unexpected}）", flush=True)
    return te


def _load_te_hybrid(te_dir, wpath, dt, device):
    """TE 磁盘按需加载（官方 memory_offload.py 的 hybrid 路线，RAM 常驻≈0）。

    meta 初始化模型（init_empty_weights include_buffers=False：buffer 正常
    初始化、参数留在 meta）+ accelerate OffloadedWeightsLoader：每次某个
    子模块 forward 前把该模块权重从 safetensors 读上卡、算完卸回 meta。
    适配 Comfy-Org 单文件（键带 model. 前缀）与官方多分片目录两种布局。
    """
    import torch
    from accelerate import init_empty_weights
    from accelerate.hooks import (AlignDevicesHook, add_hook_to_module,
                                  attach_align_device_hook)
    from accelerate.utils import OffloadedWeightsLoader
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModel

    cfg = AutoConfig.from_pretrained(te_dir)
    old_dt = torch.get_default_dtype()
    torch.set_default_dtype(dt)
    try:
        with init_empty_weights(include_buffers=False):
            try:
                te = AutoModel.from_config(cfg, dtype=dt)
            except TypeError:
                te = AutoModel.from_config(cfg, torch_dtype=dt)
    finally:
        torch.set_default_dtype(old_dt)
    te = te.eval()

    # 扫全部 safetensors（单文件 or 多分片）建 name → 文件/键 索引
    files = []
    if wpath and os.path.isfile(wpath):
        files = [wpath]
    if not files and os.path.isdir(te_dir):
        files = sorted(os.path.join(te_dir, f) for f in os.listdir(te_dir)
                       if f.endswith(".safetensors"))
    if not files:
        raise ValueError(f"moss_image: TE 目录无 safetensors（{te_dir}）")
    file_keys = {}
    file_shapes = {}
    for fp in files:
        with safe_open(fp, framework="pt", device="cpu") as f:
            for k in f.keys():
                file_keys[k] = fp
                file_shapes[k] = tuple(f.get_slice(k).get_shape())
    index = {}
    for name, p in te.named_parameters():
        wk = None
        for cand in (name, "model." + name):
            if cand in file_keys:
                wk = cand
                break
        if wk is None:
            raise ValueError(f"moss_image: TE 权重缺 {name}")
        if file_shapes[wk] != tuple(p.shape):
            raise ValueError(
                f"moss_image: TE 权重 shape 不符 {name}: {file_shapes[wk]}"
                f" != {tuple(p.shape)}")
        index[name] = {"safetensors_file": file_keys[wk],
                       "weight_name": wk,
                       "dtype": str(p.dtype).removeprefix("torch.")}
    weights = OffloadedWeightsLoader(index=index, device="cpu")
    add_hook_to_module(te, AlignDevicesHook(io_same_device=True), append=True)
    attach_align_device_hook(te, execution_device=device, offload=True,
                             offload_buffers=False, weights_map=weights)
    print(f"[moss-image] text_encoder hybrid offload（磁盘按需读，"
          f"{len(index)} 个权重，RAM≈0）", flush=True)
    return te


def _build_text_encoder(model, text_encoder="", dtype="bf16",
                        hybrid=False, device=None):
    from transformers import AutoModel, AutoTokenizer

    root = _model_root(model)
    te_dir = _resolve_model_path(root, "text_encoder", text_encoder)
    tok_dir = _resolve_model_path(root, "tokenizer", "")
    _require_file(te_dir, "text_encoder 目录")
    _require_file(tok_dir, "tokenizer 目录")
    dt = _dtype(dtype)
    wpath = os.path.join(te_dir, "model.safetensors")
    use_stream = False
    if os.path.isfile(wpath) and os.path.isfile(
            os.path.join(te_dir, "config.json")):
        try:
            keys = _peek_safetensors_keys(wpath)
            use_stream = any(k.startswith("model.") for k in keys[:50])
        except Exception:  # noqa: BLE001
            use_stream = False
    if hybrid:
        if device is None:
            import torch
            device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu")
        te = _load_te_hybrid(te_dir, wpath if os.path.isfile(wpath) else "",
                             dt, device)
    elif use_stream:
        te = _load_te_stream(te_dir, wpath, dt)
    else:
        try:
            te = AutoModel.from_pretrained(te_dir, dtype=dt)
        except TypeError:
            te = AutoModel.from_pretrained(te_dir, torch_dtype=dt)
        te = te.eval()
    n_meta = sum(1 for p in te.parameters() if p.device.type == "meta")
    if n_meta and not hybrid:
        raise ValueError(
            f"moss_image: text_encoder 加载后仍有 {n_meta} 个 meta 参数")
    tokenizer = AutoTokenizer.from_pretrained(tok_dir)
    return te, tokenizer, te_dir


def _build_vae(model, vae="", device="cuda", dtype="fp32"):
    import torch
    from diffusers import AutoencoderKLFlux2

    root = _model_root(model)
    vae_dir = _resolve_model_path(root, "vae", vae)
    _require_file(vae_dir, "vae 目录")
    dt = torch.float32 if str(dtype).lower() in ("fp32", "float32", "auto") \
        else _dtype(dtype)
    m = AutoencoderKLFlux2.from_pretrained(vae_dir, torch_dtype=dt).eval()
    if torch.cuda.is_available() and str(device) != "cpu":
        m = m.to("cuda")
    return m, vae_dir


def _scheduler_from_dir(model, mod):
    """MOSSImageScheduler（shift 从 scheduler/scheduler_config.json 读，缺失 5.0）。"""
    shift, training_shift = 5.0, 1.0
    scfg = os.path.join(_model_root(model), "scheduler",
                        "scheduler_config.json")
    if os.path.isfile(scfg):
        try:
            with open(scfg, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            shift = float(cfg.get("shift", 5.0))
            training_shift = float(cfg.get("training_shift", 1.0))
        except Exception as e:  # noqa: BLE001
            print(f"[moss-image] scheduler_config 读取失败({e})，用默认 "
                  f"shift=5.0", flush=True)
    return mod.MOSSImageScheduler(shift=shift, training_shift=training_shift)


# ---------------------------------------------------------------------------
# LoRA（MOSS-Image-Edit：moss-edit-lora 格式 → merge 进基础权重）
# ---------------------------------------------------------------------------

def _merge_lora(transformer, path, scale=1.0):
    """把 moss-edit-lora 直接合并进 transformer 线性层权重（幂等标记）。

    格式（safetensors metadata adapter_config）：
      modules[<module>] = {alpha, rank, in_features, out_features, ...}
      键：<module>.lora_A [rank, in] / <module>.lora_B [out, rank]
    delta = scale * alpha/rank * (B @ A)
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file

    path = os.path.abspath(path)
    prev = getattr(transformer, "_moss_merged_lora", None)
    if prev:
        if prev.split("|")[0] == path:
            print(f"[moss-image] LoRA 已合并过（{os.path.basename(path)}），"
                  f"跳过重复 merge", flush=True)
            return 0
        raise ValueError(
            f"moss_image: 该 transformer 已合并过其他 LoRA（{prev}），"
            f"不能切换——请重新加载 transformer 组件或重启推理服务")
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
    modules = {}
    if "adapter_config" in meta:
        try:
            ac = json.loads(meta["adapter_config"])
            if isinstance(ac, dict):
                modules = ac.get("modules", {}) or {}
        except Exception:  # noqa: BLE001
            modules = {}
    sd = load_file(path, device="cpu")
    groups = {}
    for k, t in sd.items():
        for suf in (".lora_A", ".lora_B"):
            if k.endswith(suf):
                groups.setdefault(k[:-len(suf)], {})[suf[1:]] = t
    n = 0
    with torch.no_grad():
        for base, pair in groups.items():
            A = pair.get("lora_A")
            B = pair.get("lora_B")
            if A is None or B is None:
                continue
            spec = modules.get(base)
            alpha = float(spec.get("alpha", 1.0)) \
                if isinstance(spec, dict) and "alpha" in spec else 1.0
            rank = int(spec.get("rank", A.shape[0])) \
                if isinstance(spec, dict) and spec.get("rank") \
                else int(A.shape[0])
            if rank <= 0:
                rank = int(A.shape[0])
            try:
                layer = transformer.get_submodule(base)
            except AttributeError:
                continue
            if not hasattr(layer, "weight"):
                continue
            delta = (B.float() @ A.float()) * (float(scale) * alpha / rank)
            layer.weight.data += delta.to(
                dtype=layer.weight.dtype, device=layer.weight.device)
            n += 1
    if n == 0:
        raise ValueError(
            f"moss_image: LoRA {path} 未匹配任何模块（非 moss-edit-lora 键名？）")
    transformer._moss_merged_lora = f"{path}|{float(scale)}"
    print(f"[moss-image] LoRA merged：{n} 模块 from {os.path.basename(path)} "
          f"(scale={scale})", flush=True)
    return n


def _parse_lora_spec(spec, default_scale=1.0):
    items = []
    for part in str(spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "@" in part:
            name, s = part.rsplit("@", 1)
            try:
                strength = float(s)
            except ValueError:
                name, strength = part, float(default_scale)
        else:
            name, strength = part, float(default_scale)
        items.append((name, strength))
    return items


# ---------------------------------------------------------------------------
# 图像 ↔ latent（VAE encode：32ch → 128ch unshuffle + BN 逆标准化）
# ---------------------------------------------------------------------------

def _pil_to_tensor(img, width, height, device):
    import numpy as np
    import torch
    from PIL import Image

    im = img.convert("RGB")
    if im.size != (width, height):
        im = im.resize((width, height), Image.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(
        device=device, dtype=torch.float32)


def _encode_latent(vae, img_t):
    """输入图 [1,3,H,W] fp32 ∈[-1,1] → clean latent [1,128,H/16,W/16] fp32。

    公式（moss-image-gateway `_prepare_img2img` 实证，与 pipeline decode
    端对称）：
      z32 = vae.encode(x).latent_dist.mode()
      z128 = unshuffle2x2(z32)          # 32ch@(H/8,W/8) → 128ch@(H/16,W/16)
      clean = (z128 - bn.running_mean) / sqrt(bn.running_var + eps)
    """
    import torch

    with torch.no_grad():
        z32 = vae.encode(img_t.to(dtype=vae.dtype)).latent_dist.mode().float()
        bn = vae.bn
        eps = float(vae.config.batch_norm_eps)
        b, c, hh, ww = z32.shape
        if hh % 2 or ww % 2:
            raise ValueError(
                f"moss_image: VAE latent 空间尺寸须为偶数，得 {(hh, ww)}"
                f"（输入图宽高须为 16 的倍数）")
        z128 = (z32.reshape(b, c, hh // 2, 2, ww // 2, 2)
                .permute(0, 1, 3, 5, 2, 4)
                .reshape(b, c * 4, hh // 2, ww // 2)
                .contiguous())
        denom = (bn.running_var.float() + eps).sqrt().to(
            device=z128.device).view(1, -1, 1, 1)
        mean = bn.running_mean.float().to(
            device=z128.device).view(1, -1, 1, 1)
        clean = ((z128 - mean) / denom).float()
    return clean


def _align16(v):
    return max(16, int(round(float(v) / 16.0)) * 16)


def _fit_size(w, h, max_edge=0, pixels=0):
    """按长边上限或总像素缩放，保持宽高比，对齐 16。"""
    if max_edge and max(w, h) > max_edge:
        s = float(max_edge) / max(w, h)
    elif pixels and w * h > 0:
        s = (float(pixels) / float(w * h)) ** 0.5
    else:
        s = 1.0
    return _align16(w * s), _align16(h * s)


# ---------------------------------------------------------------------------
# 生成执行（T2I / i2i / edit 共用）
# ---------------------------------------------------------------------------

def _encode_prompt(pipe, prompt, max_sequence_length, device):
    import torch

    te, tok = pipe.text_encoder, pipe.tokenizer
    prompts = [prompt] if isinstance(prompt, str) else list(prompt)
    rows = []
    for value in prompts:
        formatted = tok.apply_chat_template(
            [{"role": "user", "content": value}], tokenize=False,
            add_generation_prompt=True, enable_thinking=True)
        inputs = tok(formatted, return_tensors="pt", truncation=True,
                     max_length=max_sequence_length).to(device)
        output = te(**inputs, use_cache=False, return_dict=True)
        rows.append(output.last_hidden_state[0])
    length = max(r.shape[0] for r in rows)
    embeds = rows[0].new_zeros(len(rows), length, rows[0].shape[-1])
    mask = torch.zeros(len(rows), length, device=embeds.device,
                       dtype=torch.bool)
    for i, row in enumerate(rows):
        embeds[i, :row.shape[0]] = row
        mask[i, :row.shape[0]] = True
    return embeds, mask


def _parse_layers(spec, depth=42):
    if spec is None:
        return ()
    s = str(spec).strip()
    if s.lower() in ("", "none", "off", "null"):
        return ()
    out = []
    for part in s.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        idx = int(part)
        if not 0 <= idx < depth:
            raise ValueError(
                f"moss_image: skip layer 索引 {idx} 越界（0~{depth - 1}）")
        out.append(idx)
    return tuple(out)


def _generate(pipe, prompt, negative_prompt, steps, guidance_scale, width,
              height, generator, num_images, max_sequence_length,
              uncond_skip_layers, slg_layers, slg_scale, slg_start, slg_stop,
              init_latent=None, strength=1.0, ref_latents=None,
              progress_cb=None):
    import torch

    with torch.no_grad():
        return _generate_impl(
            pipe, prompt, negative_prompt, steps, guidance_scale, width,
            height, generator, num_images, max_sequence_length,
            uncond_skip_layers, slg_layers, slg_scale, slg_start, slg_stop,
            init_latent=init_latent, strength=strength,
            ref_latents=ref_latents, progress_cb=progress_cb)


def _generate_impl(pipe, prompt, negative_prompt, steps, guidance_scale,
                   width, height, generator, num_images,
                   max_sequence_length, uncond_skip_layers, slg_layers,
                   slg_scale, slg_start, slg_stop, init_latent=None,
                   strength=1.0, ref_latents=None, progress_cb=None):
    import torch
    from diffusers.utils.torch_utils import randn_tensor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = pipe.transformer
    if not hasattr(type(tr), "precompute_ref_kv"):
        _install_ref_patch_for_instance(tr)

    pos_emb, pos_mask = _encode_prompt(pipe, prompt, max_sequence_length,
                                       device)
    if num_images > 1:
        pos_emb = pos_emb.repeat_interleave(num_images, 0)
        pos_mask = pos_mask.repeat_interleave(num_images, 0)
    do_cfg = abs(float(guidance_scale) - 1.0) > 1e-6
    neg_emb = neg_mask = None
    if do_cfg:
        neg_text = negative_prompt if negative_prompt is not None else ""
        neg_emb, neg_mask = _encode_prompt(pipe, neg_text,
                                           max_sequence_length, device)
        if num_images > 1:
            neg_emb = neg_emb.repeat_interleave(num_images, 0)
            neg_mask = neg_mask.repeat_interleave(num_images, 0)

    shape = (int(num_images), tr.config.latent_channels,
             height // 16, width // 16)
    sched = pipe.scheduler
    sched.set_timesteps(int(steps), device=device)
    full_ts = sched.timesteps
    full_sig = sched.sigmas
    if init_latent is not None:
        if init_latent.shape[0] != num_images:
            init_latent = init_latent.expand(num_images, -1, -1, -1)
        if tuple(init_latent.shape) != shape:
            raise ValueError(
                f"moss_image: init_latent 形状 {tuple(init_latent.shape)} "
                f"≠ {shape}")
        init_latent = init_latent.to(device=device, dtype=torch.float32)
        total = int(full_ts.shape[0])
        init_steps = int(round(total * max(0.0, min(1.0, float(strength)))))
        init_steps = max(1, min(total, init_steps))
        skip = total - init_steps
        start_sigma = float(full_sig[skip].item())
        noise = randn_tensor(shape, generator=generator, device=device,
                             dtype=torch.float32)
        latents = (1.0 - start_sigma) * init_latent + start_sigma * noise
        sched.timesteps = full_ts[skip:].clone()
        sched.sigmas = full_sig[skip:].clone()
        sched._step_index = None
        sched._begin_index = None
        print(f"[moss-image] i2i strength={float(strength):.3f} "
              f"（{init_steps}/{total} 步，起始 σ={start_sigma:.4f}）",
              flush=True)
    else:
        latents = randn_tensor(shape, generator=generator, device=device,
                               dtype=torch.float32)

    timesteps = sched.timesteps
    num_steps = int(len(timesteps))
    ref_kv = None
    if ref_latents:
        ref_latents = [r.to(device=device, dtype=torch.float32)
                       for r in ref_latents]
        ref_kv = tr.precompute_ref_kv(ref_latents)
        print(f"[moss-image] edit 参考图 {len(ref_latents)} 张 → "
              f"ref_kv 预计算完成（{ref_latents[0].shape[-2]}×"
              f"{ref_latents[0].shape[-1]} latent）", flush=True)

    for step_index, timestep in enumerate(timesteps):
        skip_active = slg_start <= step_index / num_steps < slg_stop
        prediction = tr(latents, timestep, pos_emb, pos_mask,
                        ref_kv=ref_kv).sample.float()
        conditional = prediction
        if do_cfg:
            skip_kwargs = {}
            if uncond_skip_layers and skip_active:
                skip_kwargs["skip_layers"] = uncond_skip_layers
            uncond = tr(latents, timestep, neg_emb, neg_mask,
                        ref_kv=ref_kv, **skip_kwargs).sample.float()
            prediction = uncond + guidance_scale * (prediction - uncond)
        if slg_layers and slg_scale > 0 and skip_active:
            skipped = tr(latents, timestep, pos_emb, pos_mask,
                         skip_layers=slg_layers, ref_kv=ref_kv).sample.float()
            if not do_cfg:
                prediction = skipped
            prediction = prediction + slg_scale * (conditional - skipped)
        latents = sched.step(prediction, timestep, latents,
                             return_dict=False)[0]
        if progress_cb is not None:
            progress_cb(step_index + 1, num_steps)

    # decode（官方 pipeline 口径：BN 反标准化 + 2×2 pixel shuffle）
    z = latents.to(dtype=pipe.vae.dtype)
    bn = pipe.vae.bn
    eps = pipe.vae.config.batch_norm_eps
    z = z * (bn.running_var + eps).sqrt().to(z).view(1, -1, 1, 1) + \
        bn.running_mean.to(z).view(1, -1, 1, 1)
    b, c, h, w = z.shape
    z = z.reshape(b, c // 4, 2, 2, h, w).permute(
        0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
    images = pipe.vae.decode(z, return_dict=False)[0].clamp(-1, 1)
    images = pipe.image_processor.postprocess(images, output_type="np")
    return images


def _install_ref_patch_for_instance(tr):
    """兜底：若 pipeline 所用 transformer 的类还没打补丁（跨模块缓存丢失），
    从该类的模块对象打补丁。"""
    import sys

    cls_mod = sys.modules.get(type(tr).__module__)
    if cls_mod is None:
        raise RuntimeError(
            f"moss_image: 找不到 transformer 类所在模块 "
            f"{type(tr).__module__}（pipeline 加载异常？）")
    _install_ref_support(cls_mod)


# ---------------------------------------------------------------------------
# 算子注册
# ---------------------------------------------------------------------------

def register(registry):
    registry = _VersionedRegistry(registry, OP_VERSION)

    @registry.register(
        "moss_image.transformer_load",
        inputs={"model": "STRING", "transformer": "STRING",
                "dtype": "STRING", "offload": "STRING"},
        outputs={"transformer": "TRANSFORMER"},
        description="MOSS-Image transformer 组件加载（5B 单流 DiT，42 层，"
                    "latent 128ch，bf16 ≈10GB）。官方 Diffusers 目录布局"
                    "（<MOSS_DIR>/<model>/transformer）。12GB 卡用 "
                    "offload=sequential 逐层 swap。")
    def _op_transformer_load(model=DEFAULT_MODEL, transformer="",
                             dtype="bf16", offload="sequential"):
        import torch

        key = f"moss-image:tr:{model}|{transformer}|{dtype}|{offload}"
        models = _models()
        with models._lock:
            if key in models._pipes:
                models._last_used[key] = time.time()
                return {"transformer": models._pipes[key]}
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tr, src = _build_transformer(model, transformer, dtype)
        tr = _offload(tr, device, offload, "transformer")
        _budget_mode = "sequential" if str(offload).lower() in ("none", "") \
            else offload
        return {"transformer": _register(
            key, {"model": tr}, _size(src), "MOSSImageTransformer",
            offload_mode=_budget_mode)}

    @registry.register(
        "moss_image.te_load",
        inputs={"model": "STRING", "text_encoder": "STRING",
                "dtype": "STRING", "offload": "STRING"},
        outputs={"text_encoder": "TEXT_ENCODER"},
        description="MOSS-Image 文本编码器（Qwen3.5-9B，bf16 ≈16.8GB，"
                    "transformers AutoModel）+ Qwen2Tokenizer。12GB 卡用 "
                    "offload=sequential / hybrid（默认，磁盘按需读，RAM≈0）。")
    def _op_te_load(model=DEFAULT_MODEL, text_encoder="", dtype="bf16",
                    offload="hybrid"):
        import torch

        key = f"moss-image:te:{model}|{text_encoder}|{dtype}|{offload}"
        models = _models()
        with models._lock:
            if key in models._pipes:
                models._last_used[key] = time.time()
                return {"text_encoder": models._pipes[key]}
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        mode = str(offload or "hybrid").lower()
        if mode == "hybrid":
            te, tokenizer, src = _build_text_encoder(
                model, text_encoder, dtype, hybrid=True, device=device)
            _budget_mode = "sequential"
        else:
            te, tokenizer, src = _build_text_encoder(
                model, text_encoder, dtype)
            te = _offload(te, device, offload, "text_encoder")
            _budget_mode = "sequential" \
                if mode in ("none", "") else mode
        return {"text_encoder": _register(
            key, {"model": te, "tokenizer": tokenizer}, _size(src),
            "Qwen3_5Model", offload_mode=_budget_mode)}

    @registry.register(
        "moss_image.vae_load",
        inputs={"model": "STRING", "vae": "STRING", "device": "STRING",
                "dtype": "STRING"},
        outputs={"vae": "VAE"},
        description="MOSS-Image VAE 加载（AutoencoderKLFlux2，32 通道小 "
                    "VAE，fp32 ≈250MB，常驻上卡）。")
    def _op_vae_load(model=DEFAULT_MODEL, vae="", device="cuda",
                     dtype="fp32"):
        key = f"moss-image:vae:{model}|{vae}|{dtype}"
        models = _models()
        with models._lock:
            if key in models._pipes:
                models._last_used[key] = time.time()
                return {"vae": models._pipes[key]}
        m, src = _build_vae(model, vae, device, dtype)
        return {"vae": _register(key, {"vae": m}, _size(src),
                                 "AutoencoderKLFlux2")}

    @registry.register(
        "moss_image.pipe",
        inputs={"transformer": "TRANSFORMER",
                "text_encoder": "TEXT_ENCODER", "vae": "VAE",
                "model": "STRING", "lora": "STRING",
                "lora_scale": "FLOAT"},
        outputs={"model": "MODEL"},
        description="MOSS-Image 管道组装：组件 → MOSSImagePipeline（模型仓库"
                    "自带 custom pipeline）。lora 参数挂 LoRA（name@strength "
                    "逗号多挂；MOSS-Image-Edit == "
                    "moss_image_edit_lora_rank_64_bf16.safetensors——merge "
                    "进 transformer 权重，挂后该 transformer 即带 edit 能力）。")
    def _op_pipe(transformer=None, text_encoder=None, vae=None,
                 model=DEFAULT_MODEL, lora="", lora_scale=1.0):
        if transformer is None or text_encoder is None or vae is None:
            raise ValueError("moss_image.pipe: transformer / text_encoder / "
                             "vae 三个组件必填")
        tr_info, te_info, vae_info = transformer, text_encoder, vae
        key = (f"moss-image:pipe:{id(tr_info.get('model')):x}|"
               f"{id(te_info.get('model')):x}|{id(vae_info.get('vae')):x}|"
               f"{model}|{lora}|{lora_scale}")
        models = _models()
        with models._lock:
            if key in models._pipes:
                models._last_used[key] = time.time()
                return {"model": models._pipes[key]}

        mod = _moss_mod(model)
        scheduler = _scheduler_from_dir(model, mod)
        tr = tr_info["model"]
        if not lora and getattr(tr, "_moss_merged_lora", None):
            raise ValueError(
                "moss_image.pipe: 当前 transformer 已合并过 edit LoRA"
                "（merge 不可逆）——要跑纯 T2I/i2i 请重启推理服务清模型缓存"
                "或重新加载 transformer；或在此 pipe 显式传相同 lora 参数")
        lora_names = []
        if lora:
            root = _model_root(model)
            for name, strength in _parse_lora_spec(lora, lora_scale):
                path = _resolve_lora(root, name)
                _require_file(path, "LoRA")
                _merge_lora(tr, path, strength * float(lora_scale))
                lora_names.append(f"{name}@{strength}")
        pipe = mod.MOSSImagePipeline(
            transformer=tr, scheduler=scheduler,
            text_encoder=te_info["model"],
            tokenizer=te_info["tokenizer"], vae=vae_info["vae"])
        pipe._moss_edit = bool(lora_names)
        pipe._moss_lora = ",".join(lora_names)
        print(f"[moss-image] pipe assembled（MOSSImagePipeline，model={model}"
              f"{', lora=' + pipe._moss_lora if lora_names else ''}）",
              flush=True)
        return {"model": _register(key, pipe, 0, "MOSSImagePipeline")}

    @registry.register(
        "moss_image.gen",
        inputs={"model": "MODEL", "prompt": "STRING",
                "negative_prompt": "STRING", "mode": "STRING",
                "steps": "INT", "guidance_scale": "FLOAT",
                "width": "INT", "height": "INT", "seed": "INT",
                "num_images": "INT", "max_sequence_length": "INT",
                "uncond_skip_layers": "STRING", "slg_layers": "STRING",
                "slg_scale": "FLOAT", "image": "IMAGE",
                "strength": "FLOAT", "ref_max_edge": "INT",
                "ref_pixels": "INT"},
        outputs={"image": "IMAGE", "seed": "INT"},
        description="MOSS-Image 生成（T2I / i2i / edit 一体）。不给 image → "
                    "T2I（prompt 支持自然语言/tag/JSON Layout）；给 image → "
                    "pipe 挂了 edit LoRA 时走 edit（指令编辑，参考图条件 "
                    "index_timestep_zero_text_start），否则走 i2i（VAE "
                    "encode + strength 控重绘强度 0~1）。mode 可显式覆盖"
                    "（auto/t2i/i2i/edit）。steps/guidance_scale <=0 按模式"
                    "自动（T2I/i2i 50步/3.0；edit 30步/4.0）。")
    def _op_gen(model, prompt="", negative_prompt="", mode="auto", steps=0,
                guidance_scale=0.0, width=0, height=0, seed=-1,
                num_images=1, max_sequence_length=4096,
                uncond_skip_layers="22", slg_layers="", slg_scale=0.0,
                image=None, strength=-1.0, ref_max_edge=512,
                ref_pixels=0):
        import numpy as np
        import torch
        from PIL import Image

        pipe = model
        if not hasattr(pipe, "transformer") or not hasattr(pipe, "scheduler"):
            raise ValueError("moss_image.gen: model 不是 moss_image.pipe 的输出")
        if not prompt:
            raise ValueError("moss_image.gen: prompt 必填")

        def _to_pil(obj):
            if obj is None:
                return None
            if isinstance(obj, Image.Image):
                return obj
            if isinstance(obj, dict):
                frames = obj.get("frames")
                if frames:
                    return frames[0] if isinstance(frames, list) else frames
                p = obj.get("path")
                if p:
                    return Image.open(p).convert("RGB")
            if isinstance(obj, np.ndarray):
                return Image.fromarray(obj.astype("uint8"))
            return obj

        img = _to_pil(image)
        mode = str(mode or "auto").lower()
        if mode == "auto":
            if img is None:
                mode = "t2i"
            elif getattr(pipe, "_moss_edit", False):
                mode = "edit"
            else:
                mode = "i2i"
        if mode not in ("t2i", "i2i", "edit"):
            raise ValueError(f"moss_image.gen: mode 须 auto/t2i/i2i/edit，得 {mode}")
        if mode in ("i2i", "edit") and img is None:
            raise ValueError(f"moss_image.gen: mode={mode} 需要 image")
        if mode == "edit" and not getattr(pipe, "_moss_edit", False):
            raise ValueError(
                "moss_image.gen: mode=edit 需要 pipe 挂 MOSS-Image-Edit "
                "LoRA（moss_image.pipe 的 lora 参数）")
        if mode == "t2i" and img is not None and getattr(pipe, "_moss_edit", False):
            pass  # 允许显式 t2i 忽略 image

        steps = int(steps)
        if steps <= 0:
            steps = 30 if mode == "edit" else 50
        gscale = float(guidance_scale)
        if gscale <= 0:
            gscale = 4.0 if mode == "edit" else 3.0

        w_in, h_in = int(width), int(height)
        if w_in > 0 and h_in > 0:
            w, h = _align16(w_in), _align16(h_in)
        elif img is not None:
            w, h = _align16(img.size[0]), _align16(img.size[1])
            print(f"[moss-image] 宽高跟随输入图 {w}x{h}（16 对齐）", flush=True)
        else:
            w, h = 1024, 1024
        if (w, h) != (w_in, h_in) and w_in > 0 and h_in > 0:
            print(f"[moss-image] {w_in}x{h_in} -> {w}x{h}（16 对齐）",
                  flush=True)

        seed = int(seed)
        if seed < 0:
            seed = random.randint(0, 2 ** 32 - 1)
        gen = torch.Generator(device="cpu").manual_seed(seed)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        vae = pipe.vae
        msl = int(max_sequence_length) if max_sequence_length else 4096
        msl = max(1, min(4096, msl))
        skip_layers = _parse_layers(uncond_skip_layers, 42)
        slg = _parse_layers(slg_layers, 42)

        init_latent = None
        ref_latents = None
        st = float(strength)
        if mode == "i2i":
            if st < 0:
                st = 0.6
            init_latent = _encode_latent(
                vae, _pil_to_tensor(img, w, h, device))
        elif mode == "edit":
            rw, rh = _fit_size(img.size[0], img.size[1],
                               max_edge=int(ref_max_edge),
                               pixels=int(ref_pixels))
            ref_latents = [_encode_latent(
                vae, _pil_to_tensor(img, rw, rh, device))]
            print(f"[moss-image] edit：目标 {w}x{h}，参考图 "
                  f"{img.size[0]}x{img.size[1]} → {rw}x{rh}", flush=True)

        # 进度上报（画布进度条）
        progress_cb = None
        try:
            from app import execution as _execution
        except Exception:  # noqa: BLE001
            _execution = None
        if _execution is not None:
            def progress_cb(cur, total):
                try:
                    job = _execution.current()
                    if job is not None:
                        job.set_progress(int(cur), int(total))
                except Exception:  # noqa: BLE001
                    pass

        t0 = time.time()
        np_imgs = _generate(
            pipe, prompt, negative_prompt, steps, gscale, w, h, gen,
            max(1, int(num_images)), msl, skip_layers, slg, float(slg_scale),
            0.0, 1.0, init_latent=init_latent,
            strength=(st if mode == "i2i" else 1.0),
            ref_latents=ref_latents, progress_cb=progress_cb)
        arr = np.asarray(np_imgs)
        if arr.ndim == 3:
            arr = arr[None]
        if arr.shape[-1] not in (1, 3) and arr.shape[1] in (1, 3):
            arr = np.transpose(arr, (0, 2, 3, 1))
        if arr.min() < -0.05:
            arr = (arr + 1.0) / 2.0
        images = [Image.fromarray(
            (np.clip(f, 0, 1) * 255).round().astype("uint8")) for f in arr]
        print(f"[moss-image] gen done mode={mode} {len(images)}张 {w}x{h} "
              f"steps={steps} cfg={gscale} skip={skip_layers} "
              f"{time.time() - t0:.1f}s", flush=True)
        return {"image": images[0] if len(images) == 1 else images,
                "seed": seed}

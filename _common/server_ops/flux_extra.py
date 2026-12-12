"""flux_extra 族：FLUX 扩展算子（controlnet/lora/mask_refine/pulid/redux）。

成员节点：flux-controlnet-load / flux-lora-load / flux-mask-refine /
flux-pulid-face / flux-redux-apply。
2026-12-12 从节点裸名 server_op.py 收编为族文件（服务端双重守卫要求）；
主链路算子仍在 flux.py 族。
"""


# --- F1 族版本化（dev-plan §47）：算子身份 = 实现内容 ------------------------
# 注册名统一改写为 "<基名>@<OP_VERSION>"（族内 register() 调用不用改），
# OP_VERSION 由 nodes/_tools/sync-common.py 依本文件内容自动改写（幂等），禁止手改。
OP_VERSION = "058baf7b6817"
OP_FAMILY = "flux_extra"  # 必须等于本文件 stem（gate J 校验）；落盘名 <OP_FAMILY>_<OP_VERSION>.py


class _VersionedRegistry:
    """包装注册表：族内注册名一律带上版本后缀。"""

    def __init__(self, inner, version):
        self._inner = inner
        self._version = version

    def register(self, name, inputs, outputs, description=""):
        return self._inner.register(f"{name}@{self._version}", inputs, outputs,
                                    description)
# ---------------------------------------------------------------------------


import os
import time
import torch
from app import model_manager as _mm
import random
from app import execution, preview
import sys


FLUX_DIR = os.environ.get("FLUX_DIR", "/models/flux")


_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def _header_dtypes(st_path):
    """读 safetensors header，返回 (dtype 集合, 参数量)；失败返回 (set(), 0)。"""
    import json
    import struct
    dtypes, params = set(), 0
    try:
        with open(st_path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(min(n, 64 << 20)))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            dtypes.add(v.get("dtype", ""))
            p = 1
            for dim in v.get("shape", []):
                p *= int(dim)
            params += p
    except Exception:
        pass
    return dtypes, params


def _models():
    from app.main import models  # 惰性导入：插件扫描时 app.main 尚在初始化
    return models


def _profile_level():
    """FLOWX_PROFILE 开关：0=关（默认）/ 1=轻量分段 / 2=+torch.profiler。"""
    try:
        return int(os.environ.get("FLOWX_PROFILE", "0") or 0)
    except (TypeError, ValueError):
        return 0


def _as_bool(v):
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on")


class _Profiler:
    """单次执行的计时打点（仅诊断用）。反量化入口用嵌套深度去重：
    内外两层都 patch 时只计最外层，避免双计（不同 diffusers/gguf 版本入口位置不同）。"""

    def __init__(self, level, steps, guide_size):
        self.level = level
        self.steps = steps
        self.guide_size = guide_size
        self.dequant = {"n": 0, "t": 0.0}
        self.forward = {"n": 0, "t": 0.0}
        self.cb = 0.0
        self.walls = []
        self._patched = []
        self._depth = 0
        self._t_last = None
        self._prof = None
        self._table = None

    def _wrap(self, holder, attr, stat):
        orig = getattr(holder, attr, None)
        if orig is None or not callable(orig):
            return False
        prof = self

        def wrapper(*a, **kw):
            if prof._depth > 0:      # 嵌套调用：外层已统计，跳过
                return orig(*a, **kw)
            prof._depth += 1
            t = time.perf_counter()
            try:
                return orig(*a, **kw)
            finally:
                prof._depth -= 1
                stat["n"] += 1
                stat["t"] += time.perf_counter() - t

        try:
            setattr(holder, attr, wrapper)
        except Exception:
            return False
        self._patched.append((holder, attr, orig))
        return True

    def patch(self, model):
        # 反量化入口：gguf 库最内层优先，回退 diffusers 的 GGUFParameter.dequantize
        done = False
        try:
            import gguf.quants as _q
            done = self._wrap(_q, "dequantize", self.dequant)
        except Exception:
            done = False
        if not done:
            try:
                import diffusers.quantizers.gguf.utils as _gu
                cls = getattr(_gu, "GGUFParameter", None)
                if cls is not None:
                    self._wrap(cls, "dequantize", self.dequant)
            except Exception:
                pass
        # transformer 整次 forward（采样时每步调用一次）
        self._wrap(type(model), "forward", self.forward)

    def unpatch(self):
        for holder, attr, orig in self._patched:
            try:
                setattr(holder, attr, orig)
            except Exception:
                pass
        self._patched = []

    def start(self):
        self._t_last = time.perf_counter()

    def tick(self):
        now = time.perf_counter()
        self.walls.append(now - self._t_last if self._t_last is not None else 0.0)
        self._t_last = now

    def profiler(self):
        if self.level < 2:
            return None
        from torch.profiler import ProfilerActivity, profile
        self._prof = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
        return self._prof

    def close_profiler(self):
        if self._prof is None:
            return
        self._prof.__exit__(None, None, None)
        try:
            self._table = self._prof.key_averages().table(
                sort_by="cuda_time_total", row_limit=20)
        except Exception as e:
            self._table = f"(profiler table failed: {e})"

    def report(self, total_s, crop):
        def pct(x):
            return f"{x / total_s * 100:.1f}%" if total_s else "n/a"
        out = [f"=== flux.mask_refine PROFILE (level={self.level}) ===",
               f"steps={self.steps} guide_size={self.guide_size} crop={crop}",
               f"TOTAL(cuda event) {total_s:.1f}s | "
               f"dequant {self.dequant['t']:.1f}s ({pct(self.dequant['t'])}, "
               f"{self.dequant['n']} calls) | "
               f"forward {self.forward['t']:.1f}s ({pct(self.forward['t'])}, "
               f"{self.forward['n']} calls) | callback {self.cb:.2f}s"]
        for i, w in enumerate(self.walls, 1):
            out.append(f"  step {i}: {w:.1f}s")
        if self._table:
            out.append(self._table)
        return "\n".join(out)


def _fresh_scheduler():
    from diffusers import FlowMatchEulerDiscreteScheduler
    return FlowMatchEulerDiscreteScheduler.from_pretrained(
        os.path.join(FLUX_DIR, "scheduler"))


def _small(img, max_size=512):
    from PIL import Image
    if max(img.size) <= max_size:
        return img
    scale = max_size / max(img.size)
    return img.resize((round(img.width * scale), round(img.height * scale)),
                      Image.Resampling.LANCZOS)


PULID_DIR = os.environ.get("PULID_DIR", "/models/pulid")


PULID_LIB = os.path.join(PULID_DIR, "lib")


def _move_transformers(device):
    """把所有已注册 FluxTransformer2DModel 搬到指定设备（编码相位腾 VRAM）。

    注：flux-pulid-face 与 flux-redux-apply 原文件各有一份仅日志前缀不同的
    同名函数，收编时统一为中性前缀（行为完全一致）。
    """
    n = 0
    for p in list(_models()._pipes.values()):
        if type(p).__name__ == "FluxTransformer2DModel":
            p.to(device)
            n += 1
    if n:
        torch.cuda.empty_cache()
        print(f"[flux-extra] {n} transformer -> {device}", flush=True)


_PULID_CLS = None


def _pulid_classes():
    global _PULID_CLS
    if _PULID_CLS is not None:
        return _PULID_CLS
    import math
    from torch import nn

    def _feed_forward(dim, mult=4):
        inner_dim = int(dim * mult)
        return nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, inner_dim, bias=False),
            nn.GELU(),
            nn.Linear(inner_dim, dim, bias=False),
        )

    def _reshape_tensor(x, heads):
        bs, length, width = x.shape
        x = x.view(bs, length, heads, -1)
        x = x.transpose(1, 2)
        x = x.reshape(bs, heads, length, -1)
        return x

    class PerceiverAttentionCA(nn.Module):
        def __init__(self, *, dim=3072, dim_head=128, heads=16, kv_dim=2048):
            super().__init__()
            self.scale = dim_head ** -0.5
            self.dim_head = dim_head
            self.heads = heads
            inner_dim = dim_head * heads
            self.norm1 = nn.LayerNorm(dim if kv_dim is None else kv_dim)
            self.norm2 = nn.LayerNorm(dim)
            self.to_q = nn.Linear(dim, inner_dim, bias=False)
            self.to_kv = nn.Linear(dim if kv_dim is None else kv_dim,
                                   inner_dim * 2, bias=False)
            self.to_out = nn.Linear(inner_dim, dim, bias=False)

        def forward(self, x, latents):
            x = self.norm1(x)
            latents = self.norm2(latents)
            b, seq_len, _ = latents.shape
            q = self.to_q(latents)
            k, v = self.to_kv(x).chunk(2, dim=-1)
            q = _reshape_tensor(q, self.heads)
            k = _reshape_tensor(k, self.heads)
            v = _reshape_tensor(v, self.heads)
            scale = 1 / math.sqrt(math.sqrt(self.dim_head))
            weight = (q * scale) @ (k * scale).transpose(-2, -1)
            weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)
            out = weight @ v
            out = out.permute(0, 2, 1, 3).reshape(b, seq_len, -1)
            return self.to_out(out)

    class PerceiverAttention(nn.Module):
        def __init__(self, *, dim, dim_head=64, heads=8, kv_dim=None):
            super().__init__()
            self.scale = dim_head ** -0.5
            self.dim_head = dim_head
            self.heads = heads
            inner_dim = dim_head * heads
            self.norm1 = nn.LayerNorm(dim if kv_dim is None else kv_dim)
            self.norm2 = nn.LayerNorm(dim)
            self.to_q = nn.Linear(dim, inner_dim, bias=False)
            self.to_kv = nn.Linear(dim if kv_dim is None else kv_dim,
                                   inner_dim * 2, bias=False)
            self.to_out = nn.Linear(inner_dim, dim, bias=False)

        def forward(self, x, latents):
            x = self.norm1(x)
            latents = self.norm2(latents)
            b, seq_len, _ = latents.shape
            q = self.to_q(latents)
            kv_input = torch.cat((x, latents), dim=-2)
            k, v = self.to_kv(kv_input).chunk(2, dim=-1)
            q = _reshape_tensor(q, self.heads)
            k = _reshape_tensor(k, self.heads)
            v = _reshape_tensor(v, self.heads)
            scale = 1 / math.sqrt(math.sqrt(self.dim_head))
            weight = (q * scale) @ (k * scale).transpose(-2, -1)
            weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)
            out = weight @ v
            out = out.permute(0, 2, 1, 3).reshape(b, seq_len, -1)
            return self.to_out(out)

    class IDFormer(nn.Module):
        """perceiver resampler 式 ID 编码器：id embedding(arcface) 与 query
        token 拼成 latents，逐层与 5 个尺度的 vit 特征交叉注意力。"""

        def __init__(self, dim=1024, depth=10, dim_head=64, heads=16,
                     num_id_token=5, num_queries=32, output_dim=2048,
                     ff_mult=4):
            super().__init__()
            self.num_id_token = num_id_token
            self.dim = dim
            self.num_queries = num_queries
            assert depth % 5 == 0
            self.depth = depth // 5
            scale = dim ** -0.5
            self.latents = nn.Parameter(torch.randn(1, num_queries, dim) * scale)
            self.proj_out = nn.Parameter(scale * torch.randn(dim, output_dim))
            self.layers = nn.ModuleList([])
            for _ in range(depth):
                self.layers.append(
                    nn.ModuleList([
                        PerceiverAttention(dim=dim, dim_head=dim_head,
                                           heads=heads),
                        _feed_forward(dim=dim, mult=ff_mult),
                    ])
                )
            for i in range(5):
                setattr(self, f"mapping_{i}", nn.Sequential(
                    nn.Linear(1024, 1024), nn.LayerNorm(1024), nn.LeakyReLU(),
                    nn.Linear(1024, 1024), nn.LayerNorm(1024), nn.LeakyReLU(),
                    nn.Linear(1024, dim),
                ))
            self.id_embedding_mapping = nn.Sequential(
                nn.Linear(1280, 1024), nn.LayerNorm(1024), nn.LeakyReLU(),
                nn.Linear(1024, 1024), nn.LayerNorm(1024), nn.LeakyReLU(),
                nn.Linear(1024, dim * num_id_token),
            )

        def forward(self, x, y):
            latents = self.latents.repeat(x.size(0), 1, 1)
            num_duotu = x.shape[1] if x.ndim == 3 else 1
            x = self.id_embedding_mapping(x)
            x = x.reshape(-1, self.num_id_token * num_duotu, self.dim)
            latents = torch.cat((latents, x), dim=1)
            for i in range(5):
                vit_feature = getattr(self, f"mapping_{i}")(y[i])
                ctx_feature = torch.cat((x, vit_feature), dim=1)
                for attn, ff in self.layers[i * self.depth:(i + 1) * self.depth]:
                    latents = attn(ctx_feature, latents) + latents
                    latents = ff(latents) + latents
            latents = latents[:, :self.num_queries]
            latents = latents @ self.proj_out
            return latents

    _PULID_CLS = (PerceiverAttentionCA, PerceiverAttention, IDFormer)
    return _PULID_CLS


_STATE = {}


def _ensure_lib():
    if PULID_LIB not in sys.path:
        if not os.path.isdir(PULID_LIB):
            raise FileNotFoundError(
                f"PuLID 依赖库目录不存在：{PULID_LIB}（需预置 facexlib 与 "
                "eva_clip 源码包，见插件 docstring）")
        sys.path.insert(0, PULID_LIB)


def _load_adapter():
    """IDFormer + N×PerceiverAttentionCA（CPU 驻留，用时上卡）。"""
    if "adapter" in _STATE:
        return _STATE["adapter"]
    from safetensors.torch import load_file
    path = os.path.join(PULID_DIR, "pulid_flux_v0.9.1.safetensors")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"PuLID 适配器权重缺失：{path}")
    CA, _, IDFormer = _pulid_classes()
    sd = load_file(path)
    enc_sd = {k[len("pulid_encoder."):]: v for k, v in sd.items()
              if k.startswith("pulid_encoder.")}
    ca_sd = {k[len("pulid_ca."):]: v for k, v in sd.items()
             if k.startswith("pulid_ca.")}
    n_ca = 1 + max(int(k.split(".")[0]) for k in ca_sd)
    encoder = IDFormer()
    encoder.load_state_dict(enc_sd)
    cas = torch.nn.ModuleList([CA() for _ in range(n_ca)])
    cas.load_state_dict(ca_sd)
    encoder.eval()
    cas.eval()
    _STATE["adapter"] = (encoder, cas)
    print(f"[flux.pulid_encode] adapter loaded: IDFormer + {n_ca} CA "
          f"({os.path.getsize(path)/1e6:.0f}MB)", flush=True)
    return _STATE["adapter"]


def _load_eva():
    """EVA02-CLIP-L-14-336 视觉塔（CPU 驻留，用时上卡）。"""
    if "eva" in _STATE:
        return _STATE["eva"]
    _ensure_lib()
    from eva_clip import create_model_and_transforms
    from eva_clip.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
    ckpt = os.path.join(PULID_DIR, "EVA02_CLIP_L_336_psz14_s6B.pt")
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"EVA-CLIP 权重缺失：{ckpt}")
    model, _, _ = create_model_and_transforms(
        "EVA02-CLIP-L-14-336", ckpt, force_custom_clip=True)
    visual = model.visual
    del model  # 文本塔不需要
    mean = getattr(visual, "image_mean", OPENAI_DATASET_MEAN)
    std = getattr(visual, "image_std", OPENAI_DATASET_STD)
    if not isinstance(mean, (list, tuple)):
        mean = (mean,) * 3
    if not isinstance(std, (list, tuple)):
        std = (std,) * 3
    visual.eval()
    _STATE["eva"] = (visual, mean, std)
    print(f"[flux.pulid_encode] EVA02-CLIP-L-14-336 ready "
          f"({os.path.getsize(ckpt)/1e9:.2f}GB)", flush=True)
    return _STATE["eva"]


def _face_helper(device):
    if "helper" not in _STATE:
        _ensure_lib()
        from facexlib.parsing import init_parsing_model
        from facexlib.utils.face_restoration_helper import FaceRestoreHelper
        wdir = os.path.join(PULID_DIR, "facexlib")
        helper = FaceRestoreHelper(
            upscale_factor=1, face_size=512, crop_ratio=(1, 1),
            det_model="retinaface_resnet50", save_ext="png",
            device=device, model_rootpath=wdir)
        helper.face_parse = None
        helper.face_parse = init_parsing_model(
            model_name="bisenet", device=device, model_rootpath=wdir)
        _STATE["helper"] = helper
        print(f"[flux.pulid_encode] facexlib ready (weights={wdir})",
              flush=True)
    return _STATE["helper"]


def _face_app():
    if "app" not in _STATE:
        from insightface.app import FaceAnalysis
        home = os.environ.get("INSIGHTFACE_HOME", "/models/insightface")
        app = FaceAnalysis(name="antelopev2", root=home,
                           providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=-1, det_size=(640, 640))
        _STATE["app"] = app
        print(f"[flux.pulid_encode] insightface antelopev2 ready "
              f"(home={home})", flush=True)
    return _STATE["app"]


def _handler_ante():
    """glintr100 直取特征兜底（insightface 检测不到脸时，在对齐图上取）。"""
    if "handler" not in _STATE:
        import insightface
        home = os.environ.get("INSIGHTFACE_HOME", "/models/insightface")
        p = os.path.join(home, "models", "antelopev2", "glintr100.onnx")
        h = insightface.model_zoo.get_model(
            p, providers=["CPUExecutionProvider"])
        h.prepare(ctx_id=-1)
        _STATE["handler"] = h
    return _STATE["handler"]


def _img2tensor(img, bgr2rgb=True):
    import numpy as np
    if bgr2rgb:
        img = img[:, :, [2, 1, 0]]
    return torch.from_numpy(
        np.ascontiguousarray(img.transpose(2, 0, 1))).float()


def _to_gray(img):
    x = (0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3])
    return x.repeat(1, 3, 1, 1)


CLIP_VISION_DIR = os.environ.get("CLIP_VISION_DIR", "/models/clip_vision")


class ReduxImageEncoder(torch.nn.Module):
    def __init__(self, redux_dim=1152, txt_in_features=4096):
        super().__init__()
        self.redux_up = torch.nn.Linear(redux_dim, txt_in_features * 3)
        self.redux_down = torch.nn.Linear(txt_in_features * 3, txt_in_features)

    def forward(self, sigclip_embeds):
        return self.redux_down(
            torch.nn.functional.silu(self.redux_up(sigclip_embeds)))


def _register(key, obj, est_bytes, arch):
    models = _models()
    with models._lock:
        models._evict_if_needed(est_bytes)
        models._pipes[key] = obj
        models._archs[key] = arch
        models._sizes[key] = est_bytes
        models._last_used[key] = time.time()
    print(f"[flux-redux] registered '{key}' est={est_bytes/1e9:.2f}GB",
          flush=True)
    return obj


def _evict(key):
    models = _models()
    with models._lock:
        obj = models._pipes.pop(key, None)
        models._archs.pop(key, None)
        models._sizes.pop(key, None)
        models._last_used.pop(key, None)
    if obj is not None:
        del obj
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[flux-redux] evicted '{key}'", flush=True)


def _load_vision(name):
    """SigLIP 视觉编码器（transformers 格式目录，fp16 CPU 常驻）。"""
    key = f"flux-redux-vision:{name}"
    models = _models()
    with models._lock:
        hit = models._pipes.get(key)
    if hit is not None:
        return hit
    from transformers import SiglipImageProcessor, SiglipVisionModel
    d = os.path.join(CLIP_VISION_DIR, name)
    if not os.path.isdir(d):
        available = (sorted(os.listdir(CLIP_VISION_DIR))
                     if os.path.isdir(CLIP_VISION_DIR) else [])
        raise FileNotFoundError(
            f"flux.redux_apply: 缺 SigLIP 视觉编码器目录 {d}；"
            f"{CLIP_VISION_DIR} 现有: {available or '(empty)'}。"
            f"请放置 siglip-so400m-patch14-384 的 transformers 格式目录"
            f"（vision tower 即可）")
    t0 = time.time()
    model = SiglipVisionModel.from_pretrained(d, torch_dtype=torch.float16)
    model.eval()
    proc = SiglipImageProcessor.from_pretrained(d)
    bundle = {"model": model, "processor": proc}
    est = sum(p.numel() * 2 for p in model.parameters())
    print(f"[flux-redux] siglip loaded {time.time()-t0:.1f}s "
          f"est={est/1e9:.2f}GB", flush=True)
    _register(key, bundle, est, "SiglipVisionModel(fp16)")
    return bundle


def _load_reducer(name):
    """Redux 投影适配器（safetensors 单文件，fp16 CPU 常驻）。"""
    key = f"flux-redux-adapter:{name}"
    models = _models()
    with models._lock:
        hit = models._pipes.get(key)
    if hit is not None:
        return hit
    from safetensors.torch import load_file
    path = os.path.join(FLUX_DIR, name)
    if not os.path.isfile(path):
        available = (sorted(os.listdir(FLUX_DIR))
                     if os.path.isdir(FLUX_DIR) else [])
        raise FileNotFoundError(
            f"flux.redux_apply: 缺 Redux 适配器 {path}；"
            f"{FLUX_DIR} 现有: {available or '(empty)'}。"
            f"请放置 flux1-redux-dev.safetensors")
    t0 = time.time()
    sd = load_file(path)
    if "redux_down.weight" not in sd:
        raise ValueError(
            f"flux.redux_apply: {path} 不是 Redux 适配器"
            f"（缺 redux_down.weight，keys={sorted(sd)[:6]}...）")
    model = ReduxImageEncoder()
    model.load_state_dict(sd)
    del sd
    model = model.to(torch.float16).eval()
    est = sum(p.numel() * 2 for p in model.parameters())
    print(f"[flux-redux] reducer loaded {time.time()-t0:.1f}s "
          f"est={est/1e6:.0f}MB", flush=True)
    _register(key, model, est, "ReduxImageEncoder(fp16)")
    return model


def _register_flux_controlnet_load(registry):
    @registry.register(
        "flux.controlnet_load",
        inputs={"path": "STRING", "dtype": "STRING", "quantize": "STRING"},
        outputs={"controlnet": "MODEL", "info": "STRING"},
        description="FLUX ControlNet 加载（Union-Pro 多模态：depth=2/canny=0/"
                    "tile=1/pose=4 等）：/models/flux/<path>/ 目录装载为 fp16，"
                    "可再 int8 量化（16GB 内存机活命槽：3.3GB→1.7GB 常驻），"
                    "注册进 model_manager LRU（键 flux-cn:<path>:<量化>），"
                    "供 flux.mask_refine 的 controlnet 输入使用")
    def _op_flux_controlnet_load(path="cn-union-pro", dtype="fp16",
                                 quantize="int8"):
        from diffusers import FluxControlNetModel
    
        dt = str(dtype or "fp16").strip().lower()
        if dt not in _DTYPES:
            raise ValueError(f"flux.controlnet_load: dtype 需为 "
                             f"{sorted(_DTYPES)}，got {dtype!r}")
        qmode = str(quantize or "int8").strip().lower()
        if qmode in ("none", "fp16", "off", "0", "false"):
            qmode = "off"
        if qmode not in ("int8", "off"):
            raise ValueError(f"flux.controlnet_load: quantize 需为 int8/off，"
                             f"got {quantize!r}")
        key = f"flux-cn:{path}:{qmode}"
        models = _models()
        if key in models._pipes:
            return {"controlnet": models.get(key),
                    "info": f"cached {key}"}
    
        d = os.path.join(FLUX_DIR, path)
        cfg = os.path.join(d, "config.json")
        st = os.path.join(d, "diffusion_pytorch_model.safetensors")
        if not os.path.isfile(cfg) or not os.path.isfile(st):
            raise ValueError(
                f"flux.controlnet_load: {d}/ 下需有 config.json + "
                f"diffusion_pytorch_model.safetensors（当前缺失）")
        t0 = time.time()
        file_dts, params = _header_dtypes(st)
        # 始终按请求 dtype（默认 fp16）装载：bf16 原盘会在装载时逐张量转
        # fp16（无全量双缓冲）。不要为省峰值改走 bf16 原生装载再量化——
        # exec 1061 实证该路径产出的 int8 CN 参与采样后蒙版区全黑（玩具
        # Linear 实验测不出，真实 FluxControlNetModel 上炸）；装载峰值应由
        # 流水线排布解决（CNLoad 排在 UnetLoad 前，6.6+1.5GB 足够安全）。
        load_dt = _DTYPES[dt]
        cn = FluxControlNetModel.from_pretrained(d, torch_dtype=load_dt)
        # 常驻估算按参数量推导（原公式 est=size*0.27 误把 bf16 原盘当 fp32，
        # 实估 1.7GB 而真实 int8 常驻 ~3.6GB——低估 2x 会让 LRU 超收，
        # 16GB 盒上直接 OOM）。int8≈1B/参+scale 元数据，fp16=2B/参。
        est = int(params * 2) if params else os.path.getsize(st)
        if qmode == "int8":
            try:
                from optimum.quanto import freeze, qint8, quantize as _q
                _q(cn, weights=qint8)
                freeze(cn)
                print("[flux.controlnet_load] int8 量化完成", flush=True)
                est = int(params * 1.1) if params else int(est * 0.55)
            except Exception as e:
                print(f"[flux.controlnet_load] int8 量化失败，退回 fp16: {e}",
                      flush=True)
        with models._lock:
            models._evict_if_needed(est)
            models._pipes[key] = cn
            models._archs[key] = "FluxControlNetModel"
            models._sizes[key] = est
            models._last_used[key] = time.time()
        info = (f"{path} dtype={dt} quantize={qmode} "
                f"est={est/1e9:.1f}GB ({time.time()-t0:.1f}s)")
        print(f"[flux.controlnet_load] registered '{key}' {info}", flush=True)
        return {"controlnet": cn, "info": info}


def _register_flux_lora_load(registry):
    @registry.register(
        "flux.lora_apply",
        inputs={"model": "MODEL", "lora": "STRING", "strength": "FLOAT"},
        outputs={"model": "MODEL", "info": "STRING"},
        description="FLUX LoRA 挂载：给 flux.unet_load 的 MODEL（GGUF "
                    "transformer）挂 LoRA 增量补丁（PEFT，可多次叠加不同 "
                    "adapter；同名重挂先卸再载）。lora 为 LORAS_DIR 下文件名"
                    "（可省略扩展名），strength 默认 1.0、0=停用")
    def _op_flux_lora_apply(model, lora, strength=1.0):
        from app.main import models  # 惰性导入：插件扫描时 app.main 尚在初始化
        from diffusers import FluxPipeline
    
        if type(model).__name__ != "FluxTransformer2DModel":
            raise ValueError(
                "flux.lora_apply: model 需为 flux.unet_load 的输出 "
                f"（当前 {type(model).__name__}）")
    
        path, lora_name = models.resolve_lora(lora)
        adapter = lora_name.replace(" ", "_")
        strength = float(strength)
        t0 = time.time()
    
        # 同名 adapter 已挂：先卸再载（换强度/同路径换文件都走这里，幂等）
        applied = getattr(model, "_flux_lora_adapters", None)
        if applied is None:
            applied = {}
            model._flux_lora_adapters = applied
        if adapter in applied:
            try:
                model.delete_adapters(adapter)
            except Exception as e:
                print(f"[flux.lora_apply] delete_adapters({adapter}) warn: {e}",
                      flush=True)
            applied.pop(adapter, None)
    
        # 轻量 FluxPipeline 壳：仅借用 transformer 引用，复用 diffusers 的
        # LoRA 键名转换/PEFT 注入；壳销毁不影响 transformer 本体上的补丁
        pipe = FluxPipeline(scheduler=None, vae=None, text_encoder=None,
                            tokenizer=None, text_encoder_2=None,
                            tokenizer_2=None, transformer=model)
        try:
            pipe.load_lora_weights(os.path.dirname(path) or ".",
                                   weight_name=os.path.basename(path),
                                   adapter_name=adapter)
            pipe.set_adapters([adapter], [strength])
        finally:
            pipe.transformer = None
            del pipe
    
        applied[adapter] = strength
        info = (f"adapter={adapter} strength={strength} "
                f"file={os.path.basename(path)} "
                f"({os.path.getsize(path)/1e6:.1f}MB) "
                f"{time.time()-t0:.1f}s total_adapters={len(applied)}")
        print(f"[flux.lora_apply] {info}", flush=True)
        return {"model": model, "info": info}


def _register_flux_mask_refine(registry):
    @registry.register(
        "flux.mask_refine",
        inputs={
            "model": "MODEL",
            "vae": "VAE",
            "cond": "COND",
            "image": "IMAGE",
            "mask": "IMAGE",
            "padding": "FLOAT",
            "denoise": "FLOAT",
            "steps": "INT",
            "guidance": "FLOAT",
            "seed": "INT",
            "guide_size": "INT",
            "feather": "INT",
            "pipeline_mode": "STRING",
            "attention_slicing": "STRING",
            "cpu_offload": "STRING",
            "controlnet": "MODEL",
            "control_image": "IMAGE",
            "controlnet_scale": "FLOAT",
            "control_mode": "INT",
            "vae_slicing": "BOOL",
            "vae_tiling": "BOOL"
        },
        outputs={"image": "IMAGE"},
        description="FLUX 蒙版局部重绘：根据输入的蒙版外接框外扩裁剪 → 放大到 guide_size → "
                    "FLUX img2img 重绘 → 结合蒙版与边缘羽化无缝贴回原图。"
    )
    def _op_flux_mask_refine(model, vae, cond, image, mask, padding=0.3,
                             denoise=0.8, steps=8, guidance=0.0, seed=-1,
                             guide_size=768, feather=16,
                             pipeline_mode="img2img",
                             attention_slicing="off", cpu_offload="off",
                             vae_slicing=False, vae_tiling=False,
                             controlnet=None, control_image=None,
                             controlnet_scale=0.7, control_mode=2):
        from diffusers import FluxImg2ImgPipeline
        from PIL import Image, ImageDraw, ImageFilter
        import numpy as np
    
        if type(model).__name__ != "FluxTransformer2DModel":
            raise ValueError("flux.mask_refine: model 需为 flux.unet_load 输出")
        if not isinstance(cond, dict) or "prompt_embeds" not in cond:
            raise ValueError("flux.mask_refine: cond 需为 flux.encode 输出")
        if not torch.cuda.is_available():
            raise ValueError("flux.mask_refine 需要 CUDA")
    
        seed = int(seed) if int(seed) >= 0 else random.randint(0, 2**32 - 1)
        steps = int(steps)
        job = execution.current()
        rec = preview.recorder_for(job.id, 1) if job else None
    
        # 确保 mask 为灰度模式（L）且尺寸与原图一致
        mask_l = mask.convert("L")
        if mask_l.size != image.size:
            mask_l = mask_l.resize(image.size, Image.Resampling.LANCZOS)
    
        # 寻找蒙版外接框 (bbox)
        mask_binary = mask_l.point(lambda p: 255 if p > 128 else 0)
        bbox = mask_binary.getbbox()
    
        if bbox is None:
            print("[flux.mask_refine] empty mask, no area to refine", flush=True)
            if job:
                job.set_progress(1, 1)
            return {"image": image}
    
        W, H = image.size
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        px, py = bw * float(padding), bh * float(padding)
    
        cx1, cy1 = max(0, int(x1 - px)), max(0, int(y1 - py))
        cx2, cy2 = min(W, int(x2 + px)), min(H, int(y2 + py))
    
        if cx2 - cx1 < 32 or cy2 - cy1 < 32:
            print(f"[flux.mask_refine] crop region too small ({cx2-cx1}x{cy2-cy1}), return orig",
                  flush=True)
            if job:
                job.set_progress(1, 1)
            return {"image": image}
    
        crop_img = image.crop((cx1, cy1, cx2, cy2))
        crop_mask = mask_l.crop((cx1, cy1, cx2, cy2))
    
        scale = float(guide_size) / min(crop_img.size)
        tw = max(64, round(crop_img.width * scale) // 16 * 16)
        th = max(64, round(crop_img.height * scale) // 16 * 16)
        crop_img_big = crop_img.resize((tw, th), Image.Resampling.LANCZOS)
        crop_mask_big = crop_mask.resize((tw, th), Image.Resampling.NEAREST)
    
        if rec:
            dbg = image.copy()
            d = ImageDraw.Draw(dbg)
            d.rectangle([cx1, cy1, cx2, cy2], outline=(34, 211, 238), width=3)
            rec.push_pil(_small(dbg), 0.0)
    
        t0 = time.time()
    
        level = _profile_level()
        prof = _Profiler(level, steps, guide_size) if level >= 1 else None
        if prof:
            print(f"[flux.mask_refine] PROFILE level={level} ON "
                  f"(steps={steps} guide_size={guide_size})", flush=True)
            prof.patch(model)
    
        vae_slicing = _as_bool(vae_slicing)
        vae_tiling = _as_bool(vae_tiling)
        offload_mode = str(cpu_offload or "auto").strip().lower()
        pipe_mode = str(pipeline_mode or "img2img").strip().lower()
        # Fill 权重（x_embedder in_channels=384，蒙版+被遮图拼输入）必须走
        # 专属 FluxFillPipeline：FluxInpaintPipeline 按 in_channels//4 推
        # latent 通道数，384//4=96 ≠ VAE 16 通道直接 shape mismatch（exec 1015）
        _tr_in_ch = int(getattr(getattr(model, "config", None),
                                "in_channels", 64) or 64)
        if _tr_in_ch >= 384:
            try:
                from diffusers import FluxFillPipeline
            except ImportError as e:
                raise RuntimeError(
                    "flux.mask_refine: Fill 权重需要 diffusers 的 "
                    "FluxFillPipeline（0.32+），当前环境无该类") from e
            pipe_cls = FluxFillPipeline
            pipe_mode = "fill"
        elif pipe_mode == "inpaint":
            try:
                from diffusers import FluxInpaintPipeline
            except ImportError as e:
                raise RuntimeError(
                    "flux.mask_refine: 当前 diffusers 无 FluxInpaintPipeline，"
                    "无法使用 pipeline_mode=inpaint") from e
            pipe_cls = FluxInpaintPipeline
        elif pipe_mode in ("img2img", "i2i"):
            pipe_mode = "img2img"
            pipe_cls = FluxImg2ImgPipeline
        else:
            raise ValueError(
                f"flux.mask_refine: pipeline_mode 需为 img2img|inpaint，got {pipeline_mode!r}")
    
        i2i = pipe_cls(
            scheduler=_fresh_scheduler(), vae=vae, text_encoder=None,
            tokenizer=None, text_encoder_2=None, tokenizer_2=None,
            transformer=model)
        i2i.set_progress_bar_config(disable=True)
    
        # CN 路径不走 accelerate offload → transformer 初始在 CPU，
        # 而 _execution_device 无钩子时回退到 self.device（读 transformer
        # 所在设备）→ 管道会把 prepare 的图像张量放到 CPU，与 GPU 上的 VAE
        # 冲突（exec 1036 设备不匹配报错）。动态子类把执行设备钉在 cuda：
        if controlnet is not None and control_image is not None:
            class _ExecDevCuda(type(i2i)):
                @property
                def _execution_device(self):
                    return torch.device("cuda")
            i2i.__class__ = _ExecDevCuda
    
        # ---- ControlNet（可选）：全图深度/线稿裁同一 box → VAE encode → pack ----
        # 锁体型轮廓用：denoise=1.0 时 Fill 对蒙版内部完全自由重绘，体型只有
        # Redux 外观锚（压不住围度，exec 1020/1024 实测臀部窄了 ~18%）。
        # CN 残差注入走下方 model.forward 外包，每步 CN 与 transformer 分时上卡。
        cn_enabled = controlnet is not None and control_image is not None
        cn_packed = None
        cn_mode_t = None
        if cn_enabled:
            try:
                print(f"[flux.mask_refine] cn-prep: free="
                      f"{torch.cuda.mem_get_info()[0]/1e9:.1f}GB", flush=True)
                cn_img = control_image.convert("RGB").crop((cx1, cy1, cx2, cy2)) \
                    .resize((tw, th), Image.Resampling.LANCZOS)
                cn_t = torch.from_numpy(
                    np.array(cn_img, dtype=np.float32) / 127.5 - 1.0
                ).permute(2, 0, 1).unsqueeze(0)
                # 模型可能从上轮常驻在卡上，先让位；VAE encode 完即下卡
                model.to("cpu")
                torch.cuda.empty_cache()
                print(f"[flux.mask_refine] cn-prep: model->cpu 后 free="
                      f"{torch.cuda.mem_get_info()[0]/1e9:.1f}GB", flush=True)
                # vae_tiling 设置在下方才生效——CN prep 先按本执行参数显式开
                if _as_bool(vae_tiling):
                    if hasattr(vae, "enable_tiling"): vae.enable_tiling()
                if _as_bool(vae_slicing):
                    if hasattr(vae, "enable_slicing"): vae.enable_slicing()
                vae.to("cuda")
                with torch.no_grad():
                    cl = vae.encode(cn_t.to("cuda", vae.dtype)).latent_dist.mode()
                    cl = (cl - vae.config.shift_factor) * vae.config.scaling_factor
                    print(f"[flux.mask_refine] cn-prep: vae latents "
                          f"{tuple(cl.shape)} free="
                          f"{torch.cuda.mem_get_info()[0]/1e9:.1f}GB", flush=True)
                    cn_packed = i2i._pack_latents(cl, 1, cl.shape[1],
                                                  th // 8, tw // 8)
                # 注意：VAE 必须留在 GPU！Fill 管道的 prepare_latents 紧接着
                # 还要 encode 裁剪图+蒙版图，VAE 在 CPU 上跑 tiled_encode
                # 是 4 核软算几十分钟（exec 1035 卡 74min 的元凶）。
                # transformer 此时已在 CPU，显存富余，VAE 留卡无冲突。
                cn_mode_t = torch.tensor([[int(control_mode)]], device="cuda",
                                         dtype=torch.long)
                print(f"[flux.mask_refine] controlnet ON mode={int(control_mode)} "
                      f"scale={float(controlnet_scale)} cond_packed="
                      f"{tuple(cn_packed.shape)}", flush=True)
            except Exception:
                import traceback
                traceback.print_exc()  # 落容器日志（job error 只带一句）
                raise
    
        # ---- 显存策略解析 ----
        # auto（推荐默认）：按物理显存自选——装得下就全驻留零搬运，装不下
        # 就走手工时刻表（CN 场景）/ accelerate model offload（非 CN 场景）。
        # dance：CN⇄transformer 每步手工轮换（8GB 卡 CN 场景唯一活路；
        # accelerate 钩子是懒卸载且与 GGUF 量化权重不兼容，exec 1030/1033
        # 两次实测必 OOM）。off：全驻留（大显存卡）。
        if offload_mode == "auto":
            _total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            if cn_enabled:
                # 全驻留需求：Fill 6.8 + CN(≤3.3) + VAE 0.4 + 激活余量 ~2.5
                offload_mode = "off" if _total_gb >= 13 else "dance"
            else:
                offload_mode = "off" if _total_gb >= 10 else "model"
            print(f"[flux.mask_refine] cpu_offload=auto → {offload_mode} "
                  f"(vram={_total_gb:.1f}GB)", flush=True)
        if cn_enabled and offload_mode in ("model", "cpu", "on", "true", "1"):
            # CN + accelerate offload 语义统一落到手工 dance（见上注释）
            print(f"[flux.mask_refine] CN 场景 {offload_mode} → dance",
                  flush=True)
            offload_mode = "dance"
        if offload_mode in ("model", "cpu", "on", "true", "1"):
            i2i.enable_model_cpu_offload()
        elif offload_mode in ("sequential", "seq"):
            if cn_enabled:
                raise ValueError("flux.mask_refine: CN 路径不支持 sequential")
            i2i.enable_sequential_cpu_offload()
        elif offload_mode in ("off", "0", "false", "none"):
            model.to("cuda")
            vae.to("cuda")
            torch.cuda.empty_cache()
        elif offload_mode != "dance":
            raise ValueError(f"flux.mask_refine: cpu_offload 需为 auto/dance/"
                             f"model/sequential/off，got {cpu_offload!r}")
    
        # VAE 切片/分块不改变数学语义，只降低大裁剪区 decode 峰值。
        attn_mode = str(attention_slicing or "off").strip().lower()
        if attn_mode not in ("", "off", "none", "0", "false"):
            i2i.enable_attention_slicing("auto" if attn_mode == "auto" else attn_mode)
        if vae_slicing:
            if hasattr(i2i, "enable_vae_slicing"):
                i2i.enable_vae_slicing()
            elif hasattr(i2i.vae, "enable_slicing"):
                i2i.vae.enable_slicing()
        if vae_tiling:
            if hasattr(i2i, "enable_vae_tiling"):
                i2i.enable_vae_tiling()
            elif hasattr(i2i.vae, "enable_tiling"):
                i2i.vae.enable_tiling()
        print(f"[flux.mask_refine] crop -> {tw}x{th} guide={guide_size} "
              f"steps={steps} denoise={denoise} mode={pipe_mode} "
              f"attn={attn_mode} cpu_offload={offload_mode} "
              f"vae_slice={vae_slicing} vae_tile={vae_tiling}", flush=True)
    
        # ---- ControlNet 残差注入：外包 transformer.forward ----
        # 每步：CN 上卡前向（offload 模式下 transformer 在 CPU/meta，不撞显存）
        # → CN 下卡 → 原 forward（offload 钩子上卡 transformer）。Fill 的
        # hidden_states 前 64 通道即含噪 latents（diffusers concat 顺序
        # [latents64, masked_img64, mask256]），切出来喂 CN；非 Fill 直接整体。
        orig_fwd = None
        if cn_enabled:
            _dance = (offload_mode == "dance")
            orig_fwd = model.forward  # 纯 forward（CN 路径未挂 accelerate 钩子）
            _cn = controlnet
            # int8 量化后首参可能是 QTensor（dtype=int8），必须挑浮点参定计算精度
            _cn_dtype = next((p.dtype for p in _cn.parameters()
                              if p.is_floating_point()), torch.float16)
            _cn_scale = float(controlnet_scale)
            _guidance_val = float(guidance)
            _total_steps = int(steps)
            _step_no = [0]
            if _dance:
                # 手工时刻表初始态：transformer 从 CPU 起步（CN 先行）
                model.to("cpu")
            else:
                # 全驻留：CN 一次性上卡，wrapper 不再做设备搬运
                _cn.to("cuda")
                torch.cuda.empty_cache()
    
            def _fwd_with_cn(*args, **kwargs):
                hs = kwargs.get("hidden_states")
                if hs is None and args:
                    hs = args[0]
                noisy = hs[..., :64] if hs.shape[-1] >= 384 else hs
                # Fill 模型的 config guidance_embeds=false（dev 底 config 遗留，
                # guidance_embedder 权重未用）→ 管道不传 guidance；但 CN 的
                # config guidance_embeds=true，time_text_embed 必吃三项
                # → 缺省时用节点 guidance 参数合成
                g = kwargs.get("guidance")
                if g is None:
                    g = torch.full((hs.shape[0],), _guidance_val,
                                   device="cuda", dtype=torch.float32)
                _step_no[0] += 1
                if _dance:
                    # 手工时刻表（每步）：transformer 下卡 → CN 上卡算残差 →
                    # CN 下卡 → transformer 上卡跑本体 → 留在卡上（下步开头
                    # 再挪）。PCIe 来回 ~4s/步，换 8GB 卡确定性不 OOM。
                    # 第 1 步时 prepare 相位（VAE encode）已结束：VAE 下卡腾地方
                    if _step_no[0] == 1:
                        try:
                            if next(vae.parameters()).device.type == "cuda":
                                vae.to("cpu")
                        except Exception:
                            pass
                    if next(model.parameters()).device.type == "cuda":
                        model.to("cpu")
                        torch.cuda.empty_cache()
                    _cn.to("cuda")
                with torch.no_grad():
                    cn_bs, cn_ss = _cn(
                        hidden_states=noisy.to(_cn_dtype),
                        controlnet_cond=cn_packed.to("cuda", _cn_dtype),
                        controlnet_mode=cn_mode_t,
                        conditioning_scale=_cn_scale,
                        encoder_hidden_states=kwargs["encoder_hidden_states"].to(_cn_dtype),
                        pooled_projections=kwargs["pooled_projections"].to(_cn_dtype),
                        timestep=kwargs["timestep"],
                        img_ids=kwargs["img_ids"],
                        txt_ids=kwargs["txt_ids"],
                        guidance=g,
                        return_dict=False)
                if _dance:
                    _cn.to("cpu")
                    torch.cuda.empty_cache()
                    model.to("cuda")
                kwargs["controlnet_block_samples"] = \
                    [t.to(hs.dtype) for t in cn_bs]
                kwargs["controlnet_single_block_samples"] = \
                    [t.to(hs.dtype) for t in cn_ss]
                out = orig_fwd(*args, **kwargs)
                # 末步（仅 dance）：transformer 下卡、VAE 回卡准备 decode
                if _dance and _step_no[0] >= _total_steps:
                    model.to("cpu")
                    torch.cuda.empty_cache()
                    try:
                        vae.to("cuda")
                    except Exception:
                        pass
                return out
    
            model.forward = _fwd_with_cn
    
        pe = cond["prompt_embeds"].to("cuda", model.dtype)
        pooled = cond["pooled"].to("cuda", model.dtype)
    
        def _cb(p, si, t, kw):
            execution.check_cancelled()
            if job:
                job.set_progress(si + 1, steps)
            if prof:
                prof.tick()
            return kw
    
        i2i_prof = prof.profiler() if prof else None
        if i2i_prof:
            i2i_prof.__enter__()
        ev0 = torch.cuda.Event(enable_timing=True) if prof else None
        if ev0:
            ev0.record()
        if prof:
            prof.start()
        call_kw = dict(
            prompt_embeds=pe, pooled_prompt_embeds=pooled,
            image=crop_img_big, strength=float(denoise),
            # 必传！缺省 height/width 时管道按 default_sample_size(128)*8=1024
            # 跑方图，蒙版条件被横向压扁→模型按“胖子”生成→贴回纵向拉伸后
            # 体型窄 ~18%（exec 1020/1024）；同时 CN cond 与 latents 尺寸错位
            # （exec 1027 的 4096 vs 2400）。传入裁剪区真实尺寸后两者皆愈。
            height=th, width=tw,
            num_inference_steps=steps, guidance_scale=float(guidance),
            generator=torch.Generator("cpu").manual_seed(seed),
            callback_on_step_end=_cb,
            callback_on_step_end_tensor_inputs=[],
        )
        if pipe_mode in ("inpaint", "fill"):
            call_kw["mask_image"] = crop_mask_big
        try:
            refined_big = i2i(**call_kw).images[0]
        except Exception:
            import traceback
            traceback.print_exc()  # 落容器日志，便于定位（job error 只带一句）
            raise
        finally:
            if orig_fwd is not None:
                model.forward = orig_fwd
            # 清干净 accelerate offload 钩子：不清理则异常中断时 transformer
            # 卡在 GPU 上且带钩子（后绩 .to() 静默失效，下轮 cn-prep OOM）
            try:
                i2i.maybe_free_model_hooks()
            except Exception:
                pass
        gpu_total = 0.0
        if ev0:
            ev1 = torch.cuda.Event(enable_timing=True)
            ev1.record()
            torch.cuda.synchronize()
            gpu_total = ev0.elapsed_time(ev1) / 1000.0
        if prof:
            prof.close_profiler()
    
        refined = refined_big.resize(crop_img.size, Image.Resampling.LANCZOS)
    
        feather_val = int(feather)
        border_mask = Image.new("L", crop_img.size, 0)
        if feather_val > 0 and crop_img.width > 2 * feather_val and crop_img.height > 2 * feather_val:
            ImageDraw.Draw(border_mask).rectangle(
                [feather_val, feather_val, crop_img.width - feather_val, crop_img.height - feather_val],
                fill=255
            )
            border_mask = border_mask.filter(ImageFilter.GaussianBlur(feather_val / 2))
        else:
            border_mask = Image.new("L", crop_img.size, 255)
    
        m1 = np.array(crop_mask, dtype=np.float32) / 255.0
        m2 = np.array(border_mask, dtype=np.float32) / 255.0
        paste_m = np.clip(m1 * m2 * 255.0, 0, 255).astype(np.uint8)
        paste_mask = Image.fromarray(paste_m, mode="L")
    
        out_img = image.copy()
        out_img.paste(refined, (cx1, cy1), paste_mask)
    
        if job:
            job.set_progress(1, 1)
        if rec:
            rec.push_pil(_small(out_img), 1.0)
    
        print(f"[flux.mask_refine] crop ({cx1},{cy1},{cx2},{cy2}) -> {tw}x{th} "
              f"denoise={denoise} steps={steps} ({time.time()-t0:.1f}s)",
              flush=True)
    
        if prof:
            rep = prof.report(gpu_total, f"{tw}x{th}")
            print(rep, flush=True)
            prof.unpatch()
            if job:                 # 最后塞入（set_progress 会重置 progress dict）
                job.progress["profile"] = rep
    
        return {"image": out_img}


def _register_flux_pulid_face(registry):
    @registry.register(
        "flux.pulid_encode",
        inputs={"image": "IMAGE", "face_index": "INT"},
        outputs={"pulid": "FACE", "info": "STRING"},
        description="FLUX PuLID 人脸身份编码（PuLID-FLUX v0.9.1 移植）："
                    "insightface 取 ArcFace 特征 + facexlib 对齐/bisenet 抠脸 "
                    "+ EVA-CLIP 编码 → IDFormer 融合出 id_embedding，连同 20 个 "
                    "PerceiverAttentionCA 打包为 FACE 对象，供 flux.sample 的 "
                    "pulid 输入做身份注入（文本仍主导画面，仅锁定人脸）。"
                    "face_index：-1=最大脸（默认），0..N-1=按面积降序第 N 张")
    def _op_flux_pulid_encode(image, face_index=-1):
        import cv2
        import numpy as np
        from PIL import Image
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms.functional import normalize, resize
    
        if not isinstance(image, Image.Image):
            raise ValueError("flux.pulid_encode: image 需为单张 PIL 图像，"
                             f"got {type(image).__name__}")
        if not torch.cuda.is_available():
            raise ValueError("flux.pulid_encode 需要 CUDA（EVA/IDFormer 上卡）")
        t0 = time.time()
        dev = "cuda"
        wdtype = torch.bfloat16
    
        # 相位切换：transformer 回 CPU 腾 VRAM
        _move_transformers("cpu")
    
        np_rgb = np.asarray(image.convert("RGB"))
        image_bgr = cv2.cvtColor(np_rgb, cv2.COLOR_RGB2BGR)
    
        # 1) insightface antelopev2 身份特征（CPU/onnxruntime）
        app = _face_app()
        face_info = app.get(image_bgr)
        id_ante_embedding = None
        if face_info:
            face_info = sorted(
                face_info,
                key=lambda x: (x["bbox"][2] - x["bbox"][0])
                * (x["bbox"][3] - x["bbox"][1]))
            fi = int(face_index)
            pick = face_info[-1] if fi < 0 else (
                face_info[fi] if fi < len(face_info) else face_info[-1])
            id_ante_embedding = pick["embedding"]
            print(f"[flux.pulid_encode] insightface 检出 {len(face_info)} 张脸，"
                  f"选用 bbox={pick['bbox'].astype(int).tolist()}", flush=True)
    
        # 2) facexlib 对齐 512x512
        helper = _face_helper(dev)
        helper.clean_all()
        helper.read_image(image_bgr)
        helper.get_face_landmarks_5(only_center_face=True)
        helper.align_warp_face()
        if not helper.cropped_faces:
            raise RuntimeError("facexlib 人脸对齐失败（未检出人脸）")
        align_face = helper.cropped_faces[0]
        if id_ante_embedding is None:
            print("[flux.pulid_encode] insightface 未检出，glintr100 兜底",
                  flush=True)
            id_ante_embedding = _handler_ante().get_feat(align_face)
    
        id_ante_embedding = torch.from_numpy(id_ante_embedding).to(dev, wdtype)
        if id_ante_embedding.ndim == 1:
            id_ante_embedding = id_ante_embedding.unsqueeze(0)
    
        # 3) bisenet 解析抠脸（背景置白 + 面部转灰）
        inp = _img2tensor(align_face, bgr2rgb=True).unsqueeze(0) / 255.0
        inp = inp.to(dev)
        with torch.no_grad():
            parsing_out = helper.face_parse(
                normalize(inp, [0.485, 0.456, 0.406],
                          [0.229, 0.224, 0.225]))[0]
        parsing_out = parsing_out.argmax(dim=1, keepdim=True)
        bg_label = [0, 16, 18, 7, 8, 9, 14, 15]
        bg = sum(parsing_out == i for i in bg_label).bool()
        white_image = torch.ones_like(inp)
        face_features_image = torch.where(bg, white_image, _to_gray(inp))
    
        # 4) EVA-CLIP 编码
        visual, mean, std = _load_eva()
        visual.to(dev, wdtype)
        face_features_image = resize(face_features_image,
                                     visual.image_size,
                                     InterpolationMode.BICUBIC)
        face_features_image = normalize(face_features_image, mean, std)
        with torch.no_grad():
            id_cond_vit, id_vit_hidden = visual(
                face_features_image.to(wdtype),
                return_all_features=False, return_hidden=True, shuffle=False)
        visual.to("cpu")
        id_cond_vit_norm = torch.norm(id_cond_vit, 2, 1, True)
        id_cond_vit = torch.div(id_cond_vit, id_cond_vit_norm)
    
        # 5) IDFormer 融合
        encoder, cas = _load_adapter()
        encoder.to(dev, wdtype)
        id_cond = torch.cat([id_ante_embedding, id_cond_vit], dim=-1)
        id_vit_hidden = [h.to(dev, wdtype) for h in id_vit_hidden]
        with torch.no_grad():
            id_embedding = encoder(id_cond, id_vit_hidden)
        encoder.to("cpu")
    
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    
        info = (f"{time.time()-t0:.1f}s id_embedding={tuple(id_embedding.shape)} "
                f"ca={len(cas)} face={'insightface' if face_info else 'glintr100'}")
        print(f"[flux.pulid_encode] {info}", flush=True)
        return {"pulid": {"id_embedding": id_embedding.float().cpu(),
                          "ca": cas},
                "info": info}


def _register_flux_redux_apply(registry):
    @registry.register(
        "flux.redux_apply",
        inputs={"cond": "COND", "image": "IMAGE", "strength": "FLOAT",
                "reducer": "STRING", "vision": "STRING", "release": "INT"},
        outputs={"cond": "COND", "info": "STRING"},
        description="FLUX Redux 参考图注入（对标 ComfyUI Load Style Model + "
                    "Apply Style Model）：SigLIP 编码参考图 → Redux 适配器投影 "
                    "729 token → 拼到文本 COND 序列前（strength 乘性缩放，"
                    "pooled 不变）。输出接 flux-sampler 的 cond。"
                    "编码相位：transformer 搬回 CPU → SigLIP+适配器上卡 → "
                    "编码 → 回 CPU 驻留（release=1 直接淘汰）")
    def _op_flux_redux_apply(cond, image, strength=1.0,
                             reducer="flux1-redux-dev.safetensors",
                             vision="siglip-so400m-patch14-384", release=0):
        if not (isinstance(cond, dict) and "prompt_embeds" in cond):
            raise ValueError("flux.redux_apply: cond 需为 flux.encode 的输出")
        if not torch.cuda.is_available():
            raise ValueError("flux.redux_apply 需要 CUDA（SigLIP 编码上卡）")
        t0 = time.time()
        # 相位切换：transformer 回 CPU 腾 VRAM，SigLIP+适配器上卡
        _move_transformers("cpu")
        vb = _load_vision(vision)
        rd = _load_reducer(reducer)
        vb["model"].to("cuda")
        rd.to("cuda")
    
        images = image if isinstance(image, list) else [image]
        px = vb["processor"](images=images, return_tensors="pt") \
            .pixel_values.to("cuda", torch.float16)
        with torch.no_grad():
            hidden = vb["model"](pixel_values=px).last_hidden_state
            proj = rd(hidden) * float(strength)
    
        pe = cond["prompt_embeds"]
        new_pe = torch.cat([proj.float().cpu(), pe.float().cpu()], dim=1)
        pooled = cond["pooled"]
    
        vb["model"].to("cpu")
        rd.to("cpu")
        if int(release):
            _evict(f"flux-redux-vision:{vision}")
            _evict(f"flux-redux-adapter:{reducer}")
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    
        info = (f"{time.time()-t0:.1f}s siglip={tuple(hidden.shape)} "
                f"redux={tuple(proj.shape)} strength={strength} "
                f"pe {tuple(pe.shape)} -> {tuple(new_pe.shape)}")
        print(f"[flux.redux_apply] {info}", flush=True)
        return {"cond": {"prompt_embeds": new_pe, "pooled": pooled},
                "info": info}


def register(registry):
    registry = _VersionedRegistry(registry, OP_VERSION)
    _register_flux_controlnet_load(registry)
    _register_flux_lora_load(registry)
    _register_flux_mask_refine(registry)
    _register_flux_pulid_face(registry)
    _register_flux_redux_apply(registry)

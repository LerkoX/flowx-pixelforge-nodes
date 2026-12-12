"""tripo_sr 族：从节点裸名 server_op.py 收编（服务端双重守卫要求）。
成员节点：tripo-sr。
"""


# --- F1 族版本化（dev-plan §47）：算子身份 = 实现内容 ------------------------
# 注册名统一改写为 "<基名>@<OP_VERSION>"（族内 register() 调用不用改），
# OP_VERSION 由 nodes/_tools/sync-common.py 依本文件内容自动改写（幂等），禁止手改。
OP_VERSION = "2a62e25679e4"
OP_FAMILY = "tripo_sr"  # 必须等于本文件 stem（gate J 校验）；落盘名 <OP_FAMILY>_<OP_VERSION>.py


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
import sys
import threading


_TRIPOSR_DIR = os.environ.get("TRIPOSR_DIR", "/models/triposr")


_TSR_SRC = os.environ.get("TSR_SRC", "/opt/triposr")


_model = None


_lock = threading.Lock()


def _load_model():
    global _model
    with _lock:
        if _model is None:
            # DINOv2 图像编码器经 transformers 从 HF 下载（~1GB），HF_HOME 指到
            # bind-mount 持久化，防容器重建后重复下载；必须在 import 前设置。
            os.environ.setdefault("HF_HOME", "/models/hf")
            # rembg 首次用会下载 u2net 权重（~170MB），同样落 bind-mount
            os.environ.setdefault("U2NET_HOME", "/models/u2net")
            if _TSR_SRC not in sys.path:
                sys.path.insert(0, _TSR_SRC)
            import torch
            from tsr.system import TSR
            m = TSR.from_pretrained(_TRIPOSR_DIR, "config.yaml", "model.ckpt")
            _model = m.half().cuda()
            print("[mesh.triposr] TripoSR loaded (fp16/cuda)", flush=True)
    return _model


def _release():
    global _model
    with _lock:
        _model = None
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def register_routes(add_route):
    """契约 v2：MESH 对象的下载端点（节点包自带，服务端核心不动）。

    store 在请求时才 import（插件在 main 装配期加载，顶层 import 会撞循环导入）。
    """
    def download(oid: str):
        from fastapi import HTTPException
        from fastapi.responses import Response
        from app.main import store
        try:
            entry = store.get(oid, "MESH")
        except KeyError:
            raise HTTPException(status_code=404,
                                detail=f"mesh '{oid}' not found (expired?)")
        data = entry["data"]
        if isinstance(data, str):
            data = data.encode("utf-8")
        is_glb = data[:4] == b"glTF"
        ct = "model/gltf-binary" if is_glb else "text/plain; charset=utf-8"
        ext = ".glb" if is_glb else ".obj"
        return Response(
            content=data, media_type=ct,
            headers={"Content-Disposition":
                     f'attachment; filename="mesh_{oid[:8]}{ext}"'})

    add_route("/ext/meshes/{oid}", download)


def _register_tripo_sr(registry):
    @registry.register(
        "mesh.triposr",
        inputs={"image": "IMAGE", "foreground_ratio": "FLOAT",
                "mc_resolution": "INT", "format": "STRING", "vram": "STRING"},
        outputs={"mesh": "MESH", "num_vertices": "INT", "num_faces": "INT",
                 "format": "STRING"},
        description="TripoSR 单图 3D 重建（IMAGE -> MESH）。"
                    "foreground_ratio=前景占比(0.85)；mc_resolution=marching cubes "
                    "分辨率(256，越高越细越慢)；format=glb/obj；vram=keep/after_op")
    def _op_mesh_triposr(image, foreground_ratio=0.85, mc_resolution=256,
                         format="glb", vram="keep"):
        model = _load_model()  # 内含 sys.path.insert + import tsr（必须先于下方 import）
        import numpy as np
        import torch
        from PIL import Image as _Image
        from tsr.utils import remove_background, resize_foreground
        # 对齐官方 run.py 预处理：去背（RGBA 已透明则跳过；不透明 RGB 会走 rembg，
        # 未安装时报错并指引用抠图节点）→ 前景缩放 → alpha 合成到灰底(0.5)
        img = remove_background(image)
        img = resize_foreground(img, float(foreground_ratio))
        arr = np.asarray(img).astype(np.float32) / 255.0
        if arr.shape[-1] == 4:
            arr = arr[..., :3] * arr[..., 3:4] + (1.0 - arr[..., 3:4]) * 0.5
        img = _Image.fromarray((arr * 255.0).astype(np.uint8))
        with torch.no_grad():
            codes = model([img], device="cuda")
        meshes = model.extract_mesh(codes, has_vertex_color=True,
                                    resolution=int(mc_resolution))
        mesh = meshes[0]
        fmt = str(format).lower()
        if fmt not in ("glb", "obj"):
            raise ValueError(f"mesh.triposr: format 只支持 glb/obj，收到 {format!r}")
        data = mesh.export(file_type=fmt)
        if isinstance(data, str):
            data = data.encode("utf-8")
        nv, nf = len(mesh.vertices), len(mesh.faces)
        print(f"[mesh.triposr] verts={nv} faces={nf} {fmt}={len(data)}B",
              flush=True)
        if str(vram) == "after_op":
            _release()
        return {"mesh": data, "num_vertices": nv, "num_faces": nf,
                "format": fmt}


def register(registry):
    registry = _VersionedRegistry(registry, OP_VERSION)
    _register_tripo_sr(registry)

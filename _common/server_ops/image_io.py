"""image_io 族：图片 I/O 算子（image.load）。

成员节点：load-image。
2026-12-12 从节点裸名 server_op.py 收编为族文件——新版服务端双重守卫
（裸名 403 / 同族旧版 409）要求所有插件带 OP_FAMILY/OP_VERSION 版本戳，
否则 ensure_plugin 上传被拒（3080Ti 新装机冒烟实测）。

依赖纪律：app.* 一律函数内延迟 import（插件模块在非服务端环境被 import
时不因缺 app 包炸掉）。
"""

# --- F1 族版本化（dev-plan §47）：算子身份 = 实现内容 ------------------------
# 注册名统一改写为 "<基名>@<OP_VERSION>"（族内 register() 调用不用改），
# OP_VERSION 由 nodes/_tools/sync-common.py 依本文件内容自动改写（幂等），禁止手改。
OP_VERSION = "46d729d8c612"
OP_FAMILY = "image_io"  # 必须等于本文件 stem（gate J 校验）；落盘名 <OP_FAMILY>_<OP_VERSION>.py


class _VersionedRegistry:
    """包装注册表：族内注册名一律带上版本后缀。"""

    def __init__(self, inner, version):
        self._inner = inner
        self._version = version

    def register(self, name, inputs, outputs, description=""):
        return self._inner.register(f"{name}@{self._version}", inputs, outputs,
                                    description)
# ---------------------------------------------------------------------------


def register(registry):
    registry = _VersionedRegistry(registry, OP_VERSION)

    @registry.register(
        "image.load",
        inputs={"name": "STRING"},
        outputs={"image": "IMAGE"},
        description="Load Image：读 INPUT_DIR 下的服务端本地图片（仅文件名）；客户端上传用 POST /images")
    def _op_image_load(name):
        import os
        from app import ops
        input_dir = os.environ.get("INPUT_DIR", "/input")
        return ops.image_load(input_dir, name)

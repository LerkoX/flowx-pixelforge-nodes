"""mm_image_probe：MiniMax 云端图片素材探测与硬约束校验（纯标准库 + 可选 Pillow）。

共享件（单一事实源），由 _tools/sync-common.py 分发到 mm-image-load / mm-video-frames。
为什么抽出来：两个节点都要「读宽高 + 校验云端约束」，各写一份必然漂移
（与 flowx_client.py / minimax_api.py 同款教训）。

常量与 _common/minimax_api.py 的 MEDIA_MIME["image"] / MEDIA_SIZE_LIMITS["image"]
同口径，两处需同步维护。
"""
import os
import struct

IMAGE_MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
              ".png": "image/png", ".webp": "image/webp"}
MAX_BYTES = 30 * 1024 * 1024
MIN_EDGE = 256
MAX_EDGE = 5760
MIN_RATIO = 0.4
MAX_RATIO = 2.5
BIG_FILE_WARN = 8 * 1024 * 1024


def _size_pil(path):
    from PIL import Image  # noqa: PLC0415 - 可选依赖，缺失时走 stdlib 回退
    with Image.open(path) as im:
        return int(im.width), int(im.height)


def _size_png(f):
    head = f.read(26)
    if len(head) < 24 or head[12:16] != b"IHDR":
        raise ValueError("PNG 头损坏")
    return struct.unpack(">II", head[16:24])


def _size_jpeg(f):
    f.seek(2)
    while True:
        b = f.read(1)
        if not b:
            raise ValueError("JPEG 缺少 SOF 段")
        if b != b"\xff":
            continue
        while b == b"\xff":
            b = f.read(1)
            if not b:
                raise ValueError("JPEG 缺少 SOF 段")
        marker = b[0]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                      0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            f.read(3)  # len(2) + precision(1)
            h, w = struct.unpack(">HH", f.read(4))
            return w, h
        seg_len = struct.unpack(">H", f.read(2))[0]
        f.seek(seg_len - 2, os.SEEK_CUR)


def _size_webp(f):
    head = f.read(30)
    if len(head) < 30 or head[12:16] != b"VP8 ":
        raise ValueError("WebP 仅支持 VP8 帧头的 stdlib 解析（VP8L/VP8X 需 Pillow）")
    w, h = struct.unpack("<HH", head[26:30])
    return w & 0x3FFF, h & 0x3FFF


def image_size(path):
    """读图片宽高：优先 Pillow，缺失时按格式走纯 stdlib 解析。"""
    try:
        return _size_pil(path)
    except ImportError:
        pass
    except Exception as e:  # noqa: BLE001 - 损坏文件也要给出明确错误
        raise ValueError("无法解析图片尺寸：%s" % e) from e
    with open(path, "rb") as f:
        magic = f.read(16)
        f.seek(0)
        if magic.startswith(b"\x89PNG\r\n\x1a\n"):
            return _size_png(f)
        if magic[:2] == b"\xff\xd8":
            return _size_jpeg(f)
        if magic[:4] == b"RIFF" and magic[8:12] == b"WEBP":
            return _size_webp(f)
    raise ValueError("无法解析图片尺寸：未知格式（stdlib 仅支持 PNG/JPEG/WebP-VP8，请装 Pillow）")


def inspect_image(path, tag="mm-image-load"):
    """校验单张图片并汇总。返回 dict：path/width/height/size_kb/mime/summary/warnings。"""
    p = os.path.abspath(os.path.expanduser(str(path or "").strip()))
    if not p:
        raise ValueError("%s: 图片路径不能为空" % tag)
    if not os.path.isfile(p):
        raise ValueError("%s: 图片不存在：%s" % (tag, p))
    ext = os.path.splitext(p)[1].lower()
    mime = IMAGE_MIME.get(ext)
    if not mime:
        raise ValueError("%s: 不支持的图片格式 %r（云端仅收 %s）"
                         % (tag, ext, ", ".join(sorted(IMAGE_MIME))))
    size = os.path.getsize(p)
    if size > MAX_BYTES:
        raise ValueError("%s: 图片 %.1fMB 超过云端 30MiB 上限" % (tag, size / 1048576))
    w, h = image_size(p)
    if w < MIN_EDGE or h < MIN_EDGE:
        raise ValueError("%s: 图片 %dx%d 边长小于 %dpx（云端下限）" % (tag, w, h, MIN_EDGE))
    if w > MAX_EDGE or h > MAX_EDGE:
        raise ValueError("%s: 图片 %dx%d 边长超过 %dpx（云端上限）" % (tag, w, h, MAX_EDGE))
    ratio = w / float(h)
    if not (MIN_RATIO <= ratio <= MAX_RATIO):
        raise ValueError("%s: 宽高比 %.2f 超出云端 %.1f~%.1f 范围"
                         % (tag, ratio, MIN_RATIO, MAX_RATIO))
    warnings = []
    if size > BIG_FILE_WARN:
        warnings.append("提示：图片 %.1fMB 偏大——云端按 data URI 内联会撑大请求体"
                        "（上限 64MB），多张大图建议先压缩" % (size / 1048576))
    summary = "%dx%d · %.1fMB · %s" % (w, h, size / 1048576, mime)
    return {"path": p, "width": w, "height": h, "size_kb": int(size / 1024),
            "mime": mime, "summary": summary, "warnings": "\n".join(warnings)}

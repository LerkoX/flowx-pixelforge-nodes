"""光斑投影族（gobo / light projection）：把「光源图案」按受光区投影到底图上。

算子：
- image.light_project：底图 IMAGE + 受光区蒙版（region）+ 可选图案（pattern）
  → 叠加光斑（菱形网格等）后的 IMAGE

为什么需要（2026-12-28 实测结论）：
扩散模型（SD1.5 / SDXL / FLUX）**画不出**「斗笠网眼投在脸颊/手背/桌面上的菱形网格
光斑」——文本条件是全局语义，无法表达"光源位置 → 投影图案位置"的空间对应；训练
分布里这类样本极罕见；VAE 的 8× 压缩再抹一次高频细纹（三家 + IP-Adapter 全败，
实测见验收页 520~535）。只有 H3-Image / MOSS-Image 文生图能画，或 SDXL img2img
（denoise 0.5~0.55）能"偷"到。

本算子把这类需求从「生成问题」降级为「合成问题」：
  受光区（脸/手/桌面）由用户给的 region 蒙版指定；
  图案可以 ① 上传的 pattern 图 ② 程序生成的菱形网格（grid=grid，斗笠网眼）；
  再按 角度/缩放/偏移/透视 投影，最后以 screen/add/softlight 叠回底图 —— 100% 可控。

依赖：**只用 PIL + numpy**（刻意不用 cv2：Windows 裸机栈 cv2 未必装；PIL 的
Image.transform(PERSPECTIVE) + ImageFilter.GaussianBlur 足够）。
"""

# --- F1 族版本化：算子身份 = 实现内容 -------------------------------------
# 注册名统一改写为 "<基名>@<OP_VERSION>"（族内 register() 调用不用改），
# OP_VERSION 由 nodes/_tools/sync-common.py 依本文件内容自动改写（幂等），禁止手改。
OP_VERSION = "78ef3419211d"
OP_FAMILY = "light_project"  # 必须等于本文件 stem（gate J 校验）；落盘名 <OP_FAMILY>_<OP_VERSION>.py


class _VersionedRegistry:
    """包装注册表：族内注册名一律带上版本后缀。"""

    def __init__(self, inner, version):
        self._inner = inner
        self._version = version

    def register(self, name, inputs, outputs, description=""):
        return self._inner.register(f"{name}@{self._version}", inputs, outputs,
                                    description)
# ---------------------------------------------------------------------------

import math
import os

from PIL import Image, ImageChops, ImageFilter

# 光色预设（HEX）—— 常用影视光
COLOR_PRESETS = {
    "warm": "#FFD9A8",     # 暖金（默认）
    "sunset": "#FFB26B",   # 黄昏橙
    "moon": "#BFD4FF",     # 冷月蓝
    "fire": "#FF8A3D",     # 炉火橙
    "green": "#A8FFC8",    # 绿光
    "white": "#FFFFFF",    # 纯白
}


def _hex_to_rgb(value, default=(255, 217, 168)):
    """HEX/RGB 串 → (r,g,b)；解析失败回退默认暖金。"""
    s = str(value or "").strip()
    if not s:
        return default
    if s.lower() in COLOR_PRESETS:
        s = COLOR_PRESETS[s.lower()]
    s = s.lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        return default
    try:
        return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return default


def _as_float_mask(img, size, op_name, key):
    """IMAGE 对象（任意通道）→ float32 灰度蒙版 [0,1]，尺寸对齐 size。"""
    if not isinstance(img, Image.Image):
        raise ValueError(f"{op_name}: {key} 需为 IMAGE 对象，got "
                         f"{type(img).__name__}")
    m = img.convert("L")
    if m.size != size:
        m = m.resize(size, Image.LANCZOS)
    import numpy as np
    return np.asarray(m, dtype=np.float32) / 255.0


def _make_grid_mask(size, period, gap, angle, canvas_size):
    """程序生成菱形网格（斗笠网眼）：白=透光孔。

    做法：两组正交周期条带的**交集**即为菱形孔；整体按 angle 旋转 ⇒ 菱形随角度变。
    """
    import numpy as np
    w, h = canvas_size
    period = max(4.0, float(period))
    gap = min(max(float(gap), 0.05), 0.95)
    a = math.radians(float(angle))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx * math.cos(a) + yy * math.sin(a)
    v = -xx * math.sin(a) + yy * math.cos(a)
    half = period * gap * 0.5
    in_u = np.abs((u % period) - period * 0.5) < half
    in_v = np.abs((v % period) - period * 0.5) < half
    return (in_u & in_v).astype(np.float32)


def _perspective_coeffs(src_pts, dst_pts):
    """解 4 点对 → PIL PERSPECTIVE 的 8 元组 (a,b,c,d,e,f,g,h)。"""
    import numpy as np
    rows, rhs = [], []
    for (sx, sy), (dx, dy) in zip(src_pts, dst_pts):
        rows.append([sx, sy, 1, 0, 0, 0, -sx * dx, -sy * dx])
        rhs.append(dx)
        rows.append([0, 0, 0, sx, sy, 1, -sx * dy, -sy * dy])
        rhs.append(dy)
    res = np.linalg.solve(np.array(rows, dtype=np.float64),
                          np.array(rhs, dtype=np.float64))
    return tuple(float(v) for v in res)


def _bbox(mask, thr=0.02):
    """float 蒙版 → (x0, y0, x1, y1) 有效包围盒（无有效像素返回 None）。"""
    import numpy as np
    ys, xs = np.where(mask > thr)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def image_light_project(image, region, pattern=None, grid="none",
                        grid_period=46.0, grid_gap=0.45, grid_angle=45.0,
                        color="warm", opacity=0.6, blur=2.5, angle=0.0,
                        scale=1.0, offset_x=0.0, offset_y=0.0,
                        perspective=0.45, falloff=0.5, mode="screen",
                        invert_region=False, region_blur=8.0,
                        luminance_weight=0.5):
    """光斑投影：region（受光区）× pattern/grid（图案）→ 叠回底图。

    - image：底图（IMAGE）
    - region：受光区蒙版（IMAGE，白=会被照到；脸/手/桌面区域）
    - pattern：图案蒙版（IMAGE，白=透光孔）；为空则看 grid
    - grid：none / grid —— 程序生成菱形网格（斗笠网眼），period=周期px、
      gap=孔占比(0~1)、angle=网格角度
    - color：光色（HEX 或预设 warm/sunset/moon/fire/green/white）
    - opacity：光强 0~1；blur：柔边半径(px)；mode：screen/add/softlight
    - angle/scale/offset_x/offset_y：图案的旋转/密度/位移
    - perspective：投影梯形强度 0~1（上边收缩，模拟斜射）；falloff：径向衰减 0~1
    - invert_region：受光区反相
    - region_blur：受光区边缘羽化半径(px)（默认 8，消除蒙版硬边）
    - luminance_weight：0~1 光斑按底图亮度加权的程度（0=均匀叠加显"贴纸"；
      1=只落在亮部，暗部无光斑，更贴合真实受光关系）
    """
    op_name = f"image.light_project@{OP_VERSION}"
    if not isinstance(image, Image.Image):
        raise ValueError(f"{op_name}: image 需为 IMAGE 对象，got "
                         f"{type(image).__name__}")
    import numpy as np

    src = image.convert("RGB")
    size = src.size

    reg = _as_float_mask(region, size, op_name, "region")
    if invert_region:
        reg = 1.0 - reg
    rb = float(region_blur)
    if rb > 0.05:
        rb_img = Image.fromarray((np.clip(reg, 0, 1) * 255).astype("uint8"), "L")
        rb_img = rb_img.filter(ImageFilter.GaussianBlur(radius=rb))
        reg = np.asarray(rb_img, dtype=np.float32) / 255.0
    box = _bbox(reg)
    if box is None:
        print(f"[{op_name}] region 全黑 → 原图透传", flush=True)
        return {"image": src, "width": size[0], "height": size[1]}
    x0, y0, x1, y1 = box
    tw, th = max(1, x1 - x0), max(1, y1 - y0)

    # ---- 图案 ----
    if pattern is not None and isinstance(pattern, Image.Image):
        pat = _as_float_mask(pattern, size, op_name, "pattern")
    elif str(grid).strip().lower() in ("grid", "true", "1", "yes"):
        pat = _make_grid_mask(size, grid_period, grid_gap, grid_angle, size)
    else:
        pat = None

    if pat is None:
        # 无图案 → 受光区自身即光斑（纯形状投影）
        light = reg
    else:
        # 图案按 scale/angle/offset 映射到受光区（透视梯形）
        s = max(0.05, float(scale))
        sw, sh = max(2, int(tw * s)), max(2, int(th * s))
        cx = (x0 + x1) * 0.5 + float(offset_x)
        cy = (y0 + y1) * 0.5 + float(offset_y)
        sx0, sy0 = int(round(cx - sw * 0.5)), int(round(cy - sh * 0.5))

        if isinstance(pattern, Image.Image) and pattern is not None:
            pat_img = pattern.convert("L").resize((sw, sh), Image.LANCZOS)
        else:
            pat_img = Image.fromarray((pat * 255).astype("uint8"), "L")
            pat_img = pat_img.resize((sw, sh), Image.LANCZOS)
        if abs(float(angle)) > 1e-3:
            pat_img = pat_img.rotate(float(angle), resample=Image.BILINEAR,
                                     expand=False, fillcolor=0)
        canvas = Image.new("L", size, 0)
        canvas.paste(pat_img, (sx0, sy0))

        k = min(max(float(perspective), 0.0), 1.0) * tw * 0.35
        src_pts = [(sx0, sy0), (sx0 + sw, sy0), (sx0 + sw, sy0 + sh),
                   (sx0, sy0 + sh)]
        dst_pts = [(x0 + k, y0), (x1 - k, y0), (x1, y1), (x0, y1)]
        coeffs = _perspective_coeffs(src_pts, dst_pts)
        warped = canvas.transform(size, Image.PERSPECTIVE, coeffs,
                                  resample=Image.BILINEAR)
        pat = np.asarray(warped, dtype=np.float32) / 255.0
        light = reg * pat

    # ---- 柔边 ----
    b = float(blur)
    if b > 0.05:
        light8 = Image.fromarray((np.clip(light, 0, 1) * 255).astype("uint8"), "L")
        light8 = light8.filter(ImageFilter.GaussianBlur(radius=b))
        light = np.asarray(light8, dtype=np.float32) / 255.0

    # ---- 径向衰减（离受光区中心越远越弱）----
    f = min(max(float(falloff), 0.0), 1.0)
    if f > 0.01:
        yy, xx = np.mgrid[0:size[1], 0:size[0]].astype(np.float32)
        ccx, ccy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        rad = np.sqrt((xx - ccx) ** 2 + (yy - ccy) ** 2)
        rmax = max(1.0, float(rad.max()))
        light = light * (1.0 - f * np.clip(rad / rmax, 0.0, 1.0))

    # ---- 亮度加权（让光斑只落在被照亮的面上，避免"贴纸感"）----
    lw = min(max(float(luminance_weight), 0.0), 1.0)
    if lw > 0.01:
        lum = np.asarray(src.convert("L"), dtype=np.float32) / 255.0
        lum = np.clip((lum - 0.08) / 0.72, 0.0, 1.0)   # 归一到 0~1 的有效亮度
        light = light * ((1.0 - lw) + lw * lum)

    light = np.clip(light * float(opacity), 0.0, 1.0)

    # ---- 合成 ----
    base = src
    rgb = _hex_to_rgb(color)
    light_rgb = Image.fromarray(
        (light[..., None] * np.array(rgb, dtype=np.float32)).astype("uint8"),
        "RGB")
    m = str(mode or "screen").strip().lower()
    if m == "add":
        out = ImageChops.add(base, light_rgb)
    elif m == "softlight":
        out = ImageChops.soft_light(base, light_rgb)
    else:
        out = ImageChops.screen(base, light_rgb)

    print(f"[{op_name}] {size} region={box} grid={grid} color={rgb} "
          f"opacity={opacity} blur={b} 覆盖={float((light > 0.02).mean()):.3f}",
          flush=True)
    return {"image": out, "width": size[0], "height": size[1]}


def register(registry):
    registry = _VersionedRegistry(registry, OP_VERSION)
    registry.register(
        "image.light_project",
        inputs={"image": "IMAGE", "region": "IMAGE", "pattern": "IMAGE",
                "grid": "STRING", "grid_period": "FLOAT", "grid_gap": "FLOAT",
                "grid_angle": "FLOAT", "color": "STRING", "opacity": "FLOAT",
                "blur": "FLOAT", "angle": "FLOAT", "scale": "FLOAT",
                "offset_x": "FLOAT", "offset_y": "FLOAT",
                "perspective": "FLOAT", "falloff": "FLOAT", "mode": "STRING",
                "invert_region": "BOOL", "region_blur": "FLOAT",
                "luminance_weight": "FLOAT"},
        outputs={"image": "IMAGE", "width": "INT", "height": "INT"},
        description="光斑投影（gobo）：底图 + 受光区蒙版 + 图案（上传图或程序生成"
                    "菱形网格）→ 叠加光斑。用于补 SD/FLUX 系画不出的高频局部光影"
                    "（如斗笠网眼投在脸上的菱形网格）。color=HEX 或预设，"
                    "mode=screen/add/softlight，perspective=投影梯形强度，"
                    "falloff=径向衰减。"
    )(image_light_project)

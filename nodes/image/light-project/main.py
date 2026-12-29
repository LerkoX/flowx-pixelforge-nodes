"""light-project：光斑投影（gobo）—— 服务端插件 light_project.py。

底图 + 受光区蒙版 + 图案（上传图或程序生成菱形网格）→ 叠加光斑。
用途：补 SD/FLUX 系画不出的高频局部光影（如斗笠网眼投下的菱形网格光斑）。

取数优先级（底图 / 受光区各自独立）：
  底图   image 对象 ID → image_path 本地图（节点侧上传）
  受光区 region 对象 ID → region_path 本地图 → 手绘笔画（strokes_ref/strokes_json，
         节点侧矢量光栅化成灰度蒙版再上传）
手绘笔画与 mask-paint 同契约：白=该区域、erase=擦除、rect=矩形，
参照分辨率随笔画存储，运行时按底图实际分辨率缩放。
"""
import json
import os

from executor_base import run_op
from flowx_client import param, post_bytes, ref, token
from image_io import get_pimg, post_pimg

_MAX_BYTES = 32 * 1024 * 1024   # 与服务端 MAX_UPLOAD_MB 对齐
_DEFAULT_REF = (512, 512)


def _parse_strokes(raw):
    """笔画定义 → (strokes, ref_w, ref_h)。首字符 '{' 视为内联 JSON，否则当本地路径。"""
    if not raw:
        return [], *_DEFAULT_REF
    txt = str(raw).strip()
    if not txt:
        return [], *_DEFAULT_REF
    if txt[0] != "{":
        path = os.path.expanduser(txt)
        try:
            if os.path.getsize(path) > _MAX_BYTES:
                print(f"[light-project] strokes file too large, ignored: {path}",
                      flush=True)
                return [], *_DEFAULT_REF
            with open(path, "r", encoding="utf-8") as f:
                txt = f.read()
        except OSError as e:
            print(f"[light-project] strokes file unreadable: {path} ({e})",
                  flush=True)
            return [], *_DEFAULT_REF
    try:
        data = json.loads(txt)
    except (ValueError, TypeError):
        return [], *_DEFAULT_REF
    strokes = data.get("strokes") or []
    size = data.get("image_size") or list(_DEFAULT_REF)
    try:
        rw, rh = max(1, int(size[0])), max(1, int(size[1]))
    except (TypeError, ValueError, IndexError):
        rw, rh = _DEFAULT_REF
    return [s for s in strokes if isinstance(s, dict)], rw, rh


def _resolve_strokes(ref_path, inline):
    """外置 strokes_ref 优先，为空回退内联 strokes_json。"""
    ref_path = str(ref_path or "").strip()
    if ref_path:
        return _parse_strokes(ref_path)
    return _parse_strokes(inline)


def _rasterize(strokes, width, height, ref_w=None, ref_h=None):
    """矢量笔画 → 灰度蒙版（PIL L，255=受光/0=不受光）。"""
    from PIL import Image, ImageDraw

    ref_w = ref_w or width
    ref_h = ref_h or height
    sx = width / ref_w
    sy = height / ref_h
    sm = (sx + sy) / 2
    img = Image.new("L", (width, height), 0)
    dr = ImageDraw.Draw(img)
    for st in strokes:
        kind = st.get("type")
        fill = 0 if kind == "erase" else 255
        if kind in ("brush", "erase"):
            size = max(1, round(float(st.get("size", 40)) * sm))
            r = size / 2
            pts = [(float(p[0]) * sx, float(p[1]) * sy)
                   for p in (st.get("points") or []) if len(p) >= 2]
            if not pts:
                continue
            if len(pts) == 1:
                x, y = pts[0]
                dr.ellipse([x - r, y - r, x + r, y + r], fill=fill)
            else:
                dr.line(pts, fill=fill, width=size, joint="curve")
                for (x, y) in (pts[0], pts[-1]):
                    dr.ellipse([x - r, y - r, x + r, y + r], fill=fill)
        elif kind == "rect":
            x = float(st.get("x", 0)) * sx
            y = float(st.get("y", 0)) * sy
            w = float(st.get("w", 0)) * sx
            h = float(st.get("h", 0)) * sy
            dr.rectangle([min(x, x + w), min(y, y + h),
                          max(x, x + w), max(y, y + h)], fill=fill)
    return img


def _upload_local(url, path, tok):
    """本地图片 → 推理服务图像对象。返回 (image_id, width, height)。"""
    if not os.path.isfile(path):
        raise RuntimeError(f"image file not found: {path}")
    with open(path, "rb") as f:
        data = f.read()
    if len(data) > _MAX_BYTES:
        raise RuntimeError(f"image too large: {len(data)} bytes > {_MAX_BYTES}")
    ctype = "image/png" if path.lower().endswith(".png") else "image/jpeg"
    resp = post_bytes(url, "/images", data, tok, timeout=300, content_type=ctype)
    return resp["id"], resp.get("width"), resp.get("height")


def main():
    url = param("service_url").rstrip("/")
    tok = token()

    # ---- 底图：上游对象优先，否则本地图上传 ----
    image_id = str(param("image", "")).strip()
    width = height = 0
    if image_id:
        width, height = get_pimg(url, image_id, tok).size
    else:
        path = os.path.expanduser(str(param("image_path", "")).strip())
        if not path:
            raise RuntimeError("light-project 需要底图：上游 image 或 image_path")
        image_id, width, height = _upload_local(url, path, tok)
        if not width or not height:
            width, height = get_pimg(url, image_id, tok).size
        print(f"[light-project] uploaded {path} -> image={image_id} "
              f"{width}x{height}", flush=True)

    # ---- 受光区：上游对象 → 本地蒙版 → 手绘笔画 ----
    region_id = str(param("region", "")).strip()
    if not region_id:
        rpath = os.path.expanduser(str(param("region_path", "")).strip())
        if rpath and os.path.isfile(rpath):
            region_id, _, _ = _upload_local(url, rpath, tok)
            print(f"[light-project] uploaded region {rpath} -> {region_id}",
                  flush=True)
        else:
            strokes, rw, rh = _resolve_strokes(param("strokes_ref", ""),
                                               param("strokes_json", ""))
            if strokes:
                mask = _rasterize(strokes, width, height, rw, rh)
                region_id = post_pimg(url, mask, tok)
                print(f"[light-project] rasterized {len(strokes)} strokes "
                      f"ref={rw}x{rh} -> region={region_id} {width}x{height}",
                      flush=True)
    if not region_id:
        raise RuntimeError(
            "light-project 需要受光区：上游 region / region_path 本地蒙版 / "
            "在节点 UI 里手绘蒙版（三者之一）")

    inputs = {
        "image": ref(image_id),
        "region": ref(region_id),
        "grid": param("grid", "grid"),
        "grid_period": float(param("grid_period", "46")),
        "grid_gap": float(param("grid_gap", "0.45")),
        "grid_angle": float(param("grid_angle", "45")),
        "color": param("color", "warm"),
        "opacity": float(param("opacity", "0.6")),
        "blur": float(param("blur", "2.5")),
        "angle": float(param("angle", "0")),
        "scale": float(param("scale", "1")),
        "offset_x": float(param("offset_x", "0")),
        "offset_y": float(param("offset_y", "0")),
        "perspective": float(param("perspective", "0.45")),
        "falloff": float(param("falloff", "0.5")),
        "mode": param("mode", "screen"),
        "invert_region": int(float(param("invert_region", "0"))),
        "region_blur": float(param("region_blur", "8")),
        "luminance_weight": float(param("luminance_weight", "0.5")),
    }
    pat = str(param("pattern", "")).strip()
    if pat:
        inputs["pattern"] = ref(pat)

    run_op("image.light_project", inputs,
           emit_keys=["image", "width", "height"], input_media=("image",))


if __name__ == "__main__":
    main()

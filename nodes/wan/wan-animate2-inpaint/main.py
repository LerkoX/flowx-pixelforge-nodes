"""wan-animate2-inpaint：Wan-Animate-2 replace 遮罩/重绘参数编排（纯本地）。"""
from flowx_client import emit, param

FILLS = ("black", "blur")


def _i(name, v, default, lo=0, hi=None):
    try:
        n = int(float(v if v not in (None, "") else default))
    except (TypeError, ValueError):
        raise ValueError("wan-animate2-inpaint: %s 必须是整数，当前 %r" % (name, v))
    if n < lo or (hi is not None and n > hi):
        raise ValueError("wan-animate2-inpaint: %s 超出范围 %d~%s（当前 %d）"
                         % (name, lo, hi if hi is not None else "∞", n))
    return n


def _f(name, v, default, lo=None, hi=None):
    try:
        x = float(v if v not in (None, "") else default)
    except (TypeError, ValueError):
        raise ValueError("wan-animate2-inpaint: %s 必须是数字，当前 %r" % (name, v))
    if lo is not None and x < lo:
        raise ValueError("wan-animate2-inpaint: %s 不能小于 %s（当前 %.3f）" % (name, lo, x))
    if hi is not None and x > hi:
        raise ValueError("wan-animate2-inpaint: %s 不能大于 %s（当前 %.3f）" % (name, hi, x))
    return x


def resolve_inpaint(inpaint_fill="black", inpaint_erode=0, inpaint_expand=0,
                    inpaint_telea_radius=5, inpaint_ring_width=10, mask_invert=0,
                    latent_inpaint=0, inpaint_dim=0.38, dim_shrink=0, dim_feather=5.0):
    fill = str(inpaint_fill or "black").strip() or "black"
    if fill not in FILLS:
        raise ValueError("wan-animate2-inpaint: inpaint_fill 仅支持 %s，当前 %r"
                         % ("/".join(FILLS), fill))
    er = _i("inpaint_erode", inpaint_erode, 0, 0)
    ex = _i("inpaint_expand", inpaint_expand, 0, 0)
    tr = _i("inpaint_telea_radius", inpaint_telea_radius, 5, 0)
    rw = _i("inpaint_ring_width", inpaint_ring_width, 10, 0)
    mi = _i("mask_invert", mask_invert, 0, 0, 1)
    li = _i("latent_inpaint", latent_inpaint, 0, 0, 1)
    ds = _i("dim_shrink", dim_shrink, 0, 0)
    dim = _f("inpaint_dim", inpaint_dim, 0.38, 0.0, 1.0)
    df = _f("dim_feather", dim_feather, 5.0, 0.0)
    warnings = []
    if er > 6:
        warnings.append("⚠ inpaint_erode=%d > 6 —— 合成遮罩收缩过度可能让 replace 失效（保持 0）" % er)
    if fill == "blur":
        warnings.append("⚠ inpaint_fill=blur 已证伪：模糊背景填充会让被替换者半透明幽灵化（用 black）")
    if ex:
        warnings.append("提示：黑边治理靠外扩 + 羽化（composite_feather），不靠 erode")
    summary = "fill=%s · erode=%d · expand=%d · invert=%d · latent=%d · dim=%.2f" % (
        fill, er, ex, mi, li, dim)
    return {"inpaint_fill": fill, "inpaint_erode": er, "inpaint_expand": ex,
            "inpaint_telea_radius": tr, "inpaint_ring_width": rw,
            "mask_invert": mi, "latent_inpaint": li, "inpaint_dim": dim,
            "dim_shrink": ds, "dim_feather": df, "summary": summary,
            "warnings": "\n".join(warnings)}


def main():
    out = resolve_inpaint(param("inpaint_fill", "black"), param("inpaint_erode", 0, int),
                          param("inpaint_expand", 0, int),
                          param("inpaint_telea_radius", 5, int),
                          param("inpaint_ring_width", 10, int),
                          param("mask_invert", 0, int), param("latent_inpaint", 0, int),
                          param("inpaint_dim", 0.38, float), param("dim_shrink", 0, int),
                          param("dim_feather", 5.0, float))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[wan-animate2-inpaint] %s" % out["summary"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

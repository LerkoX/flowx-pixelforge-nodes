"""wan-animate2-composite：Wan-Animate-2 输出端合成编排（纯本地）。"""
from flowx_client import emit, param


def _i(name, v, default, lo=0, hi=None):
    try:
        n = int(float(v if v not in (None, "") else default))
    except (TypeError, ValueError):
        raise ValueError("wan-animate2-composite: %s 必须是整数，当前 %r" % (name, v))
    if n < lo or (hi is not None and n > hi):
        raise ValueError("wan-animate2-composite: %s 超出范围 %d~%s（当前 %d）"
                         % (name, lo, hi if hi is not None else "∞", n))
    return n


def _f(name, v, default, lo=None):
    try:
        x = float(v if v not in (None, "") else default)
    except (TypeError, ValueError):
        raise ValueError("wan-animate2-composite: %s 必须是数字，当前 %r" % (name, v))
    if lo is not None and x < lo:
        raise ValueError("wan-animate2-composite: %s 不能小于 %s（当前 %.3f）" % (name, lo, x))
    return x


def resolve_composite(composite=0, composite_expand=6, composite_feather=20,
                      composite_gain=1.25, composite_dehaze=0,
                      composite_dehaze_strength=0.95, composite_fill_black=25.0,
                      composite_edge_clean=0, composite_unpremul=0.0):
    on = _i("composite", composite, 0, 0, 1)
    ex = _i("composite_expand", composite_expand, 6, 0)
    fe = _i("composite_feather", composite_feather, 20, 0)
    dh = _i("composite_dehaze", composite_dehaze, 0, 0, 1)
    ec = _i("composite_edge_clean", composite_edge_clean, 0, 0)
    ga = _f("composite_gain", composite_gain, 1.25, 0.0)
    ds = _f("composite_dehaze_strength", composite_dehaze_strength, 0.95, 0.0)
    fb = _f("composite_fill_black", composite_fill_black, 25.0, 0.0)
    up = _f("composite_unpremul", composite_unpremul, 0.0, 0.0)
    warnings = []
    if not on and (ex or fe or dh or ec):
        warnings.append("提示：composite=0 时其余合成参数不生效")
    if on and ex == 0:
        warnings.append("提示：软遮罩建议外扩（composite_expand>0）——收缩会把混合带推向人物体内产生残影")
    if on:
        warnings.append("提示：合成必须用未抹除的原始背景（用抹黑版会把黑洞混进输出）")
    summary = ("合成开 · expand=%d · feather=%d · gain=%.2f%s"
               % (ex, fe, ga, (" · dehaze=%.2f" % ds) if dh else "")) if on else "合成关"
    return {"composite": on, "composite_expand": ex, "composite_feather": fe,
            "composite_gain": ga, "composite_dehaze": dh,
            "composite_dehaze_strength": ds, "composite_fill_black": fb,
            "composite_edge_clean": ec, "composite_unpremul": up,
            "summary": summary, "warnings": "\n".join(warnings)}


def main():
    out = resolve_composite(param("composite", 0, int), param("composite_expand", 6, int),
                            param("composite_feather", 20, int),
                            param("composite_gain", 1.25, float),
                            param("composite_dehaze", 0, int),
                            param("composite_dehaze_strength", 0.95, float),
                            param("composite_fill_black", 25.0, float),
                            param("composite_edge_clean", 0, int),
                            param("composite_unpremul", 0.0, float))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[wan-animate2-composite] %s" % out["summary"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

"""wan-animate2-sampling：Wan-Animate-2 采样编排（纯本地）。"""
from flowx_client import emit, param


def _i(name, v, default, lo=0):
    try:
        n = int(float(v if v not in (None, "") else default))
    except (TypeError, ValueError):
        raise ValueError("wan-animate2-sampling: %s 必须是整数，当前 %r" % (name, v))
    if n < lo:
        raise ValueError("wan-animate2-sampling: %s 不能小于 %d（当前 %d）" % (name, lo, n))
    return n


def _f(name, v, default, lo=None):
    try:
        x = float(v if v not in (None, "") else default)
    except (TypeError, ValueError):
        raise ValueError("wan-animate2-sampling: %s 必须是数字，当前 %r" % (name, v))
    if lo is not None and x < lo:
        raise ValueError("wan-animate2-sampling: %s 不能小于 %s（当前 %.3f）" % (name, lo, x))
    return x


def resolve_sampling(width=0, height=0, fps=0, steps=20, guidance_scale=1.0,
                     seed=-1, scheduler="", flow_shift=3.0, fbc_threshold=0.0):
    w = _i("width", width, 0)
    h = _i("height", height, 0)
    f = _i("fps", fps, 0)
    st = _i("steps", steps, 20, 1)
    gs = _f("guidance_scale", guidance_scale, 1.0, 0.0)
    sd = _i("seed", seed, -1, -1)
    fs = _f("flow_shift", flow_shift, 3.0, 0.0)
    fb = _f("fbc_threshold", fbc_threshold, 0.0, 0.0)
    sch = str(scheduler or "").strip()
    if (w and w % 16) or (h and h % 16):
        raise ValueError("wan-animate2-sampling: 宽高须为 16 的倍数（当前 %dx%d）" % (w, h))
    warnings = []
    if not w or not h:
        warnings.append("提示：宽高留 0 → 跟随骨架（pose_video）画幅")
    if f == 0:
        warnings.append("提示：fps=0 → 自动跟随 pose_video 帧率")
    if gs > 1.0:
        warnings.append("提示：guidance_scale>1 → 负向提示词生效（Wan 有 CFG，每步两次前向）")
    if fs == 3.0:
        warnings.append("提示：flow_shift=3.0 适合 480p；720p 建议 5.0")
    summary = "%dx%d · %s fps · steps=%d · cfg=%.2f · seed=%d · shift=%.1f" % (
        w or 0, h or 0, f or "自动", st, gs, sd, fs)
    return {"width": w, "height": h, "fps": f, "steps": st, "guidance_scale": gs,
            "seed": sd, "scheduler": sch, "flow_shift": fs, "fbc_threshold": fb,
            "summary": summary, "warnings": "\n".join(warnings)}


def main():
    out = resolve_sampling(param("width", 0, int), param("height", 0, int),
                           param("fps", 0, int), param("steps", 20, int),
                           param("guidance_scale", 1.0, float), param("seed", -1, int),
                           param("scheduler", ""), param("flow_shift", 3.0, float),
                           param("fbc_threshold", 0.0, float))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[wan-animate2-sampling] %s" % out["summary"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

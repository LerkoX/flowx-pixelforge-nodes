"""tela-edit-mask：tela 局部重绘遮罩参数编排（纯本地）。"""
from flowx_client import emit, param


def resolve_mask(denoise=1.0, mask_invert=0, mask_grow=0, mask_feather=0,
                 diff_diffusion=0.0, facefix=0):
    def _int(name, v, lo=0, hi=None):
        try:
            n = int(float(v if v not in (None, "") else 0))
        except (TypeError, ValueError):
            raise ValueError("tela-edit-mask: %s 必须是整数，当前 %r" % (name, v))
        if n < lo or (hi is not None and n > hi):
            raise ValueError("tela-edit-mask: %s 超出范围 %s~%s（当前 %d）"
                             % (name, lo, hi if hi is not None else "∞", n))
        return n

    try:
        dn = float(denoise if denoise not in (None, "") else 1.0)
    except (TypeError, ValueError):
        raise ValueError("tela-edit-mask: denoise 必须是数字，当前 %r" % (denoise,))
    if not 0 < dn <= 1:
        raise ValueError("tela-edit-mask: denoise 需在 (0,1]（当前 %.2f）" % dn)
    inv = _int("mask_invert", mask_invert, 0, 1)
    grow = _int("mask_grow", mask_grow, 0)
    feather = _int("mask_feather", mask_feather, 0)
    ff = _int("facefix", facefix, 0, 1)
    try:
        dd = float(diff_diffusion if diff_diffusion not in (None, "") else 0)
    except (TypeError, ValueError):
        raise ValueError("tela-edit-mask: diff_diffusion 必须是数字，当前 %r" % (diff_diffusion,))
    if not 0 <= dd <= 1:
        raise ValueError("tela-edit-mask: diff_diffusion 需在 0~1（当前 %.2f）" % dd)
    warnings = []
    if ff and not dd:
        warnings.append("提示：facefix=1 建议搭配 refmod 身份参考（tela-edit-refs）")
    if grow and feather and feather > grow:
        warnings.append("提示：羽化(%d) 大于外扩(%d)——过渡带可能越出外扩范围" % (feather, grow))
    summary = "denoise=%.2f · invert=%d · grow=%d · feather=%d · diff=%.2f · facefix=%d" % (
        dn, inv, grow, feather, dd, ff)
    return {"denoise": dn, "mask_invert": inv, "mask_grow": grow, "mask_feather": feather,
            "diff_diffusion": dd, "facefix": ff, "summary": summary,
            "warnings": "\n".join(warnings)}


def main():
    out = resolve_mask(param("denoise", 1.0, float), param("mask_invert", 0, int),
                       param("mask_grow", 0, int),
                       param("mask_feather", 0, int),
                       param("diff_diffusion", 0, float), param("facefix", 0, int))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[tela-edit-mask] %s" % out["summary"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

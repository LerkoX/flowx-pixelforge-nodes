"""tela-size：tela 画面规格编排（纯本地）。

H3 硬约束：宽高须 32 倍数；视频帧数须 17n+5（73/124/141/158/…/362）。
"""
import re

from flowx_client import emit, param

_SIZE_RE = re.compile(r"^(\d+)x(\d+)$")
_MP_RE = re.compile(r"^([0-9]*\.?[0-9]+)mp$", re.I)


def valid_frames(n):
    """17n+5 契约（n>=4 → 73 帧起；5/22/39/56 虽满足同余但不合法）。"""
    return n >= 73 and (n - 5) % 17 == 0


def resolve_size(size="0.92mp", frames=0):
    s = str(size or "").strip()
    warnings = []
    if s:
        m = _SIZE_RE.match(s)
        if m:
            w, h = int(m.group(1)), int(m.group(2))
            if w % 32 or h % 32:
                raise ValueError("tela-size: 宽高必须为 32 的倍数（当前 %dx%d）" % (w, h))
            if w < 64 or h < 64:
                raise ValueError("tela-size: 宽高过小（%dx%d）" % (w, h))
        elif _MP_RE.match(s):
            if float(s[:-2]) <= 0:
                raise ValueError("tela-size: size 的 mp 值必须大于 0，当前 %r" % s)
        else:
            raise ValueError("tela-size: size 必须是 WxH（32 倍数）或 Xmp，当前 %r" % s)
    else:
        warnings.append("提示：size 留空 → 跟随 guide（驱动视频）画幅；无 guide 时用引擎默认")
    try:
        f = int(float(frames if frames not in (None, "") else 0))
    except (TypeError, ValueError):
        raise ValueError("tela-size: frames 必须是整数，当前 %r" % (frames,))
    if f < 0:
        raise ValueError("tela-size: frames 不能为负（当前 %d）" % f)
    if f == 0:
        warnings.append("提示：frames=0 → 自动（图像输入=1 帧静图 / guide=跟随长度）")
    elif f == 1:
        warnings.append("提示：frames=1 → 输出静图（走 /v1/images/generations）")
    elif not valid_frames(f):
        raise ValueError("tela-size: 视频帧数须为 17n+5（73/124/141/158/175/192/209/226/243/362…），当前 %d" % f)
    dur = f / 24.0 if f > 1 else 0.0
    summary = "%s · %s" % (s or "(跟随 guide)", ("%d 帧 ≈ %.2fs" % (f, dur)) if f > 1 else ("静图" if f == 1 else "自动"))
    return {"size": s, "frames": f, "summary": summary, "warnings": "\n".join(warnings)}


def main():
    out = resolve_size(param("size", "0.92mp"), param("frames", 0, int))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[tela-size] %s" % out["summary"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

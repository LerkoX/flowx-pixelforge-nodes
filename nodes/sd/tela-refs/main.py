"""tela-refs：tela 参考图/引导视频作用域编排（纯本地）。"""
import re

from flowx_client import emit, param

_WIN_RE = re.compile(r"^\d+(-\d+)?(,\d+(-\d+)?)*$")
_REFMOD_RE = re.compile(r"^[A-Za-z0-9_.-]+(:[0-9.]+(:\d+)?)?(,[A-Za-z0-9_.-]+(:[0-9.]+(:\d+)?)?)*$")


def _clean(v):
    s = str(v or "").strip()
    return "" if s.startswith(("(", "（")) else s


def resolve_refs(ref_mp=0.92, ref_size="", ref_window="", prompt_only=0,
                 guide_size="", guide_window="", refmod=""):
    try:
        mp = float(ref_mp if ref_mp not in (None, "") else 0.92)
    except (TypeError, ValueError):
        raise ValueError("tela-refs: ref_mp 必须是数字，当前 %r" % (ref_mp,))
    if mp < 0:
        raise ValueError("tela-refs: ref_mp 不能为负")
    rs = _clean(ref_size)
    rw = _clean(ref_window)
    gw = _clean(guide_window)
    gs = _clean(guide_size)
    rm = _clean(refmod)
    try:
        po = int(float(prompt_only if prompt_only not in (None, "") else 0))
    except (TypeError, ValueError):
        raise ValueError("tela-refs: prompt_only 必须是 0/1，当前 %r" % (prompt_only,))
    if po not in (0, 1):
        raise ValueError("tela-refs: prompt_only 只能是 0 或 1")
    for name, v in (("ref_window", rw), ("guide_window", gw)):
        if v and not _WIN_RE.match(v):
            raise ValueError("tela-refs: %s 格式应为 0 / 0-2 / 0,2，当前 %r" % (name, v))
    if rm and not _REFMOD_RE.match(rm):
        raise ValueError("tela-refs: refmod 格式应为 name[:strength[:copies]]（逗号分隔多项），当前 %r" % rm)

    warnings = []
    if rs and mp:
        warnings.append("提示：ref_size 会覆盖 ref_mp（ref_size=%s 优先）" % rs)
    if (rw or gw) :
        warnings.append("提示：窗口作用域只在长视频分窗（tela-longvideo.window_frames>0）时有意义")
    if po == 1:
        warnings.append("提示：prompt_only=1 → 参考图只作语义参考，不进 VAE 外观（身份不会迁移）")
    if mp == 0:
        warnings.append("提示：ref_mp=0 → 参考图原图直传（显存占用高）")
    summary = "ref_mp=%s%s%s%s" % (
        mp, (" · ref_size=%s" % rs) if rs else "",
        (" · windows=%s/%s" % (rw or "-", gw or "-")) if (rw or gw) else "",
        (" · refmod=%s" % rm) if rm else "")
    return {"ref_mp": mp, "ref_size": rs, "ref_window": rw, "prompt_only": po,
            "guide_size": gs, "guide_window": gw, "refmod": rm,
            "summary": summary, "warnings": "\n".join(warnings)}


def main():
    out = resolve_refs(param("ref_mp", 0.92, float), param("ref_size", ""),
                       param("ref_window", ""), param("prompt_only", 0, int),
                       param("guide_size", ""), param("guide_window", ""),
                       param("refmod", ""))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[tela-refs] %s" % out["summary"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

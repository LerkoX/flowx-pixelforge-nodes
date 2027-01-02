"""tela-longvideo：tela 长视频/续接/配音编排（纯本地）。

三选一互斥：时间窗（window_*）/ 续接（extend_*）/ 配音（dub_video）。
"""
from flowx_client import emit, param

BLENDS = ("auto", "average", "pin")


def valid_frames(n):
    """17n+5 契约（n>=4 → 73 帧起；5/22/39/56 虽满足同余但不合法）。"""
    return n >= 73 and (n - 5) % 17 == 0


def resolve_longvideo(window_frames=0, window_overlap=0, window_blend="",
                      extend_video="", extend_spec="", dub_video=""):
    def _int(name, v, default=0):
        try:
            return int(float(v if v not in (None, "") else default))
        except (TypeError, ValueError):
            raise ValueError("tela-longvideo: %s 必须是整数，当前 %r" % (name, v))

    wf = _int("window_frames", window_frames)
    wo = _int("window_overlap", window_overlap)
    if wf < 0 or wo < 0:
        raise ValueError("tela-longvideo: window_frames/overlap 不能为负")
    if wf and not valid_frames(wf):
        raise ValueError("tela-longvideo: window_frames 须为 17n+5（73/124/141/…/362），当前 %d" % wf)
    if wo and not wf:
        raise ValueError("tela-longvideo: 给了 window_overlap 就必须给 window_frames")
    if wo >= wf > 0:
        raise ValueError("tela-longvideo: window_overlap(%d) 必须小于 window_frames(%d)" % (wo, wf))
    wb = str(window_blend or "").strip()
    if wb.startswith(("(", "（")):
        wb = ""
    if wb and wb not in BLENDS:
        raise ValueError("tela-longvideo: window_blend 仅支持 %s，当前 %r" % ("/".join(BLENDS), wb))
    ev = str(extend_video or "").strip()
    es = str(extend_spec or "").strip()
    dv = str(dub_video or "").strip()

    modes = [bool(wf), bool(ev), bool(dv)]
    if sum(1 for m in modes if m) > 1:
        raise ValueError("tela-longvideo: 时间窗 / 续接 / 配音 三者互斥（当前给了 %d 项）"
                         % sum(1 for m in modes if m))
    if es and not ev:
        raise ValueError("tela-longvideo: extend_spec 需要搭配 extend_video")
    warnings = []
    if not any(modes):
        warnings.append("提示：三项都没给 → 单趟全景生成（不窗口化、不续接、不配音）")
    if ev:
        warnings.append("提示：续接源视频需 ≥5 帧；输出总帧数由 tela-size.frames 决定")
    if dv:
        warnings.append("提示：配音模式锁 100% 源视频 latent（-c:v copy 像素级不变），只生成同步音轨")
    if wf and wb == "pin":
        warnings.append("提示：window_blend=pin 用于无引导场景（钉历史）；有 guide 用 auto/average")
    parts = []
    if wf:
        parts.append("窗口 %d 帧 / 重叠 %d / %s" % (wf, wo, wb or "默认"))
    if ev:
        parts.append("续接 %s%s" % (ev, (" spec=%s" % es) if es else ""))
    if dv:
        parts.append("配音 %s" % dv)
    return {"window_frames": wf, "window_overlap": wo, "window_blend": wb,
            "extend_video": ev, "extend_spec": es, "dub_video": dv,
            "summary": " · ".join(parts) or "单趟全景",
            "warnings": "\n".join(warnings)}


def main():
    out = resolve_longvideo(param("window_frames", 0, int),
                            param("window_overlap", 0, int),
                            param("window_blend", ""), param("extend_video", ""),
                            param("extend_spec", ""), param("dub_video", ""))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[tela-longvideo] %s" % out["summary"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

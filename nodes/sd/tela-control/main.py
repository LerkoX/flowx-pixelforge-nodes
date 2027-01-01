"""tela-control：tela ControlNet / guidance / SLG 编排（纯本地）。"""
from flowx_client import emit, param

GUIDANCE_KINDS = ("zero-star", "apg", "tcfg")


def resolve_control(control_video="", control_image="", controlnet="",
                    guidance="", slg=""):
    cv = str(control_video or "").strip()
    ci = str(control_image or "").strip()
    cn = str(controlnet or "").strip()
    gd = str(guidance or "").strip()
    sg = str(slg or "").strip()
    if cv and ci:
        raise ValueError("tela-control: control_video 与 control_image 二选一（当前都给了）")
    if cn and not (cv or ci):
        raise ValueError("tela-control: 给了 controlnet 就必须给 control_video 或 control_image")
    if (cv or ci) and not cn:
        raise ValueError("tela-control: 给了控制媒体就必须给 controlnet 规格")
    warnings = []
    if gd:
        kind = gd.split(":")[0].strip().lower()
        if kind not in GUIDANCE_KINDS:
            warnings.append("提示：guidance 前缀 %r 不在已知集合 %s（云端会裁决）"
                            % (kind, "/".join(GUIDANCE_KINDS)))
        warnings.append("提示：guidance 需 undistilled base H3 + cfg>1.0，且不能与时间窗同用")
    if sg and sg.lower() in ("off", "none"):
        sg = ""
    parts = []
    if cn:
        parts.append("controlnet=%s ← %s" % (cn, "video" if cv else "image"))
    if gd:
        parts.append("guidance=%s" % gd)
    if sg:
        parts.append("slg=%s" % sg)
    return {"control_video": cv, "control_image": ci, "controlnet": cn,
            "guidance": gd, "slg": sg,
            "summary": " · ".join(parts) or "无控制/引导",
            "warnings": "\n".join(warnings)}


def main():
    out = resolve_control(param("control_video", ""), param("control_image", ""),
                          param("controlnet", ""), param("guidance", ""),
                          param("slg", ""))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[tela-control] %s" % out["summary"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

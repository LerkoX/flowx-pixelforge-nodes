"""wan-animate2-mode：Wan-Animate-2 模式编排（纯本地）。"""
from flowx_client import emit, param

MODES = ("auto", "animate", "replace")


def resolve_mode(mode="auto", face_from_ref=1):
    m = str(mode or "auto").strip() or "auto"
    if m not in MODES:
        raise ValueError("wan-animate2-mode: mode 仅支持 %s，当前 %r" % ("/".join(MODES), m))
    try:
        ff = int(float(face_from_ref if face_from_ref not in (None, "") else 1))
    except (TypeError, ValueError):
        raise ValueError("wan-animate2-mode: face_from_ref 必须是 0/1，当前 %r" % (face_from_ref,))
    if ff not in (0, 1):
        raise ValueError("wan-animate2-mode: face_from_ref 只能是 0 或 1")
    warnings = []
    if m == "replace":
        warnings.append("提示：replace 模式需要 background_video + mask_video（接在 wan-animate2 上）")
    if ff == 0:
        warnings.append("提示：face_from_ref=0 → 脸部用 face_video（需接 face_video 预处理产物）")
    return {"mode": m, "face_from_ref": ff,
            "summary": "mode=%s · face_from_ref=%d" % (m, ff),
            "warnings": "\n".join(warnings)}


def main():
    out = resolve_mode(param("mode", "auto"), param("face_from_ref", 1, int))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[wan-animate2-mode] %s" % out["summary"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

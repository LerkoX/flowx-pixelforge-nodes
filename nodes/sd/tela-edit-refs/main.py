"""tela-edit-refs：tela 局部重绘参考编排（纯本地）。"""
import re

from flowx_client import emit, param

_REFMOD_RE = re.compile(r"^[A-Za-z0-9_.-]+(:[0-9.]+(:\d+)?)?(,[A-Za-z0-9_.-]+(:[0-9.]+(:\d+)?)?)*$")


def resolve_edit_refs(refmod="", ref_mp=0.92):
    rm = str(refmod or "").strip()
    if rm and not _REFMOD_RE.match(rm):
        raise ValueError("tela-edit-refs: refmod 格式应为 name[:strength[:copies]]（逗号分隔多项），当前 %r" % rm)
    try:
        mp = float(ref_mp if ref_mp not in (None, "") else 0.92)
    except (TypeError, ValueError):
        raise ValueError("tela-edit-refs: ref_mp 必须是数字，当前 %r" % (ref_mp,))
    if mp < 0:
        raise ValueError("tela-edit-refs: ref_mp 不能为负")
    warnings = []
    if not rm:
        warnings.append("提示：未给 refmod —— 局部重绘只靠 ref_image + prompt 约束身份")
    if mp == 0:
        warnings.append("提示：ref_mp=0 → 参考图原图直传（显存占用高）")
    return {"refmod": rm, "ref_mp": mp,
            "summary": "refmod=%s · ref_mp=%s" % (rm or "(无)", mp),
            "warnings": "\n".join(warnings)}


def main():
    out = resolve_edit_refs(param("refmod", ""), param("ref_mp", 0.92, float))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[tela-edit-refs] %s" % out["summary"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

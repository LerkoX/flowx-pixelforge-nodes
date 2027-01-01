"""seedance-advanced：Seedance 高级参数编排（纯本地）。"""
from ark_api import SEEDANCE_SERIES, VIDEO_OUTPUT_FORMATS, seedance_series
from flowx_client import emit, param


def _clean(v):
    s = str(v or "").strip()
    return "" if s.startswith(("(", "（")) else s


def resolve_advanced(model="", draft=0, draft_task_id="", generate_audio=-1,
                     watermark=-1, return_last_frame=0, output_format="",
                     priority="", execution_expires_after="", callback_url="",
                     safety_identifier=""):
    m = str(model or "").strip()
    series = seedance_series(m)
    if series is None:
        raise ValueError("seedance-advanced: 无法识别 Seedance 模型系列：%r" % m)
    spec = SEEDANCE_SERIES[series]
    warnings = []

    def _int(name, v, default, allowed=None):
        try:
            n = int(float(v if v not in (None, "") else default))
        except (TypeError, ValueError):
            raise ValueError("seedance-advanced: %s 必须是整数，当前 %r" % (name, v))
        if allowed is not None and n not in allowed:
            raise ValueError("seedance-advanced: %s 仅支持 %s，当前 %d"
                             % (name, "/".join(str(a) for a in allowed), n))
        return n

    dr = _int("draft", draft, 0, (0, 1))
    ga = _int("generate_audio", generate_audio, -1, (-1, 0, 1))
    wm = _int("watermark", watermark, -1, (-1, 0, 1))
    rlf = _int("return_last_frame", return_last_frame, 0, (0, 1))
    dti = _clean(draft_task_id)
    of = _clean(output_format)
    if of and of not in VIDEO_OUTPUT_FORMATS:
        raise ValueError("seedance-advanced: output_format 仅支持 %s，当前 %r"
                         % ("/".join(VIDEO_OUTPUT_FORMATS), of))
    for name, v in (("draft", dr), ("return_last_frame", rlf), ("output_format", of)):
        if v and not spec["new_api"]:
            raise ValueError("seedance-advanced: %s 仅 2.5/2.6 新 API 支持（当前 %s 系列）"
                             % (name, series))
    if dti and not dr:
        warnings.append("提示：给了 draft_task_id 但 draft=0 —— 确认是否在续跑草稿任务")
    if dr:
        warnings.append("提示：草稿模式低成本但画质降低，正式出片设 draft=0")
    parts = []
    if dr:
        parts.append("draft")
    if dti:
        parts.append("draft_task_id=%s" % dti)
    if ga != -1:
        parts.append("audio=%d" % ga)
    if wm != -1:
        parts.append("watermark=%d" % wm)
    if rlf:
        parts.append("return_last_frame")
    if of:
        parts.append("format=%s" % of)
    return {"draft": dr, "draft_task_id": dti, "generate_audio": ga,
            "watermark": wm, "return_last_frame": rlf, "output_format": of,
            "priority": _clean(priority),
            "execution_expires_after": _clean(execution_expires_after),
            "callback_url": _clean(callback_url),
            "safety_identifier": _clean(safety_identifier),
            "summary": " · ".join(parts) or "默认",
            "warnings": "\n".join(warnings)}


def main():
    out = resolve_advanced(param("model", ""), param("draft", 0, int),
                           param("draft_task_id", ""), param("generate_audio", -1, int),
                           param("watermark", -1, int), param("return_last_frame", 0, int),
                           param("output_format", ""), param("priority", ""),
                           param("execution_expires_after", ""),
                           param("callback_url", ""), param("safety_identifier", ""))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[seedance-advanced] %s" % out["summary"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

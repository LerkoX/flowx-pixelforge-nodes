"""seedance-size：Seedance 画面规格编排（纯本地）。

按模型系列能力表（ark_api.SEEDANCE_SERIES）校验 duration / resolution，
ratio 与 task_type 按全局枚举。
"""
from ark_api import SEEDANCE_SERIES, VIDEO_RATIOS, VIDEO_TASK_TYPES, seedance_series
from flowx_client import emit, param


def _clean(v):
    s = str(v or "").strip()
    return "" if s.startswith(("(", "（")) else s


def resolve_size(model="", ratio="16:9", duration=5, resolution="720p", task_type=""):
    m = str(model or "").strip()
    series = seedance_series(m)
    if series is None:
        raise ValueError("seedance-size: 无法识别 Seedance 模型系列：%r" % m)
    spec = SEEDANCE_SERIES[series]
    warnings = []

    rat = _clean(ratio)
    if rat and rat not in VIDEO_RATIOS:
        raise ValueError("seedance-size: ratio 仅支持 %s，当前 %r"
                         % ("/".join(VIDEO_RATIOS), rat))
    try:
        dur = int(float(duration if duration not in (None, "") else 5))
    except (TypeError, ValueError):
        raise ValueError("seedance-size: duration 必须是整数秒，当前 %r" % (duration,))
    lo, hi = spec["dur"]
    if dur != -1 and not lo <= dur <= hi:
        raise ValueError("seedance-size: %s 系列 duration 需 %d~%d 秒（或 -1=智能），当前 %d"
                         % (series, lo, hi, dur))
    res = _clean(resolution)
    if res and res not in spec["res"]:
        raise ValueError("seedance-size: %s 系列 resolution 仅支持 %s，当前 %r"
                         % (series, "/".join(spec["res"]), res))
    tt = _clean(task_type)
    if tt and tt not in VIDEO_TASK_TYPES:
        raise ValueError("seedance-size: task_type 仅支持 %s，当前 %r"
                         % ("/".join(VIDEO_TASK_TYPES), tt))
    if tt and not spec["new_api"]:
        raise ValueError("seedance-size: task_type 仅 2.5/2.6 新 API 支持（当前 %s 系列）" % series)
    if dur == -1:
        warnings.append("提示：duration=-1 → 智能时长（由云端按 prompt 决定）")
    summary = "%s · %s · %ss · %s%s" % (series, rat or "默认", dur, res or "默认",
                                        (" · task_type=%s" % tt) if tt else "")
    return {"ratio": rat, "duration": dur, "resolution": res, "task_type": tt,
            "summary": summary, "warnings": "\n".join(warnings)}


def main():
    out = resolve_size(param("model", ""), param("ratio", "16:9"),
                       param("duration", 5, int), param("resolution", "720p"),
                       param("task_type", ""))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[seedance-size] %s" % out["summary"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

"""mm-video-size：MiniMax 云端视频规格编排（纯本地，不调 API）。

把云端硬约束提前到编排节点，避免提交后才被 2013/参数错误打回：
  MiniMax-H3（v2）  resolution 768P|2K；duration 4~15 整数；ratio 7 选 1，
                    adaptive 仅帧/参考模式可用（纯文生视频必须具体比例）
  MiniMax-Hailuo-02 resolution 768P|1080P；duration 6|10
  T2V-01 / T2V-01-Director / I2V-01 / I2V-01-live  duration 固定 5
常量与 _common/minimax_api.py（VIDEO_V2_*）同口径，两处需同步维护。
"""
from flowx_client import emit, param

H3_MODEL = "MiniMax-H3"
H3_RESOLUTIONS = ("768P", "2K")
H3_RATIOS = ("adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16")
H3_DURATION = (4, 15)
HAILUO02_MODEL = "MiniMax-Hailuo-02"
HAILUO02_RESOLUTIONS = ("768P", "1080P")
HAILUO02_DURATIONS = (6, 10)
FIXED_5_MODELS = ("T2V-01", "T2V-01-Director", "I2V-01", "I2V-01-live")


def resolve_size(model=H3_MODEL, resolution="768P", ratio="16:9", duration=5):
    m = str(model or H3_MODEL).strip() or H3_MODEL
    res = str(resolution or "").strip()
    rat = str(ratio or "").strip()
    try:
        dur = int(float(duration if duration not in (None, "") else 0))
    except (TypeError, ValueError):
        raise ValueError("mm-video-size: duration 必须是整数秒，当前 %r" % (duration,))
    warnings = []

    if m == H3_MODEL:
        if res not in H3_RESOLUTIONS:
            raise ValueError("mm-video-size: H3 resolution 仅支持 %s，当前 %r"
                             % ("/".join(H3_RESOLUTIONS), res))
        if rat not in H3_RATIOS:
            raise ValueError("mm-video-size: H3 ratio 仅支持 %s，当前 %r"
                             % ("/".join(H3_RATIOS), rat))
        lo, hi = H3_DURATION
        if not lo <= dur <= hi:
            raise ValueError("mm-video-size: H3 duration 必须 %d~%d 秒整数，当前 %d"
                             % (lo, hi, dur))
        if rat == "adaptive":
            warnings.append("提示：ratio=adaptive 仅在首尾帧/参考媒体模式可用——"
                            "纯文生视频（没接 mm-video-refs / mm-video-frames）会被云端拒绝")
    elif m == HAILUO02_MODEL:
        if res not in HAILUO02_RESOLUTIONS:
            raise ValueError("mm-video-size: Hailuo-02 resolution 仅支持 %s，当前 %r"
                             % ("/".join(HAILUO02_RESOLUTIONS), res))
        if dur not in HAILUO02_DURATIONS:
            raise ValueError("mm-video-size: Hailuo-02 duration 仅支持 %s，当前 %d"
                             % ("/".join(str(x) for x in HAILUO02_DURATIONS), dur))
        warnings.append("提示：Hailuo-02 走 v1 接口，ratio 不生效（云端按模型固定画幅）")
    elif m in FIXED_5_MODELS:
        if dur != 5:
            raise ValueError("mm-video-size: %s 时长固定 5 秒，当前 %d" % (m, dur))
        warnings.append("提示：%s 走 v1 接口，resolution/ratio 由云端按模型决定" % m)
    else:
        warnings.append("提示：未知模型 %r——本节点只按 H3 / Hailuo-02 / T2V-01 系校验，"
                        "规格将由云端裁决" % m)

    summary = "%s · %s · %s · %ds" % (m, res, rat, dur)
    return {"resolution": res, "ratio": rat, "duration": dur,
            "summary": summary, "warnings": "\n".join(warnings)}


def main():
    out = resolve_size(param("model", H3_MODEL), param("resolution", "768P"),
                       param("ratio", "16:9"), param("duration", 5, int))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[mm-video-size] %s" % out["summary"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

"""wan-animate2-pose：Wan-Animate-2 姿态控制与采样窗口编排（纯本地）。"""
from flowx_client import emit, param


def _f(name, v, default, lo=None, hi=None):
    try:
        x = float(v if v not in (None, "") else default)
    except (TypeError, ValueError):
        raise ValueError("wan-animate2-pose: %s 必须是数字，当前 %r" % (name, v))
    if lo is not None and x < lo:
        raise ValueError("wan-animate2-pose: %s 不能小于 %s（当前 %.3f）" % (name, lo, x))
    if hi is not None and x > hi:
        raise ValueError("wan-animate2-pose: %s 不能大于 %s（当前 %.3f）" % (name, hi, x))
    return x


def resolve_pose(pose_strength=1.0, reference_image_strength=1.0,
                 pose_start_percent=0.0, pose_end_percent=1.0,
                 segment_frame_length=81):
    ps = _f("pose_strength", pose_strength, 1.0, 0.0)
    rs = _f("reference_image_strength", reference_image_strength, 1.0, 0.0)
    st = _f("pose_start_percent", pose_start_percent, 0.0, 0.0, 1.0)
    en = _f("pose_end_percent", pose_end_percent, 1.0, 0.0, 1.0)
    if en <= st:
        raise ValueError("wan-animate2-pose: pose_end_percent(%.2f) 必须大于 pose_start_percent(%.2f)"
                         % (en, st))
    try:
        seg = int(float(segment_frame_length if segment_frame_length not in (None, "") else 81))
    except (TypeError, ValueError):
        raise ValueError("wan-animate2-pose: segment_frame_length 必须是整数，当前 %r"
                         % (segment_frame_length,))
    if seg < 5 or (seg - 1) % 4:
        raise ValueError("wan-animate2-pose: segment_frame_length 须为 4k+1（81/121/161…），当前 %d" % seg)
    warnings = []
    if ps == 0:
        warnings.append("提示：pose_strength=0 弱化姿态但不能完全去除（模型先验）")
    if rs < 1:
        warnings.append("提示：reference_image_strength<1 → 放松身份约束让 prompt 重绘（可能漂移）")
    if en < 1.0:
        warnings.append("提示：姿态窗口终点 %.2f < 1 → 后段自由生成（省前向、更快）" % en)
    summary = "pose=%.2f · ref=%.2f · 窗口 %.2f~%.2f · 分段 %d 帧" % (ps, rs, st, en, seg)
    return {"pose_strength": ps, "reference_image_strength": rs,
            "pose_start_percent": st, "pose_end_percent": en,
            "segment_frame_length": seg, "summary": summary,
            "warnings": "\n".join(warnings)}


def main():
    out = resolve_pose(param("pose_strength", 1.0, float),
                       param("reference_image_strength", 1.0, float),
                       param("pose_start_percent", 0.0, float),
                       param("pose_end_percent", 1.0, float),
                       param("segment_frame_length", 81, int))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[wan-animate2-pose] %s" % out["summary"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

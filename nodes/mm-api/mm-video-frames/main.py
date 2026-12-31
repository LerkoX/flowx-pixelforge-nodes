"""mm-video-frames：首帧/尾帧编排（纯本地，不调 API）。

MiniMax H3 的「首尾帧模式」与「参考媒体模式」**互斥**（云端硬约束），所以单独成节点，
与 mm-video-refs 分开接线，误同时接也能在画布上一眼看出来。
图片校验复用共享件 mm_image_probe.py。
"""
from flowx_client import emit, emit_media, param
from mm_image_probe import inspect_image


def build_frames(first_frame="", last_frame=""):
    out = {"first_frame": "", "last_frame": ""}
    parts, warnings = [], []
    for key, val in (("first_frame", first_frame), ("last_frame", last_frame)):
        v = str(val or "").strip()
        if not v:
            continue
        info = inspect_image(v, tag="mm-video-frames")
        out[key] = info["path"]
        parts.append("%s=%s" % (key, info["summary"]))
        if info["warnings"]:
            warnings.append(info["warnings"])
    if not parts:
        raise ValueError("mm-video-frames: first_frame / last_frame 至少给一个")
    warnings.append("提示：首尾帧模式与参考媒体模式互斥——不要同时接 mm-video-refs")
    out["summary"] = " · ".join(parts)
    out["warnings"] = "\n".join(warnings)
    return out


def main():
    out = build_frames(param("first_frame", ""), param("last_frame", ""))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[mm-video-frames] %s" % out["summary"], flush=True)
    emit(**out)
    # 结果预览：优先首帧（widget mediaImageOutput 指向 first_frame）；尾帧靠 file 控件就地预览
    if out["first_frame"]:
        emit_media("result", path=out["first_frame"], mode="replace")


if __name__ == "__main__":
    main()

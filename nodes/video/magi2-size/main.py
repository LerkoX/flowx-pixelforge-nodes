"""magi2-size：MAGI-2 视频规格编排（纯本地，无推理服务调用）。"""
import math
from flowx_client import emit, param

PRESETS = {
    "352p": {
        "16:9": [
            640,
            352
        ],
        "9:16": [
            352,
            640
        ],
        "4:3": [
            512,
            384
        ],
        "3:4": [
            384,
            512
        ],
        "1:1": [
            448,
            448
        ],
        "21:9": [
            768,
            320
        ]
    },
    "540p": {
        "16:9": [
            896,
            512
        ],
        "9:16": [
            512,
            896
        ],
        "4:3": [
            768,
            576
        ],
        "3:4": [
            576,
            768
        ],
        "1:1": [
            672,
            672
        ],
        "21:9": [
            1024,
            432
        ]
    },
    "720p": {
        "16:9": [
            1280,
            720
        ],
        "9:16": [
            720,
            1280
        ],
        "4:3": [
            1104,
            832
        ],
        "3:4": [
            832,
            1104
        ],
        "1:1": [
            960,
            960
        ],
        "21:9": [
            1472,
            624
        ]
    }
}
FPS_ALLOWED = (12.5, 25.0)


def resolve_size(resolution="540p", aspect_ratio="16:9", width=0, height=0,
                 fps=12.5, seconds=5.0):
    res = str(resolution or "540p").strip()
    ar = str(aspect_ratio or "16:9").strip()
    w, h = int(width or 0), int(height or 0)
    if (w > 0) != (h > 0):
        raise ValueError("magi2-size: width/height 必须同时给或同时为 0")
    if w <= 0 or h <= 0:
        table = PRESETS.get(res)
        if table is None:
            raise ValueError(f"magi2-size: 未知 resolution {res!r}，可选 {list(PRESETS)}")
        if ar not in table:
            raise ValueError(f"magi2-size: 未知 aspect_ratio {ar!r}，可选 {list(table)}")
        w, h = table[ar]
    if w % 16 or h % 16:
        raise ValueError(f"magi2-size: width/height 必须为 16 的倍数（当前 {w}x{h}）")
    f = float(fps)
    if f not in FPS_ALLOWED:
        raise ValueError(f"magi2-size: fps 只支持 12.5/25，当前 {fps!r}")
    sec = float(seconds)
    if not math.isfinite(sec) or sec <= 0:
        raise ValueError(f"magi2-size: seconds 必须 >0，当前 {seconds!r}")
    # 与 backend/native/sampling.latent_lengths 同口径：VAE 时间压缩 4，25fps 补 1 帧尾帧
    tail = 1 if f == 25.0 else 0
    video_lat = max(1, math.ceil((round(sec * f) - 1 - tail) / 4) + 1)
    frames = 1 + 4 * (video_lat - 1) + tail
    clip_s = frames / f
    summary = f"{w}×{h} · {f:g}fps · {sec:g}s（预计 {frames} 帧/{clip_s:.2f}s）"
    return {"width": w, "height": h, "fps": f, "seconds": sec,
            "resolution": res, "aspect_ratio": ar, "frames_est": frames,
            "summary": summary}


def main():
    out = resolve_size(param("resolution", "540p"),
                       param("aspect_ratio", "16:9"),
                       param("width", 0, int), param("height", 0, int),
                       param("fps", 12.5, float),
                       param("seconds", 5.0, float))
    print(f"[magi2-size] {out['summary']}", flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

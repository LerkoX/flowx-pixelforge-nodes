"""video-trim：把任意驱动视频修整成 H3 / Viggle 可直接消费的规格。

服务端算子 video.trim 由 server_op.py 自注册（executor_base.run_op → ensure_plugin）。

为什么需要这个节点（diffusers 源码实证的硬约束）：
- num_frames 必须 17n+5，时长 5~15s（@24fps 即 124~365 帧；124=17×7+5 合法）；
- 参考视频内部被重采样到 24fps（丢帧/复制），并按**自身宽高比**落画布 ⇒
  驱动视频必须预裁到与目标画布一致的精确宽高，否则参考 latent 与生成 latent
  几何错位（人物被拉伸/漂移，且全程不报错）；
- 参考帧超长被 `frames[:num_frames]` 硬截、不足不补。

以前这条离线预处理要手工做（生产流水线 323 依赖预裁的 124 帧 480×832 素材），
现在一个节点串在 LoadVideo 与 H3/Wan-Animate 之间即可。

典型接法：
  LoadVideo → video-trim(480×832 / fps=24 / cover / 17n+5) → H3 TrLoad/Encode/Gen
  （低清生成 → 末端 FlashVSR 超分 ×2，比直接 768 生成快得多）
"""
from executor_base import run_op
from flowx_client import param, ref


def main():
    run_op("video.trim", {
        "video": ref(param("video")),
        "start": param("start", 0, int),
        "end": param("end", 0, int),
        "fps": param("fps", 24, float),
        "width": param("width", 480, int),
        "height": param("height", 832, int),
        "fit": param("fit", "cover"),
        "align_frames": param("align_frames", "17n+5"),
        "min_frames": param("min_frames", 125, int),
        "max_frames": param("max_frames", 0, int),
        "max_duration": param("max_duration", 15, float),
        "strip_audio": param("strip_audio", 0, int),
    }, emit_keys=["video", "fps", "num_frames", "width", "height"])


if __name__ == "__main__":
    main()

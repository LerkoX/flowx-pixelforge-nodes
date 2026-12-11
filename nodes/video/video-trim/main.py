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

多轮接力（尾部模式，2026-11 社区生产实践固化）：
  video-trim(tail_seconds=6, sharp_search=12)
    ├─ video       → gen.references（ref2va 视频参考）或 video-concat
    └─ last_frame  → gen.image（严格逐帧续接——衔接点=清晰帧，零重复零跳变）
  - sharp_search：末尾 N 帧窗口选 Laplacian 方差最大帧作衔接点（末帧常带动态
    模糊/肢体崩坏，直接当下一轮首帧会把畸变带进新一段）；
  - cut_mode=to_sharp：video 截到清晰帧（成片拼接素材，上一段截到衔接点避免
    动作回跳）；默认 aligned=video 保持 17n+5 对齐段（references 用）；
  - color_ref：第一段基准帧 IMAGE——last_frame 做低频色彩迁移，抑制接力 3 段
    以上的色偏累积（Video Frying）；
  - tail 模式仍受 min_frames 约束（references 用途必须 ≥5s ⇒ tail_seconds≥5.2）；
    只要末帧/拼接素材可设 align_frames=none 或 max_duration=0。
"""
from executor_base import run_op
from flowx_client import param, ref


def main():
    url_inputs = {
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
        # 多轮接力（尾部模式）：tail 二选一（都 >0 算子报错）、sharp 避开模糊尾帧
        "tail_seconds": param("tail_seconds", 0.0, float),
        "tail_frames": param("tail_frames", 0, int),
        "sharp_search": param("sharp_search", 0, int),
        "cut_mode": param("cut_mode", "aligned"),
    }
    # color_ref（可选 IMAGE）：空时不传 key，服务端用默认 None
    cref = param("color_ref", "")
    if cref.strip():
        url_inputs["color_ref"] = ref(cref)

    run_op("video.trim", url_inputs,
           emit_keys=["video", "last_frame", "cut_index", "fps", "num_frames",
                      "width", "height"])


if __name__ == "__main__":
    main()

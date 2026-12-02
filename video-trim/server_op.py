"""video_trim 族：驱动视频规格修整（H3 / Viggle 场景的「喂前规整」算子）。

算子：
- video.trim(video?, path?, start, end, fps, width, height, fit, align_frames,
            min_frames, max_frames, max_duration, strip_audio,
            tail_seconds, tail_frames, sharp_search, cut_mode, color_ref)
  → video（修整后的 VIDEO 对象）+ fps / num_frames / width / height
  → last_frame（尾段末帧 IMAGE——多轮接力的「下一段起点」）+ cut_index（清晰帧索引）

多轮接力（tail 模式，2026-11 社区生产实践固化）：
- tail_seconds / tail_frames：从**尾部**保留一段（start 自动 = total - 尾长），
  裁出的尾段可直接接 minimax-h3-gen 的 references（ref2va 视频参考）或做拼接素材；
- sharp_search：末尾该帧数窗口内按 Laplacian 方差选**最清晰帧**作为衔接起点
  （末帧常带动态模糊/肢体崩坏，直接当下一轮首帧会把畸变带进新一段）；
- cut_mode：aligned=video 保持 17n+5 完整对齐段（references 用）；
  to_sharp=video 截到清晰帧（成片拼接用——上一段截到衔接点，避免动作回跳）；
- color_ref：第一段基准帧 IMAGE——对 last_frame 做低频色彩迁移
  （out = blur(ref) + (src - blur(src))，取参考帧色调基调、保留本帧细节），
  抑制接力 3 段以上的对比度偏移/色偏累积（Video Frying）。

last_frame 语义（严格一致性）：取的是**对齐后帧序列**的衔接帧（sharp_search=0
时即末帧），与 video 输出（to_sharp 模式下）末帧逐像素一致——gen 以它为首帧
条件生成下一段，video-concat 拼接处零重复零跳变。

`max_frames` 是**显存安全阀**（默认 0=不限）：帧数对齐到 17n+5 **之后**再压一道
上限——若对齐结果 > max_frames，重新向下取 ≤ max_frames 的最大 17k+5（仍需 ≥
min_frames 的有效下限，否则报「max_frames 与 min_frames 冲突」）。
为什么需要：exec 2183 实测 124 帧@20fps 源按 fps=24 升采样后被对齐成 141 帧，
480×832 / 24GB 卡上 H3 Gen 直接 OOM（同尺寸 124 帧可跑）——141 帧只要不进模型
就没意义，宁可在喂前压回 124。3090/24GB 建议 max_frames=124（480×832 规模）。

**为什么需要**（diffusers 源码实证，H3 / Viggle 生成对驱动视频有硬约束）：
1. 帧数契约 17n+5（124=17×7+5 是 5s@24fps 的合法最小值；不足 5s 会被时长校验拒）；
2. 时长 5~15s（H3 的 num_frames 区间；超长被 `frames[:num_frames]` 硬截、不足不补，
   于是「你以为喂了 8 秒、模型只看了 5 秒」）；
3. **参考视频内部会被重采样到 24fps**（丢帧/复制），且**按自身宽高比落画布**——
   驱动视频必须预裁到与目标画布**精确同宽高比**，否则参考 latent 与生成 latent
   几何错位（人物被拉伸/漂移，且不报错）。

旧的 load-video 只有「硬拉伸 resize」（不保比例），也没有 17n+5 对齐与时长约束；
生产流水线 323 因此依赖**离线手工预处理**过的 124 帧 480×832 素材。本算子把这条
离线预处理固化进服务端：一进一出，规格必定合法。

处理顺序（顺序本身是语义的一部分，勿调换）：
    帧窗裁剪 start/end → fps 归一 → max_duration 截断 → 比例适配 fit
    → 帧数对齐 align_frames（含 max_frames 显存安全阀，截断后帧窗同步只保留前 N 帧）

输入二选一：VIDEO 对象（落盘形态 {"path"} 走 ffmpeg 子进程解码；内存形态
{"frames"} 直接用帧）或 path（服务端可读的 mp4 路径，脚本/调试用）。

音轨（strip_audio=0 时）：ffmpeg 解码 f32le 32kHz 双声道 PCM，按保留帧窗截取
（起点偏移 start/源fps，长度 保留帧数/目标fps），由 app.video.encode_mp4 的
audio=/sample_rate= 参数 mux 进 mp4。

依赖纪律：**app.*（app.video / app.main …）一律函数内延迟 import**——插件模块在
非服务端环境（本地单测、CI）被 import 时不会因缺 app 包炸掉；模块级只留标准库，
PIL/numpy 也延迟到函数里（`_tools/test-video-trim.py` 因此零第三方依赖）。
纯函数（fit_crop / fit_inner / plan_frames / align_17n5 / align_floor / align_cap /
align_conflict / even_size / audio_slice_span）可离线单测。
"""

# --- F1 族版本化（dev-plan §47）：算子身份 = 实现内容 ------------------------
# 注册名统一改写为 "<基名>@<OP_VERSION>"（族内 register() 调用不用改），
# OP_VERSION 由 nodes/_tools/sync-common.py 依本文件内容自动改写（幂等），禁止手改。
# 改过实现的族 ⇒ 换名换文件 ⇒ 新旧版本在服务端并存、互不顶替（旧版顶不掉新版）。
OP_VERSION = "273964ab3009"
OP_FAMILY = "video_trim"  # 必须等于本文件 stem（gate J 校验）；落盘名 <OP_FAMILY>_<OP_VERSION>.py


class _VersionedRegistry:
    """包装注册表：族内注册名一律带上版本后缀。"""

    def __init__(self, inner, version):
        self._inner = inner
        self._version = version

    def register(self, name, inputs, outputs, description=""):
        return self._inner.register(f"{name}@{self._version}", inputs, outputs,
                                    description)
# ---------------------------------------------------------------------------

import os
import subprocess
import tempfile
import threading
import time

# H3 / Viggle 帧数契约：num_frames = 17k + 5
FRAME_STEP = 17
FRAME_BASE = 5
# 时长下限对应的帧数（5s@24fps = 120，但契约里 124 才是合法值；见 align_17n5）
DEFAULT_MIN_FRAMES = 125
AUDIO_SR = 32000  # 对象仓库 encode_mp4 的音轨口径（32kHz 立体声）

FIT_MODES = ("cover", "contain", "stretch")
ALIGN_MODES = ("17n+5", "none")


# ---------- 纯函数（零依赖，离线单测） ----------

def fit_crop(w, h, tw, th, mode="cover"):
    """源帧坐标系里的裁剪框 (x, y, cw, ch)。

    - cover（默认）：等比放大到**铺满**目标画布，取中间那块 ⇒ 零黑边、宽高比与
      画布精确一致（Viggle / H3 的几何对齐要求：参考 latent 与生成 latent 必须同
      宽高比，否则人物被拉伸）；
    - contain：不裁切（整帧保留），由调用方等比缩放后居中贴到画布（黑边补齐）；
    - stretch：整帧硬拉伸到目标尺寸（不保比例的旧行为，仅兼容用）。

    尺寸全 0（任一目标边 ≤0）视为「不改几何」，恒等框。
    """
    w, h = int(w), int(h)
    if w <= 0 or h <= 0:
        return (0, 0, max(0, w), max(0, h))
    tw, th = int(tw or 0), int(th or 0)
    if tw <= 0 or th <= 0 or str(mode or "cover").lower() != "cover":
        return (0, 0, w, h)  # contain / stretch / 未给目标尺寸：不裁
    scale = max(tw / float(w), th / float(h))
    cw = min(w, max(1, int(round(tw / scale))))
    ch = min(h, max(1, int(round(th / scale))))
    return ((w - cw) // 2, (h - ch) // 2, cw, ch)


def fit_inner(w, h, tw, th):
    """contain 的内层缩放尺寸 (iw, ih)：等比装进 tw×th，居中贴到画布。"""
    w, h = int(w), int(h)
    tw, th = int(tw or 0), int(th or 0)
    if w <= 0 or h <= 0 or tw <= 0 or th <= 0:
        return (max(0, w), max(0, h))
    scale = min(tw / float(w), th / float(h))
    return (max(1, int(round(w * scale))), max(1, int(round(h * scale))))


def plan_frames(src_fps, dst_fps, n):
    """抽帧/补帧规划 → (源帧索引列表, 输出 fps)。

    口径（"整数步长丢帧/复制帧"，索引恒为整数、绝不插值）：
    - dst<=0 或 src≈dst：恒等（索引 = 0..n-1，输出 fps = src）；
    - 源是目标的整数倍（30→15、48→24）：整数步长 stride=src/dst，索引
      range(0, n, stride)，输出 fps = src/stride（**恰好等于** dst）；
    - 其余（30→24 这种非整数比）：按时间轴取整映射
      `idx[i] = round(i * src / dst)`，帧数 `m = round(n * dst / src)`，
      输出 fps = dst。降帧时表现为「每 5 帧丢 1 帧」，升帧时表现为「复制帧」。
    """
    n = int(n or 0)
    src = float(src_fps or 0)
    dst = float(dst_fps or 0)
    if n <= 0:
        return ([], dst if dst > 0 else (src if src > 0 else 24.0))
    if dst <= 0 or src <= 0 or abs(dst - src) < 1e-6:
        return (list(range(n)), src if src > 0 else (dst or 24.0))
    ratio = src / dst
    k = int(round(ratio))
    if src > dst and k >= 2 and abs(ratio - k) < 1e-6:
        return (list(range(0, n, k)), src / k)
    m = max(1, int(round(n * dst / src)))
    return ([min(n - 1, int(round(i * ratio))) for i in range(m)], dst)


def align_floor(min_frames=DEFAULT_MIN_FRAMES):
    """min_frames 按 17k+5 序列**下取**后的有效下限（0=无下限）。

    min_frames=125 ⇒ 124（125 不在序列）：这是「时长≥5s」与「帧数必须 17k+5」
    唯一能共存的口径，124 是满足 5s 的首个合法帧数（17×7+5）。
    """
    mf = int(min_frames or 0)
    if mf > FRAME_BASE:
        return FRAME_BASE + FRAME_STEP * ((mf - FRAME_BASE) // FRAME_STEP)
    return FRAME_BASE if mf > 0 else 0


def align_cap(max_frames=0):
    """max_frames 按 17k+5 序列**下取**后的有效上限（0=不限，小于基线时也归 0）。

    例：max_frames=124 ⇒ 124；max_frames=130 ⇒ 124；max_frames=107 ⇒ 107；
    max_frames=3 ⇒ 0（连 5 帧基线都不够 ⇒ 视作无法给出合法帧数，由调用方判冲突）。
    """
    cap = int(max_frames or 0)
    if cap <= 0 or cap < FRAME_BASE:
        return 0
    return FRAME_BASE + FRAME_STEP * ((cap - FRAME_BASE) // FRAME_STEP)


def align_conflict(min_frames=DEFAULT_MIN_FRAMES, max_frames=0):
    """安全阀是否与下限冲突：max_frames 下取后落在 min_frames 有效下限之下。

    只在给了 max_frames 时才可能冲突；max_frames=0（不限）恒为 False。
    """
    if int(max_frames or 0) <= 0:
        return False
    cap = align_cap(max_frames)
    return cap <= 0 or cap < max(align_floor(min_frames), FRAME_BASE)


def align_conflict_hint(min_frames, max_frames):
    """参数自相矛盾时的人话提示（max_frames 太小 vs min_frames 下限）。"""
    floor = max(align_floor(min_frames), FRAME_BASE)
    cap = align_cap(max_frames)
    return (f"max_frames 与 min_frames 冲突：max_frames={int(max_frames)} 按 17n+5 "
            f"下取只剩 {cap} 帧，低于 min_frames={int(min_frames)} 的有效下限 "
            f"{floor} 帧（=17×{((floor - FRAME_BASE) // FRAME_STEP)}+5）——"
            f"请提高 max_frames（≥{floor}）或降低 min_frames")


def align_17n5(n, min_frames=DEFAULT_MIN_FRAMES, max_frames=0):
    """向下取最大的 17k+5 且不小于下限（不超过 max_frames 安全阀）；不可达 None。

    序列：…，90，107，124，141，…
    - 下限也**按同一条序列下取**（min_frames=125 ⇒ 有效下限 124）：这是
      「时长≥5s」与「帧数必须 17k+5」两条约束的唯一共存解——124 是满足 5s 的
      首个合法帧数（17×7+5），因此 124 帧被接受、107 帧被拒。
    - `max_frames`（默认 0=不限）是**显存安全阀**：对齐结果若超过它，就重新向下取
      ≤ max_frames 的最大 17k+5（再判一次下限）。141→124 正是 24GB 卡 OOM 的解法。
    - 输出恒 ≤ n（向下取），绝不补帧：补的帧在 H3 末段会产生网格噪声。
    """
    n = int(n or 0)
    cap = align_cap(max_frames)
    if cap > 0 and n > cap:
        n = cap  # 安全阀先收窄候选范围：最大 17k+5 ≤ cap 由下面的下取给出
    if n < FRAME_BASE:
        return None
    best = FRAME_BASE + FRAME_STEP * ((n - FRAME_BASE) // FRAME_STEP)
    if best > n:  # 防御（整数运算不会走到，留作不变量断言）
        return None
    floor = align_floor(min_frames)
    return best if best >= floor else None


def align_hint(n, min_frames=DEFAULT_MIN_FRAMES):
    """对齐失败时给人话提示（时长不足 5s / 至少要多少帧才合法）。"""
    floor = max(align_floor(min_frames), FRAME_BASE)
    return (f"帧数 {int(n)} 不足：H3/Viggle 要求 17n+5 且时长≥5s"
            f"（@24fps 至少 {floor} 帧 = 17×{((floor - FRAME_BASE) // FRAME_STEP)}+5，"
            f"约 {floor / 24.0:.2f}s）——请延长驱动视频或加 fps；"
            f"确需短片段可设 align_frames=none 自担风险")


def even_size(tw, th):
    """目标尺寸取偶（H.264 单流要求偶数边；奇数边会被 imageio 补 1px ⇒ 几何错位）。"""
    tw, th = int(tw or 0), int(th or 0)
    return (max(2, tw - tw % 2) if tw > 0 else 0,
            max(2, th - th % 2) if th > 0 else 0)


def sharpness_score(img):
    """单帧清晰度 = Laplacian 方差（越大越清晰；动态模糊帧显著偏低）。

    numpy 手写 3×3 Laplacian（零 cv2 依赖，离线可测）；先降采样到最长边 256
    再算——清晰度是相对量，降采样不改变窗口内的相对排序，计算量 O(N)。
    """
    import numpy as np
    from PIL import Image

    g = img.convert("L")
    w, h = g.size
    scale = max(1.0, max(w, h) / 256.0)
    if scale > 1.0:
        g = g.resize((max(2, int(round(w / scale))),
                      max(2, int(round(h / scale)))), Image.BILINEAR)
    a = np.asarray(g, dtype=np.float32)
    lap = (a[1:-1, :-2] + a[1:-1, 2:] + a[:-2, 1:-1] + a[2:, 1:-1]
           - 4.0 * a[1:-1, 1:-1])
    return float(lap.var())


def pick_sharp_index(frames, window):
    """末尾 window 帧窗口内选最清晰帧 → 绝对索引（并列取更靠前者，少回退）。"""
    n = len(frames)
    win = max(1, min(int(window or 0), n))
    lo = n - win
    best_i, best_s = n - 1, -1.0
    for i in range(lo, n):
        s = sharpness_score(frames[i])
        if s > best_s:
            best_s, best_i = s, i
    return best_i


def color_match_lowfreq(src, ref, lowpass_frac=0.25):
    """低频色彩迁移（对齐参考帧色调基调，抑制多轮接力色偏累积）。

    out = blur(ref) + (src - blur(src))：参考帧的大尺度色彩/亮度 + 本帧细节。
    与 video_face.py 的 freq_sep 同构（那边取源帧基调+重绘细节，这边取基准帧
    基调+尾帧细节）。ref 尺寸不同时缩放到 src（低频匹配不关心像素对齐）。
    """
    import numpy as np
    from PIL import Image, ImageFilter

    src = src.convert("RGB")
    ref = ref.convert("RGB")
    if ref.size != src.size:
        ref = ref.resize(src.size, Image.LANCZOS)
    rad = max(2.0, min(src.size) * float(lowpass_frac))
    bl_s = np.asarray(src.filter(ImageFilter.GaussianBlur(radius=rad)),
                      dtype=np.float32)
    bl_r = np.asarray(ref.filter(ImageFilter.GaussianBlur(radius=rad)),
                      dtype=np.float32)
    arr = np.asarray(src, dtype=np.float32)
    out = np.clip(bl_r + (arr - bl_s), 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGB")


def audio_slice_span(n_frames, fps, start_frame=0, src_fps=0.0, sr=AUDIO_SR):
    """音轨切片区间 (起始采样, 采样数)。

    起点 = 帧窗起点对应的秒数（start/源fps；源 fps 未知按目标 fps 算），
    长度 = 保留帧数 / 目标 fps —— 与视频严格等长，mux 才不会截帧/对不上口型。
    """
    fps = float(fps or 0) or 24.0
    off = 0.0
    if start_frame and src_fps:
        off = float(start_frame) / float(src_fps)
    dur = float(n_frames) / fps
    return (max(0, int(round(off * sr))), max(0, int(round(dur * sr))))


# ---------- 探针 / 解码 / 编码 ----------

def _ffmpeg():
    """ffmpeg 可执行文件：优先系统 ffmpeg，其次 imageio-ffmpeg 自带静态二进制。"""
    import shutil

    exe = os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg")
    if exe and os.path.isfile(exe):
        return exe
    try:
        import imageio_ffmpeg  # 延迟导入（与 imageio 同生命周期）
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001 - 没装就报缺依赖，不猜路径
        raise RuntimeError("video.trim: 找不到 ffmpeg（系统 PATH 无、imageio_ffmpeg "
                           "也未安装）")


def _ffprobe():
    import shutil

    exe = os.environ.get("FFPROBE_BIN") or shutil.which("ffprobe")
    if exe and os.path.isfile(exe):
        return exe
    try:
        import imageio_ffmpeg
        cand = os.path.join(os.path.dirname(imageio_ffmpeg.get_ffmpeg_exe()),
                            "ffprobe")
        if os.path.isfile(cand):
            return cand
    except Exception:  # noqa: BLE001
        pass
    raise RuntimeError("video.trim: 找不到 ffprobe（系统 PATH 无 ffprobe）")


def _probe_imageio(path):
    """元数据兜底通道：imageio（自带静态 ffmpeg，宿主无 ffprobe 时也能跑）。"""
    import imageio.v2 as imageio

    reader = imageio.get_reader(path)
    try:
        meta = reader.get_meta_data() or {}
        size = meta.get("size") or (0, 0)
        return (float(meta.get("fps") or 24.0), int(size[0] or 0),
                int(size[1] or 0))
    finally:
        reader.close()


def _probe(path):
    """只读元数据 → (fps, width, height)。帧数不在这里查（解码时按实际帧计数）。

    两条通道：系统 ffprobe（快）→ imageio 元数据（自带静态 ffmpeg，宿主没装
    ffmpeg/ffprobe 时兜底，与 load-video 的解码口径一致）。
    """
    try:
        return _probe_ffprobe(path)
    except (RuntimeError, OSError) as e:  # 只吞「找不到 ffprobe」，解析失败照常报错
        print(f"[video-trim] {e} → 退回 imageio 取元数据", flush=True)
        return _probe_imageio(path)


def _probe_ffprobe(path):
    probe = subprocess.run(
        [_ffprobe(), "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate",
         "-of", "csv=p=0", path],
        capture_output=True, text=True, timeout=120)
    if probe.returncode != 0 or not probe.stdout.strip():
        raise ValueError(f"video.trim: ffprobe 解析失败 {path}: "
                         f"{(probe.stderr or '').strip()[:200]}")
    cols = probe.stdout.strip().splitlines()[0].split(",")
    w = int(float(cols[0] or 0))
    h = int(float(cols[1] or 0))

    def _rate(s):
        num, _, den = (s or "").partition("/")
        try:
            return float(num) / float(den) if den and float(den) else float(num)
        except (TypeError, ValueError):
            return 0.0

    fps = _rate(cols[2]) or _rate(cols[3] if len(cols) > 3 else "") or 24.0
    return (fps, w, h)


def _count_frames(path):
    """按实际解码计数总帧数（tail 模式需要它算 start = total - 尾长）。

    ffprobe 的 nb_frames 元数据在部分 mp4 缺失/不准，故用 -count_frames 全解
    计数（C 层无 pipe 传输开销，短片 <2s）；失败退 imageio 迭代计数。计数口径
    与 _decode_window 的解码帧数一致（同文件同解码器）。
    """
    try:
        probe = subprocess.run(
            [_ffprobe(), "-v", "error", "-select_streams", "v:0",
             "-count_frames", "-show_entries", "stream=nb_read_frames",
             "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=600)
        n = int((probe.stdout or "").strip() or 0)
        if n > 0:
            return n
    except (RuntimeError, OSError, ValueError) as e:
        print(f"[video-trim] ffprobe 计数失败（{e}）→ 退回 imageio", flush=True)
    import imageio.v2 as imageio

    reader = imageio.get_reader(path)
    n = 0
    try:
        for _ in reader:
            n += 1
    finally:
        reader.close()
    return n


def _decode_window(path, start=0, need=0):
    """流式解码 mp4，只保留 [start, start+need) 帧（need<=0 = 到尾）。

    为什么流式而不"整片解码再切"：1080p/1 分钟就有数 GB 的 raw 帧，
    只需要保留下游真正要用的那一段（通常 124 帧）。
    ffmpeg 通道不可用时退回 imageio 迭代（同样惰性，宿主没装 ffmpeg 也能跑）。
    """
    try:
        return _decode_window_ffmpeg(path, start, need)
    except (RuntimeError, OSError) as e:  # 「找不到 ffmpeg」才兜底；解码失败抛 ValueError
        print(f"[video-trim] {e} → 退回 imageio 解码", flush=True)
        return _decode_window_imageio(path, start, need)


def _decode_window_imageio(path, start=0, need=0):
    """imageio 惰性迭代版解码（兜底通道，与对象仓库同款解码器）。"""
    from PIL import Image
    import imageio.v2 as imageio

    src_fps, w, h = _probe(path)
    reader = imageio.get_reader(path)
    frames = []
    idx = -1
    try:
        for arr in reader:
            idx += 1
            if idx < int(start or 0):
                continue
            if need and len(frames) >= int(need):
                break
            frames.append(Image.fromarray(arr).convert("RGB"))
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"video.trim: 解码出 0 帧（start={start} / need={need} "
                         f"与源帧数不匹配？{path}）")
    return frames, src_fps, (w, h), idx + 1


def _decode_window_ffmpeg(path, start=0, need=0):
    """ffmpeg 裸流通道（快）：rawvideo rgb24 → PIL.frombytes。"""
    from PIL import Image

    src_fps, w, h = _probe(path)
    if w <= 0 or h <= 0:
        raise ValueError(f"video.trim: 源视频尺寸非法 {w}x{h}（{path}）")
    cmd = [_ffmpeg(), "-v", "error", "-i", path,
           "-f", "image2pipe", "-pix_fmt", "rgb24", "-vcodec", "rawvideo", "-"]
    err = tempfile.TemporaryFile()  # stderr 落地（管道写满会死锁）
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
    fsz = w * h * 3
    frames = []
    idx = -1
    try:
        while True:
            buf = proc.stdout.read(fsz)
            if not buf or len(buf) < fsz:
                break
            idx += 1
            if idx < int(start or 0):
                continue
            if need and len(frames) >= int(need):
                break
            frames.append(Image.frombytes("RGB", (w, h), buf))
    finally:
        try:
            proc.stdout.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:  # 解码器卡住：杀掉，别把 job 挂死
            proc.kill()
        if proc.returncode not in (0, None) and not frames:
            err.seek(0)
            msg = err.read().decode("utf-8", "replace")
            err.close()
            raise ValueError(f"video.trim: ffmpeg 解码失败 {path}: {msg[-300:]}")
        err.close()
    if not frames:
        raise ValueError(f"video.trim: 解码出 0 帧（start={start} / need={need} "
                         f"与源帧数不匹配？{path}）")
    return frames, src_fps, (w, h), idx + 1


def _decode_audio(path, sr=AUDIO_SR):
    """音轨 → (2, N) float32 ndarray；没有音轨返回 (None, None)。

    口径与对象仓库 encode_mp4 一致：32kHz、双声道、f32le 交错。
    """
    if not path or not os.path.isfile(path):
        return (None, None)
    try:
        raw = subprocess.run(
            [_ffmpeg(), "-v", "error", "-i", path, "-vn", "-ac", "2",
             "-ar", str(int(sr)), "-f", "f32le", "-"],
            capture_output=True, timeout=600)
        if raw.returncode != 0 or not raw.stdout:
            return (None, None)
        import numpy as np

        pcm = np.frombuffer(raw.stdout, dtype=np.float32)
        if pcm.size % 2:
            pcm = pcm[:-1]
        if pcm.size == 0:
            return (None, None)
        return (pcm.reshape(-1, 2).T.copy(), int(sr))
    except Exception as e:  # noqa: BLE001 - 音轨是尽力而为，不阻断主流程
        print(f"[video-trim] 音轨解码失败（忽略）: {e}", flush=True)
        return (None, None)


def _fit_frame(img, tw, th, mode):
    """单帧几何适配：cover 中心裁切 / contain 居中贴黑边 / stretch 硬拉伸。"""
    from PIL import Image

    w, h = img.size
    if tw <= 0 or th <= 0:
        return img
    mode = str(mode or "cover").lower()
    if mode == "stretch":
        return img.resize((tw, th), Image.LANCZOS)
    if mode == "contain":
        iw, ih = fit_inner(w, h, tw, th)
        canvas = Image.new("RGB", (tw, th), (0, 0, 0))
        canvas.paste(img.resize((iw, ih), Image.LANCZOS),
                     ((tw - iw) // 2, (th - ih) // 2))
        return canvas
    x, y, cw, ch = fit_crop(w, h, tw, th, "cover")
    box = img if (x, y, cw, ch) == (0, 0, w, h) else img.crop((x, y, x + cw, y + ch))
    return box.resize((tw, th), Image.LANCZOS)


def _schedule_cleanup(path, delay=600):
    """临时 mp4 的清收（对象仓 adopt 会把文件拷进自己的 video_dir，源可删）。"""
    def _rm():
        try:
            os.remove(path)
        except OSError:
            pass
        try:
            os.rmdir(os.path.dirname(path))
        except OSError:
            pass

    t = threading.Timer(float(delay), _rm)
    t.daemon = True
    t.start()


def _video_output(frames, fps, audio=None, sample_rate=None):
    """帧序列（+ 可选音轨）→ VIDEO 输出 data。

    - 无音轨：内存契约 {"frames","fps"}，由对象仓 put 时 encode_mp4 编码；
    - 有音轨：本算子直接 encode_mp4(audio=, sample_rate=) 落盘，返回**落盘形态**
      {"path","fps","num_frames"}（对象仓 put 走 `_adopt_video_file` 拷贝入库，
      不重编码 ⇒ 音轨不丢）。落盘失败则退回内存契约 + audio 字段（对象仓同样
      支持 audio/sample_rate 的 mux 契约），保证功能不因临时目录不可写而失败。
    """
    if audio is None or not sample_rate:
        return {"frames": frames, "fps": int(fps)}
    try:
        from app.video import encode_mp4  # 延迟导入：非服务端环境不得顶层 import

        tmp_dir = tempfile.mkdtemp(prefix="flowx-video-trim-")
        path = os.path.join(tmp_dir,
                            f"trim_{int(time.time() * 1000)}.mp4")
        meta = encode_mp4(frames, int(fps), path,
                          audio=audio, sample_rate=int(sample_rate))
        _schedule_cleanup(path)
        return {"path": meta["path"], "fps": int(fps),
                "num_frames": int(meta.get("num_frames") or len(frames)),
                "sample_rate": int(sample_rate)}
    except Exception as e:  # noqa: BLE001 - 落盘不可用 ⇒ 交给对象仓 mux
        print(f"[video-trim] 落盘 mux 失败（退回对象仓音轨契约）: {e}", flush=True)
        return {"frames": frames, "fps": int(fps),
                "audio": audio, "sample_rate": int(sample_rate)}


# ---------- 算子 ----------

def _load_source(video, path):
    """输入二选一 → (frames, src_fps, (w,h), src_path, src_total)。

    VIDEO 内存形态 {"frames"} 直接切片（无 path ⇒ 没有音轨可解）；
    落盘形态 {"path"} / 纯 path 走 ffmpeg 流式解码。
    """
    data = video if isinstance(video, dict) else None
    src_path = (data or {}).get("path") or (os.path.expanduser(str(path or "")) or "")
    if data and data.get("frames"):
        frames = list(data["frames"])
        src_fps = float(data.get("fps") or 24.0)
        w, h = frames[0].size
        return frames, src_fps, (w, h), (data.get("path") or ""), len(frames)
    if not src_path:
        raise ValueError("video.trim: 输入二选一——要么给 VIDEO 对象（video），"
                         "要么给服务端可读的 mp4 路径（path）")
    if not os.path.isfile(src_path):
        raise FileNotFoundError(f"video.trim: 视频文件不存在: {src_path}")
    return None, 0.0, (0, 0), src_path, 0


def _op_video_trim(video=None, path="", start=0, end=0, fps=24.0,
                   width=480, height=832, fit="cover",
                   align_frames="17n+5", min_frames=DEFAULT_MIN_FRAMES,
                   max_frames=0, max_duration=15.0, strip_audio=0,
                   tail_seconds=0.0, tail_frames=0, sharp_search=0,
                   cut_mode="aligned", color_ref=None):
    """驱动视频规格修整：帧窗（含尾部模式）→ fps → 时长 → 几何 → 17n+5 对齐
    （含安全阀）→ 清晰度选点 → 音轨。"""
    t0 = time.time()
    start = max(0, int(start or 0))
    end = int(end or 0)
    dst_fps = float(fps or 0)
    max_dur = float(max_duration or 0)
    max_frm = max(0, int(max_frames or 0))
    align_mode = str(align_frames or "17n+5").strip().lower()
    tail_sec = float(tail_seconds or 0)
    tail_frm = int(tail_frames or 0)
    sharp_n = max(0, int(sharp_search or 0))
    cut_mode = str(cut_mode or "aligned").strip().lower()
    if tail_sec > 0 and tail_frm > 0:
        raise ValueError("video.trim: tail_seconds 与 tail_frames 二选一，别同时给")
    use_tail = tail_sec > 0 or tail_frm > 0
    if use_tail and end > 0:
        raise ValueError("video.trim: tail 模式（从尾部裁）与显式 end 互斥——"
                         "尾段恒到片尾，请去掉 end 或改用 start/end 帧窗模式")
    if cut_mode not in ("aligned", "to_sharp"):
        raise ValueError(f"video.trim: cut_mode 只认 aligned/to_sharp，got {cut_mode}")
    if sharp_n > 0 and cut_mode == "to_sharp" and align_mode not in ("none", "off", "0"):
        pass  # 合法：先对齐再截到清晰帧（帧数不再是 17n+5，文档已注明是拼接素材）
    if color_ref is not None and not hasattr(color_ref, "convert"):
        raise ValueError("video.trim: color_ref 需为 IMAGE 对象（PIL）")

    frames, src_fps, (sw, sh), src_path, _total = _load_source(video, path)
    win = max(0, end - start) if end > 0 else 0
    if end > 0 and win <= 0:
        raise ValueError(f"video.trim: 帧窗非法 end={end} <= start={start}")

    # 尾部模式：start = total - 尾长（与显式 start 取 max =「不早于」约束）。
    # 落盘路径必须先计数（ffprobe -count_frames，按实际解码计数）。
    if use_tail:
        if frames is not None:
            total_n = len(frames)
            src_fps_eff = src_fps
        elif src_path:
            total_n = _count_frames(src_path)
            src_fps_eff = _probe(src_path)[0] if src_fps <= 0 else src_fps
        else:
            raise ValueError("video.trim: tail 模式需要 VIDEO 对象或 path")
        tail_len = tail_frm if tail_frm > 0 else int(round(tail_sec * src_fps_eff))
        tail_len = max(FRAME_BASE, tail_len)
        start_tail = max(0, total_n - tail_len)
        start = max(start, start_tail)
        print(f"[video-trim] tail 模式：total={total_n} 尾长={tail_len} 帧 "
              f"→ start={start}（衔接点预留）", flush=True)

    # 解码预算：给了 max_duration 就不必把整片读进内存（按目标 fps 估 + 一个
    # 契约周期的余量，供后续向下对齐 17k+5 时用）；tail 模式按尾长估
    if frames is None:
        need = 0
        if max_dur > 0 and dst_fps > 0:
            need = int(round(max_dur * dst_fps)) + FRAME_STEP + 2
        elif use_tail:
            need = tail_len + FRAME_STEP + 2
        limit = min(need, win) if (need and win) else (need or win)
        frames, src_fps, (sw, sh), decoded = _decode_window(
            src_path, start, limit)
        window_note = (f"win=[{start},{start + len(frames)})"
                       f"（解码 {decoded} 帧{'，含帧窗起点之前' if start else ''}）")
    else:
        total = len(frames)
        picked = frames[start:end if end > 0 else None]
        if win:
            picked = picked[:win]
        if not picked:
            raise ValueError(f"video.trim: 内存帧窗为空（start={start} / end={end} "
                             f"/ 共 {total} 帧）")
        frames = picked
        window_note = f"win=[{start},{start + len(frames)})/{total}（内存帧）"

    # fps 归一（整数步长丢帧 / 复制帧；同 fps 跳过）
    idx, out_fps = plan_frames(src_fps, dst_fps, len(frames))
    if idx != list(range(len(frames))):
        frames = [frames[i] for i in idx]
    print(f"[video-trim] {window_note} src_fps={src_fps:.3f} → fps={out_fps:.3f} "
          f"frames={len(frames)}", flush=True)

    # 时长上限（按目标 fps 截断）
    if max_dur > 0:
        lim = max(1, int(round(max_dur * out_fps)))
        if len(frames) > lim:
            print(f"[video-trim] max_duration={max_dur}s → 截到 {lim} 帧",
                  flush=True)
            frames = frames[:lim]

    # 比例适配（geometry）：cover 中心裁到精确 width×height
    tw, th = even_size(width, height)
    if tw and th:
        sw0, sh0 = frames[0].size
        frames = [_fit_frame(f, tw, th, fit) for f in frames]
        if (tw, th) != (int(width or 0), int(height or 0)):
            print(f"[video-trim] 目标尺寸取偶 {width}x{height} → {tw}x{th}"
                  f"（H.264 偶数边）", flush=True)
        crop = fit_crop(sw0, sh0, tw, th, fit)
        print(f"[video-trim] fit={fit} {sw0}x{sh0} → {tw}x{th} "
              f"crop={crop if str(fit).lower() == 'cover' else 'full'}", flush=True)
    else:
        print(f"[video-trim] 未给目标尺寸（width={width} height={height}）"
              f"→ 保持源几何 {frames[0].size}", flush=True)

    # 帧数对齐（H3 / Viggle 硬约束）+ 显存安全阀 max_frames
    if align_mode not in ("none", "off", "0"):
        aligned = align_17n5(len(frames), min_frames, max_frm)
        if aligned is None:
            if align_conflict(min_frames, max_frm):
                raise ValueError(f"video.trim: {align_conflict_hint(min_frames, max_frm)}")
            raise ValueError(f"video.trim: {align_hint(len(frames), min_frames)}")
        if aligned != len(frames):
            valve = f"（max_frames={max_frm} 安全阀）" if max_frm else ""
            print(f"[video-trim] 对齐 17n+5：{len(frames)} → {aligned} 帧{valve}",
                  flush=True)
        frames = frames[:aligned]
    else:
        print(f"[video-trim] align_frames=none（不校验 17n+5）", flush=True)
        if max_frm and len(frames) > max_frm:
            # 安全阀在 none 模式下退化为硬截断（无法再保证 17k+5，用户已自担）
            print(f"[video-trim] max_frames={max_frm} 安全阀硬截断："
                  f"{len(frames)} → {max_frm} 帧", flush=True)
            frames = frames[:max_frm]

    # 清晰度选点（多轮接力）：末尾 sharp_search 帧窗口内 Laplacian 方差最大者
    # 为衔接起点。last_frame 取「选定帧」本身；to_sharp 时 video 也截到该帧
    # （成片拼接素材——上一段截到衔接点，避免动作回跳/畸变带入下一轮）。
    cut_index = len(frames) - 1
    if sharp_n > 1 and len(frames) > 1:
        cut_index = pick_sharp_index(frames, sharp_n)
        print(f"[video-trim] sharp_search：末尾 {min(sharp_n, len(frames))} 帧 "
              f"→ 最清晰帧 idx={cut_index}（Laplacian 方差 "
              f"{sharpness_score(frames[cut_index]):.1f}，末帧 "
              f"{sharpness_score(frames[-1]):.1f}）", flush=True)
        if cut_mode == "to_sharp":
            frames = frames[:cut_index + 1]
            print(f"[video-trim] cut_mode=to_sharp：video 截到清晰帧 → "
                  f"{len(frames)} 帧（拼接素材，帧数不再是 17n+5）", flush=True)
    last_frame = frames[cut_index]
    if color_ref is not None:
        last_frame = color_match_lowfreq(last_frame, color_ref)
        print(f"[video-trim] color_ref 低频色彩迁移：last_frame 色调已对齐基准帧",
              flush=True)

    out_fps_i = max(1, int(round(out_fps)))
    audio, sr = (None, None)
    if not int(strip_audio or 0):
        if isinstance(video, dict) and video.get("audio") is not None:
            audio = video["audio"]
            sr = int(video.get("sample_rate") or AUDIO_SR)
            off, cnt = audio_slice_span(len(frames), out_fps, 0, 0, sr)
            try:
                audio = audio[:, off:off + cnt]
                if getattr(audio, "shape", (0, 0))[-1] == 0:
                    audio = None
            except Exception:  # noqa: BLE001 - 形态不合就放弃音轨
                audio = None
        elif src_path:
            audio, sr = _decode_audio(src_path, AUDIO_SR)
            if audio is not None:
                off, cnt = audio_slice_span(len(frames), out_fps, start,
                                            src_fps, sr)
                seg = audio[:, off:off + cnt]
                audio = seg if seg.shape[1] > 0 else None
                if audio is not None:
                    print(f"[video-trim] 音轨 {audio.shape[0]}ch {sr}Hz "
                          f"{audio.shape[1]} 采样（{audio.shape[1] / float(sr):.2f}s）",
                          flush=True)
    if audio is None:
        print("[video-trim] 无音轨（strip_audio=1 或源无声）", flush=True)

    w_out, h_out = frames[0].size
    print(f"[video-trim] done {time.time() - t0:.1f}s → {len(frames)} 帧 "
          f"{w_out}x{h_out} @ {out_fps_i}fps "
          f"（{len(frames) / float(out_fps_i):.2f}s）", flush=True)
    return {"video": _video_output(frames, out_fps_i, audio, sr),
            "last_frame": last_frame,
            "cut_index": int(cut_index),
            "fps": out_fps_i, "num_frames": len(frames),
            "width": w_out, "height": h_out}


def register(registry):
    registry = _VersionedRegistry(registry, OP_VERSION)
    registry.register(
        "video.trim",
        {"video": "VIDEO", "path": "STRING", "start": "INT", "end": "INT",
         "fps": "FLOAT", "width": "INT", "height": "INT", "fit": "STRING",
         "align_frames": "STRING", "min_frames": "INT", "max_frames": "INT",
         "max_duration": "FLOAT", "strip_audio": "INT",
         "tail_seconds": "FLOAT", "tail_frames": "INT", "sharp_search": "INT",
         "cut_mode": "STRING", "color_ref": "IMAGE"},
        {"video": "VIDEO", "last_frame": "IMAGE", "cut_index": "INT",
         "fps": "INT", "num_frames": "INT", "width": "INT", "height": "INT"},
        description="驱动视频规格修整（H3 / Viggle 硬约束）：帧窗裁剪 start/end"
                    "（或 tail_seconds/tail_frames 从尾部裁——多轮接力入口）→ "
                    "fps 归一（整数步长丢帧/复制）→ max_duration 截断 → 比例适配 "
                    "fit（cover=中心裁到精确 width×height，零黑边、几何对齐；"
                    "contain=等比+黑边；stretch=硬拉伸）→ 帧数对齐 17n+5"
                    "（向下取，不足 min_frames 报「时长不足 5s」）→ max_frames 显存安全阀"
                    "（默认 0=不限；3090/24GB 建议 124）→ sharp_search 清晰度选点"
                    "（末尾 N 帧窗口内 Laplacian 方差最大者为衔接起点，避开动态模糊"
                    "尾帧）+ cut_mode（aligned=video 保持 17n+5 对齐段供 references；"
                    "to_sharp=video 截到清晰帧供成片拼接）→ color_ref 低频色彩迁移"
                    "（last_frame 色调对齐基准帧，抑制接力色偏累积）→ 音轨按帧窗截取"
                    "。输出 video + last_frame（衔接帧 IMAGE，接 gen.image 做严格"
                    "续接）+ cut_index（清晰帧索引，成片拼接时上一段截到该帧）。"
                    "VIDEO 对象或服务端 path 二选一")(_op_video_trim)

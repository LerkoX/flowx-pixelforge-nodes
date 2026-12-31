"""mm-video-refs：参考媒体编排（纯本地，不调 API）。

MiniMax H3 参考媒体模式硬约束（与 _common/minimax_api.py 的 V2_MAX_* 同口径）：
  参考图 ≤9、参考视频 ≤3、参考音频 ≤3、混合总数 ≤12；
  参考音频必须搭配至少一个参考图或参考视频；
  每类总时长 ≤15.08s，单个片段 2~15.08s；体积 image ≤30MiB / video ≤50MiB / audio ≤15MiB。
图片建议由 mm-image-load 逐张加载（带预览），本节点按编号接它们的 path——
这样画布上每张参考图都看得见，不会出现「路径填错却不知道」。
"""
import json
import os
import shutil
import subprocess

from flowx_client import emit, param
from mm_image_probe import inspect_image

MAX_IMAGES = 9
MAX_VIDEOS = 3
MAX_AUDIOS = 3
MAX_TOTAL = 12
VIDEO_EXT = (".mp4", ".mov")
AUDIO_EXT = (".mp3", ".wav")
VIDEO_MAX_BYTES = 50 * 1024 * 1024
AUDIO_MAX_BYTES = 15 * 1024 * 1024
CLIP_MIN_S = 2.0
CLIP_MAX_S = 15.08
KIND_TOTAL_MAX_S = 15.08


def _is_url(s):
    return s.startswith(("http://", "https://", "mm_file://", "data:"))


def _probe_duration(path):
    """ffprobe 读时长（秒）；不可用或解析失败返回 None（跳过时长校验）。"""
    exe = shutil.which("ffprobe")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", path],
            capture_output=True, text=True, timeout=30).stdout.strip()
        return float(out) if out else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _check_clip(path, kind, exts, max_bytes, tag, warnings):
    """校验单个视频/音频片段，返回时长（未知则 None）。"""
    p = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(p):
        raise ValueError("%s: %s 不存在：%s" % (tag, kind, p))
    ext = os.path.splitext(p)[1].lower()
    if ext not in exts:
        raise ValueError("%s: 不支持的%s格式 %r（仅 %s）"
                         % (tag, kind, ext, "/".join(exts)))
    size = os.path.getsize(p)
    if size > max_bytes:
        raise ValueError("%s: %s %.1fMB 超过云端 %dMiB 上限"
                         % (tag, kind, size / 1048576, max_bytes // 1048576))
    dur = _probe_duration(p)
    if dur is None:
        warnings.append("提示：未能读取 %s 时长（ffprobe 不可用或解析失败），"
                        "云端会自行校验 2~15.08s" % os.path.basename(p))
    elif not (CLIP_MIN_S <= dur <= CLIP_MAX_S):
        raise ValueError("%s: %s 时长 %.2fs 超出云端 %.2f~%.2fs 范围"
                         % (tag, os.path.basename(p), dur, CLIP_MIN_S, CLIP_MAX_S))
    return dur


def build_refs(images=(), videos=(), audios=()):
    tag = "mm-video-refs"
    warnings = []
    img_paths = []
    for i, v in enumerate(images, 1):
        s = str(v or "").strip()
        if not s:
            continue
        if _is_url(s):
            img_paths.append(s)
            continue
        info = inspect_image(s, tag="%s(image_%d)" % (tag, i))
        img_paths.append(info["path"])
        if info["warnings"]:
            warnings.append(info["warnings"])
    if len(img_paths) > MAX_IMAGES:
        raise ValueError("%s: 参考图最多 %d 张（当前 %d）" % (tag, MAX_IMAGES, len(img_paths)))

    vid_paths, vid_total = [], 0.0
    for s in videos:
        s = str(s or "").strip()
        if not s:
            continue
        if _is_url(s):
            vid_paths.append(s)
            continue
        d = _check_clip(s, "视频", VIDEO_EXT, VIDEO_MAX_BYTES, tag, warnings)
        vid_paths.append(os.path.abspath(os.path.expanduser(s)))
        vid_total += d or 0.0
    if len(vid_paths) > MAX_VIDEOS:
        raise ValueError("%s: 参考视频最多 %d 个（当前 %d）" % (tag, MAX_VIDEOS, len(vid_paths)))

    aud_paths, aud_total = [], 0.0
    for s in audios:
        s = str(s or "").strip()
        if not s:
            continue
        if _is_url(s):
            aud_paths.append(s)
            continue
        d = _check_clip(s, "音频", AUDIO_EXT, AUDIO_MAX_BYTES, tag, warnings)
        aud_paths.append(os.path.abspath(os.path.expanduser(s)))
        aud_total += d or 0.0
    if len(aud_paths) > MAX_AUDIOS:
        raise ValueError("%s: 参考音频最多 %d 个（当前 %d）" % (tag, MAX_AUDIOS, len(aud_paths)))

    total = len(img_paths) + len(vid_paths) + len(aud_paths)
    if total > MAX_TOTAL:
        raise ValueError("%s: 参考媒体混合总数最多 %d（当前 %d）" % (tag, MAX_TOTAL, total))
    if aud_paths and not (img_paths or vid_paths):
        raise ValueError("%s: 参考音频必须搭配至少一个参考图或参考视频" % tag)
    if vid_total > KIND_TOTAL_MAX_S:
        raise ValueError("%s: 参考视频总时长 %.2fs 超过云端 %.2fs 上限"
                         % (tag, vid_total, KIND_TOTAL_MAX_S))
    if aud_total > KIND_TOTAL_MAX_S:
        raise ValueError("%s: 参考音频总时长 %.2fs 超过云端 %.2fs 上限"
                         % (tag, aud_total, KIND_TOTAL_MAX_S))
    if total == 0:
        warnings.append("提示：未接任何参考媒体 → 纯文生视频，mm-video-size 的 ratio 必须给具体比例"
                        "（adaptive 会被云端拒绝）")
    warnings.append("提示：参考媒体模式与首尾帧模式互斥——不要同时接 mm-video-frames")

    summary = "图 %d · 视频 %d · 音频 %d（共 %d/%d）" % (
        len(img_paths), len(vid_paths), len(aud_paths), total, MAX_TOTAL)
    # 空列表输出**空串**而不是 "[]"：Studio 渲染绑定时会把空数组变成 Go 占位串
    # （`<[]interface {} Value>`），下游当路径用会报「本地文件不存在」。
    return {"ref_images": json.dumps(img_paths, ensure_ascii=False) if img_paths else "",
            "ref_videos": json.dumps(vid_paths, ensure_ascii=False) if vid_paths else "",
            "ref_audio": json.dumps(aud_paths, ensure_ascii=False) if aud_paths else "",
            "n_images": len(img_paths), "n_videos": len(vid_paths),
            "n_audios": len(aud_paths), "summary": summary,
            "warnings": "\n".join(warnings)}


def main():
    # 显式逐个读取（不用循环拼名字）：_tools/check-node-params.py 按字面量核对
    # flowx.json 的 parameters / env 声明，动态拼名会被判为「未声明参数」。
    images = [
        param("image_1", ""), param("image_2", ""), param("image_3", ""),
        param("image_4", ""), param("image_5", ""), param("image_6", ""),
        param("image_7", ""), param("image_8", ""), param("image_9", ""),
    ]
    videos = [v.strip() for v in param("videos", "").replace("\n", ",").split(",") if v.strip()]
    audios = [v.strip() for v in param("audios", "").replace("\n", ",").split(",") if v.strip()]
    out = build_refs(images, videos, audios)
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[mm-video-refs] %s" % out["summary"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

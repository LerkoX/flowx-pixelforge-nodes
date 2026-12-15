"""video-concat：多段视频拼接为长视频（长视频工作流的合成收尾）。

逐段下载推理服务视频对象 → 按需裁剪 → ffmpeg 拼接（重编码）→ 落盘。
纯本地节点（ffmpeg 在 Studio 机器执行），不消耗推理服务 GPU。

v1.1.0 新增（匹配帧硬切，向后兼容）：
- trim_starts：每段起始裁帧数（逗号分隔，如 "0,2"）
- match_frames=1：自动搜索每段接缝的最佳切点——在前段末尾/后段开头窗口内
  按「姿态差分(MAD) + 运动速度连续性」评分选帧（"匹配帧硬切"，自动计算每段
  起止帧并丢弃第二段缓起帧），可与 trim_starts 叠加（trim_starts 作起始下限）
- match_search：匹配帧搜索窗口（默认 8 帧）
- color_match=1：相邻段自动色彩匹配（后段 RGB 增益对齐前段末帧，消除曝光跳变）
- audio_mode：auto（默认，全部有音轨才拼音频+acrossfade）/ first（只保留第一段
  音轨并补静音到总时长，适合后段无音轨、TTS 交给 audio-replace）/ none
- 固定重编码 + setpts=PTS-STARTPTS 重置时间戳，并对齐音视频总时长；输出 cuts
  （每段起止帧/接缝评分/色彩增益 JSON）便于排查。

画布组件经 mediaVideoOutput 直读落盘文件内嵌播放（同 save-video）。
"""
import json
import math
import os
import re
import subprocess
import tempfile
import time

from flowx_client import emit, get_bytes, param, token

_TH_W, _TH_H = 32, 57  # 匹配/色彩分析缩略尺寸（小、快、抗噪）


def sanitize(s):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)


def _parse_fps(text):
    try:
        if "/" in text:
            n, _, d = text.partition("/")
            n, d = float(n), float(d) if d else 1.0
            return n / d if d and n else 0.0
        return float(text or 0)
    except (TypeError, ValueError):
        return 0.0


def _probe(path):
    """ffprobe：fps / 是否有音轨（不依赖 nb_frames，帧数以解码计数为准）。"""
    pr = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", path],
        capture_output=True, text=True, timeout=60)
    fps = _parse_fps((pr.stdout or "").strip().splitlines()[0] if (pr.stdout or "").strip() else "")
    pa = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=codec_type", "-of", "csv=p=0", path],
        capture_output=True, text=True, timeout=60)
    return fps or 24.0, bool((pa.stdout or "").strip())


def _decode_small(path, pix_fmt="gray"):
    """ffmpeg 解码缩略帧序列：返回 (frames, w, h)。gray→bytes；rgb24→rgb bytes。"""
    vf = f"scale={_TH_W}:{_TH_H},format={pix_fmt}"
    pr = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-vf", vf,
         "-f", "rawvideo", "-"], capture_output=True, timeout=300)
    if pr.returncode != 0:
        raise RuntimeError(f"decode failed: {pr.stderr[-300:]!r}")
    bpp = 1 if pix_fmt == "gray" else 3
    fsize = _TH_W * _TH_H * bpp
    data = pr.stdout
    return [data[i:i + fsize] for i in range(0, len(data) - fsize + 1, fsize)]


def _mad(a, b):
    if not a or not b:
        return 0.0
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def _rgb_means(frames):
    out = []
    for fr in frames:
        n = len(fr) // 3
        if n <= 0:
            out.append((1.0, 1.0, 1.0))
            continue
        r = sum(fr[0::3]) / n
        g = sum(fr[1::3]) / n
        b = sum(fr[2::3]) / n
        out.append((max(r, 1.0), max(g, 1.0), max(b, 1.0)))
    return out


def _parse_trim_starts(raw, n):
    vals = []
    for s in str(raw or "").split(","):
        s = s.strip()
        if not s:
            continue
        v = int(float(s))
        if v < 0:
            raise ValueError(f"trim_starts 不能为负数：{raw!r}")
        vals.append(v)
    vals += [0] * (n - len(vals))
    return vals[:n]


def _match_plan(grays, base_starts, search):
    """匹配帧硬切：为每段接缝选最佳 (前段尾裁, 后段额外起裁)。

    评分 = 姿态差 MAD(A[e],B[s]) + 1.5*|v_prev - v_next|
    （v_prev=A[e-1]→A[e]，v_next=B[s]→B[s+1]；速度取邻近单步缩略帧差）。
    """
    n = len(grays)
    lens = [len(g) for g in grays]
    starts = list(base_starts)
    ends = [lens[i] for i in range(n)]  # exclusive
    seams = []
    for i in range(n - 1):
        A, B = grays[i], grays[i + 1]
        a_start = starts[i]
        b_base = base_starts[i + 1]
        best = None
        max_tail = min(search, lens[i] - a_start - 2)
        max_head = min(search, lens[i + 1] - b_base - 2)
        for tail in range(0, max(0, max_tail) + 1):
            e = lens[i] - 1 - tail
            if e <= a_start:
                continue
            v_prev = _mad(A[e - 1], A[e])
            for extra in range(0, max(0, max_head) + 1):
                s = b_base + extra
                if s >= lens[i + 1] - 1:
                    continue
                v_next = _mad(B[s], B[s + 1])
                pose = _mad(A[e], B[s])
                score = pose + 1.5 * abs(v_next - v_prev)
                # 轻微偏好不裁（保持时长）
                score += 0.03 * (tail + extra)
                if best is None or score < best["score"]:
                    best = {"tail_drop": tail, "head_trim": s,
                            "pose_mad": round(pose, 3),
                            "v_prev": round(v_prev, 3),
                            "v_next": round(v_next, 3),
                            "score": round(score, 3)}
        if best is None:
            raise RuntimeError(
                f"match_frames: 接缝 {i} 找不到可用匹配帧（段过短或 match_search=0）")
        ends[i] = lens[i] - best["tail_drop"]
        starts[i + 1] = best["head_trim"]
        seams.append({"seam": i, **best,
                      "seg_prev_end": ends[i], "seg_next_start": starts[i + 1]})
    return starts, ends, seams


def _color_gains(rgb_means, starts, ends):
    """相邻段色彩匹配：后段首帧增益对齐前段末帧（含前段已施加增益）。

    gain = 前段末帧(已匹配后)均值 / 后段首帧均值，clamp [0.85, 1.20]。
    """
    n = len(rgb_means)
    gains = [(1.0, 1.0, 1.0)] * n
    prev_last_adj = None
    for i in range(n):
        if i > 0 and prev_last_adj is not None:
            cur_first = rgb_means[i][min(starts[i], len(rgb_means[i]) - 1)]
            g = []
            for c in range(3):
                k = prev_last_adj[c] / max(cur_first[c], 1.0)
                k = max(0.85, min(1.20, k))
                g.append(round(k, 4))
            gains[i] = tuple(g)
        last_idx = min(max(ends[i] - 1, starts[i]), len(rgb_means[i]) - 1)
        base = rgb_means[i][last_idx]
        prev_last_adj = tuple(base[c] * gains[i][c] for c in range(3))
    return gains


def main():
    url = param("service_url").rstrip("/")
    raw = param("videos")
    xfade = param("crossfade", 0.5, float)
    prefix = sanitize(param("filename_prefix", "flowx-long"))
    out_dir = os.path.expanduser(param("output_dir", "~/flowx-output"))
    trim_raw = param("trim_starts", "")
    match_frames = int(float(param("match_frames", 0) or 0))
    match_search = int(float(param("match_search", 8) or 8))
    color_match = int(float(param("color_match", 0) or 0))
    audio_mode = str(param("audio_mode", "auto") or "auto").strip().lower()
    if audio_mode not in ("auto", "first", "none"):
        raise ValueError(f"audio_mode 只支持 auto|first|none，收到 {audio_mode!r}")
    match_search = max(0, min(60, match_search))
    tok = token()

    ids = [s.strip() for s in raw.split(",") if s.strip()]
    if len(ids) < 2:
        raise RuntimeError(f"videos 至少需要 2 段，收到 {len(ids)}: {raw!r}")

    with tempfile.TemporaryDirectory(prefix="flowx-cc-") as td:
        srcs, fps_list, audio_flags, grays = [], [], [], []
        for i, vid in enumerate(ids):
            data = get_bytes(url, f"/videos/{vid}", tok, timeout=600)
            p = os.path.join(td, f"seg{i}.mp4")
            with open(p, "wb") as f:
                f.write(data)
            srcs.append(p)
            fps, has_a = _probe(p)
            fps_list.append(fps)
            audio_flags.append(has_a)
            grays.append(_decode_small(p, "gray"))
            print(f"[concat] seg{i} video={vid} {len(data)} bytes "
                  f"fps={fps:g} frames={len(grays[-1])} audio={has_a}", flush=True)

        n = len(srcs)
        base_starts = _parse_trim_starts(trim_raw, n)
        for i, v in enumerate(base_starts):
            if v >= max(1, len(grays[i]) - 1):
                raise ValueError(
                    f"trim_starts[{i}]={v} 超过段长度 {len(grays[i])} 帧")

        starts = list(base_starts)
        ends = [len(g) for g in grays]
        seams = []
        if match_frames:
            starts, ends, seams = _match_plan(grays, base_starts, match_search)
            for sm in seams:
                print(f"[concat] match seam{sm['seam']}: "
                      f"seg{sm['seam']} end={sm['seg_prev_end']} "
                      f"seg{sm['seam']+1} start={sm['seg_next_start']} "
                      f"(pose_mad={sm['pose_mad']} v_prev={sm['v_prev']} "
                      f"v_next={sm['v_next']} score={sm['score']})", flush=True)

        gains = [(1.0, 1.0, 1.0)] * n
        if color_match:
            rgb_means = [_rgb_means(_decode_small(p, "rgb24")) for p in srcs]
            gains = _color_gains(rgb_means, starts, ends)
            for i, g in enumerate(gains):
                if i == 0 or any(abs(x - 1.0) > 0.002 for x in g):
                    print(f"[concat] color_match seg{i}: "
                          f"rgb gain=({g[0]},{g[1]},{g[2]})", flush=True)

        # 各段保留帧数/时长
        kept_frames = [max(1, ends[i] - starts[i]) for i in range(n)]
        base_fps = round(fps_list[0], 6) or 24.0
        total_dur = sum(kept_frames[i] / (fps_list[i] or base_fps)
                        for i in range(n))

        # 视频链：trim + setpts + 色彩匹配 + fps/format 归一
        vparts = []
        for i in range(n):
            vf = [f"trim=start_frame={starts[i]}:end_frame={ends[i]}",
                  "setpts=PTS-STARTPTS"]
            g = gains[i]
            if any(abs(x - 1.0) > 0.002 for x in g):
                vf.append(f"colorchannelmixer=rr={g[0]}:gg={g[1]}:bb={g[2]}")
            vf.append(f"fps={base_fps}")
            vf.append("format=yuv420p")
            vparts.append(f"[{i}:v]{','.join(vf)}[v{i}]")
        v_in = "".join(f"[v{i}]" for i in range(n))
        vparts.append(f"{v_in}concat=n={n}:v=1:a=0[vout]")

        # 音频链
        afilter, amap = None, None
        if audio_mode != "none":
            use_idx = None
            if audio_mode == "first":
                if audio_flags[0]:
                    use_idx = [0]
            else:  # auto
                if all(audio_flags):
                    use_idx = list(range(n))
            if use_idx:
                aparts = []
                for k, i in enumerate(use_idx):
                    fps_i = fps_list[i] or base_fps
                    s0 = starts[i] / fps_i
                    s1 = ends[i] / fps_i
                    aparts.append(
                        f"[{i}:a]atrim=start={s0:.6f}:end={s1:.6f},"
                        f"asetpts=PTS-STARTPTS,"
                        f"aformat=sample_rates=48000:channel_layouts=stereo[a{k}]")
                if audio_mode == "first":
                    afilter = ";".join(aparts) + (
                        f";[a0]apad=whole_dur={total_dur:.6f},"
                        f"atrim=0:{total_dur:.6f},asetpts=PTS-STARTPTS[aout]")
                    amap = "[aout]"
                elif xfade > 0 and len(use_idx) > 1:
                    cur = "a0"
                    for k in range(1, len(use_idx)):
                        nxt = f"ax{k}"
                        aparts.append(
                            f"[{cur}][a{k}]acrossfade=d={xfade}[{nxt}]")
                        cur = nxt
                    afilter = ";".join(aparts) + (
                        f";[{cur}]apad=whole_dur={total_dur:.6f},"
                        f"atrim=0:{total_dur:.6f},asetpts=PTS-STARTPTS[aout]")
                    amap = "[aout]"
                else:
                    a_in = "".join(f"[a{k}]" for k in range(len(use_idx)))
                    aparts.append(
                        f"{a_in}concat=n={len(use_idx)}:v=0:a=1,"
                        f"apad=whole_dur={total_dur:.6f},"
                        f"atrim=0:{total_dur:.6f},asetpts=PTS-STARTPTS[aout]")
                    afilter = ";".join(aparts)
                    amap = "[aout]"
            else:
                print("[concat] 无可用音轨或 audio_mode 退化 → 纯视频输出",
                      flush=True)

        fc = ";".join(vparts) + (";" + afilter if afilter else "")

        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(
            out_dir, f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
        cmd = (["ffmpeg", "-y"]
               + sum((["-i", p] for p in srcs), [])
               + ["-filter_complex", fc, "-map", "[vout]"]
               + (["-map", amap] if amap else [])
               + ["-c:v", "libx264", "-preset", "fast", "-crf", "18",
                  "-pix_fmt", "yuv420p"]
               + (["-c:a", "aac", "-b:a", "128k"] if amap else [])
               + ["-t", f"{total_dur:.6f}",
                  "-movflags", "+faststart", out])
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=1800)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg concat failed: {r.stderr[-500:]}")

    # 时长（ffprobe）
    pr = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "json", out], capture_output=True, text=True, timeout=60)
    dur = 0.0
    try:
        dur = round(float(json.loads(pr.stdout)["format"]["duration"]), 3)
    except Exception:  # noqa: BLE001 - probe 失败不阻塞产出
        pass
    plan = {
        "segments": [
            {"index": i, "start": starts[i], "end": ends[i],
             "kept": kept_frames[i], "fps": fps_list[i],
             "has_audio": audio_flags[i],
             "color_gain": [round(x, 4) for x in gains[i]]}
            for i in range(n)],
        "seams": seams,
        "audio_mode": audio_mode,
        "crossfade": xfade,
        "match_frames": bool(match_frames),
        "color_match": bool(color_match),
        "duration": dur,
    }
    cuts = json.dumps(plan, ensure_ascii=False)
    print(f"[concat] {n} segments -> {out} "
          f"({os.path.getsize(out)} bytes, {dur}s) cuts={cuts}", flush=True)
    emit(file_path=out, duration=dur, segments=n, cuts=cuts)


if __name__ == "__main__":
    main()

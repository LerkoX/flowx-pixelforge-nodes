"""audio-replace：用本地音频文件（TTS 台词/旁白 mp3/wav）替换或叠加视频音轨。

v1.1.0：
- 支持源视频**无音轨**（如 tela audio_mode=none 纯视频）：自动从目标音频或
  静音底开始混音，不再因缺 [0:a] 报错。
- 混音后音轨统一补齐/截断到视频时长（apad + atrim + setpts），避免输出音频
  短于视频。
- volumes 参数：每条音频音量（逗号分隔，默认 1.0），替代手工 volume 调大。
- 向后兼容：keep_original=1 且源有音轨时，原音轨压低后与新音频混音。
"""
import json
import os
import subprocess
import tempfile

from executor_base import run_op
from flowx_client import emit, get_bytes, param, token


def _has_audio(path):
    try:
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=codec_type", "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=60)
        return bool((pr.stdout or "").strip())
    except Exception:
        return False


def _duration(path):
    try:
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", path], capture_output=True, text=True, timeout=60)
        d = float((pr.stdout or "").strip())
        return d if d > 0 else 0.0
    except Exception:
        return 0.0


def main_impl():
    url = param("service_url").rstrip("/")
    vid = param("video")
    local_path = os.path.expanduser(os.environ.get("FLOWX_PARAM_PATH", "") or "")
    tok = token()
    audios = [s.strip() for s in param("audio_files", "").split(",") if s.strip()]
    delays = [s.strip() for s in param("delays", "").split(",") if s.strip()] or ["0"]
    delays += ["0"] * (len(audios) - len(delays))
    volumes = [s.strip() for s in param("volumes", "").split(",") if s.strip()]
    volumes += ["1.0"] * (len(audios) - len(volumes))
    keep = int(param("keep_original", 0) or 0)
    out_dir = os.path.expanduser(param("output_dir", "~/flowx-output"))
    os.makedirs(out_dir, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="flowx-amix-") as td:
        src = local_path or os.path.join(td, "in.mp4")
        if not local_path:
            data = get_bytes(url, f"/videos/{vid}", tok, timeout=600)
            with open(src, "wb") as f:
                f.write(data)
        dur = _duration(src) or 0.0
        has_audio = _has_audio(src)
        if not audios and keep:
            print("[audio-replace] 无替换音频且 keep_original=1，直接透传", flush=True)

        out = os.path.join(td, "out.mp4")
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", src]
        for a in audios:
            if not os.path.isfile(a):
                raise RuntimeError(f"audio file not found: {a}")
            cmd += ["-i", a]

        fc = []
        amap = None
        if not audios:
            if keep and has_audio:
                amap = "0:a"
            else:
                amap = None
        else:
            # 每条音频：adelay 对齐 + 音量
            parts = []
            for i, a in enumerate(audios):
                ms = max(0, int(float(delays[i]) * 1000))
                vol = volumes[i]
                chain = f"[{i+1}:a]adelay={ms}:all=1"
                if vol not in ("1", "1.0", ""):
                    chain += f",volume={vol}"
                parts.append(chain + f"[t{i}]")
            fc += parts
            labels = [f"[t{i}]" for i in range(len(audios))]

            if keep and has_audio:
                fc.append(f"[0:a]volume={param('original_volume', '0.25')}[bg]")
                mix_in = "".join(["[bg]"] + labels)
                n = 1 + len(audios)
                fc.append(f"{mix_in}amix=inputs={n}:duration=longest:dropout_transition=0[mix]")
                amap = "[mix]"
            elif keep and not has_audio:
                # 源无音轨但 keep_original=1：补静音底再混，输出音轨仍覆盖全程
                fc.append(f"anullsrc=channel_layout=stereo:sample_rate=48000,apad=whole_dur={dur:.6f if dur > 0 else 60.0:.6f}[bg]")
                mix_in = "".join(["[bg]"] + labels)
                n = 1 + len(audios)
                fc.append(f"{mix_in}amix=inputs={n}:duration=longest:dropout_transition=0[mix]")
                amap = "[mix]"
            elif len(audios) > 1:
                fc.append(f"{''.join(labels)}amix=inputs={len(audios)}:duration=longest:dropout_transition=0[mix]")
                amap = "[mix]"
            else:
                amap = "[t0]"

            # 补齐/截断到视频时长
            if dur > 0:
                if amap in ("[mix]", "[t0]") or (keep and has_audio):
                    fc.append(f"{amap}apad=whole_dur={dur:.6f},atrim=0:{dur:.6f},asetpts=PTS-STARTPTS[outa]")
                    amap = "[outa]"
            else:
                fc.append(f"{amap}asetpts=PTS-STARTPTS[outa]")
                amap = "[outa]"

        full = ";".join(fc) if fc else None
        if full:
            cmd += ["-filter_complex", full, "-map", "0:v", "-map", amap,
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "128k"]
            if dur > 0:
                cmd += ["-t", f"{dur:.6f}"]
        elif amap is None:
            cmd += ["-an"]
        else:
            cmd += ["-map", "0:v", "-map", amap, "-c:v", "copy", "-c:a", "aac", "-b:a", "128k"]
            if dur > 0:
                cmd += ["-t", f"{dur:.6f}"]
        cmd += ["-movflags", "+faststart", out]
        print(f"[audio-replace] cmd: {' '.join(cmd[:8])}... has_audio={has_audio} dur={dur} audios={len(audios)} keep={keep}", flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {r.stderr[-600:]}")
        base = os.path.basename(src).rsplit('.', 1)[0]
        final = os.path.join(out_dir, f"{base}_mixed.mp4")
        os.replace(out, final)

    print("```flowx-yaml")
    print(f'file_path: {json.dumps(final)}')
    print("```")
    return final


def main():
    run_op(main_impl)


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()

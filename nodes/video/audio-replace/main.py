"""audio-replace：用本地音频文件替换视频音轨（TTS 台词配音等）。
audio_files：逗号分隔的本地 mp3/wav 路径；delays：对应起始秒（逗号，默认 0）。
环境音垫底可选：keep_original=1 时原视频音轨压低混入。"""
import os, subprocess, tempfile
from executor_base import run_op
from flowx_client import param, ref, get_bytes, post_bytes, token


def main():
    url = param("service_url").rstrip("/")
    vid = param("video")
    local_path = os.path.expanduser(os.environ.get("FLOWX_PARAM_PATH", "") or "")
    tok = token()
    audios = [s.strip() for s in param("audio_files", "").split(",") if s.strip()]
    delays = [s.strip() for s in param("delays", "").split(",") if s.strip()] or ["0"]
    delays += ["0"] * (len(audios) - len(delays))
    keep = int(param("keep_original", 0) or 0)
    out_dir = os.path.expanduser(param("output_dir", "~/flowx-output"))
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="flowx-amix-") as td:
        src = local_path or os.path.join(td, "in.mp4")
        if not local_path:
            data = get_bytes(url, f"/videos/{vid}", tok, timeout=600)
            with open(src, "wb") as f:
                f.write(data)
        out = os.path.join(td, "out.mp4")
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", src]
        for a in audios:
            cmd += ["-i", a]
        fc, amap = [], None
        if audios:
            if keep:
                fc.append(f"[0:a]volume={param('original_volume', '0.25')}[bg]")
                chains, cur = [], "bg"
                for i in range(len(audios)):
                    nxt = f"a{i}"
                    chains.append(f"[{cur}][{i+1}:a]adelay={int(float(delays[i])*1000)}:all=1[{nxt}]")
                    cur = nxt
                fc += chains
                amap = f"[{cur}]"
            else:
                chains, cur = [], "0:a"
                for i in range(len(audios)):
                    nxt = f"a{i}"
                    chains.append(f"[{cur}][{i+1}:a]adelay={int(float(delays[i])*1000)}:all=1[{nxt}]")
                    cur = nxt
                fc.append(";".join(chains))
                amap = f"[{cur}]"
        full = ";".join(fc) if fc else None
        if full:
            cmd += ["-filter_complex", full, "-map", "0:v", "-map", amap,
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "128k"]
        else:
            cmd += ["-an"]
        cmd += ["-movflags", "+faststart", out]
        subprocess.run(cmd, check=True, timeout=1800)
        final = os.path.join(out_dir, f"{os.path.basename(src).rsplit('.',1)[0]}_mixed.mp4")
        os.replace(out, final)
    import json
    print("```flowx-yaml")
    print(f'file_path: {json.dumps(final)}')
    print("```")


if __name__ == "__main__":
    main()

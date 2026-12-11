"""video-crop：视频画面裁切（去字幕带等）。下载 VIDEO 对象 → ffmpeg crop → 上传。"""
import os, subprocess, tempfile
from executor_base import run_op
from flowx_client import param, ref, get_bytes, post_bytes, token


def main():
    url = param("service_url").rstrip("/")
    vid = param("video")
    local_path = os.path.expanduser(os.environ.get("FLOWX_PARAM_PATH", "") or "")
    tok = token()
    w = int(param("crop_w", 0) or 0)
    h = int(param("crop_h", 0) or 0)
    x = int(param("crop_x", 0) or 0)
    y = int(param("crop_y", 0) or 0)
    with tempfile.TemporaryDirectory(prefix="flowx-crop-") as td:
        src = local_path or os.path.join(td, "in.mp4")
        if not local_path:
            data = get_bytes(url, f"/videos/{vid}", tok, timeout=600)
            with open(src, "wb") as f:
                f.write(data)
        out = os.path.join(td, "out.mp4")
        vf = f"crop={w}:{h}:{x}:{y}" if w and h else None
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", src]
        if vf:
            cmd += ["-vf", vf]
        cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "18",
                "-pix_fmt", "yuv420p", "-an", out]
        subprocess.run(cmd, check=True, timeout=1800)
        out_data = open(out, "rb").read()
    r = post_bytes(url, "/videos", out_data, tok, timeout=600,
                   content_type="video/mp4")
    print("```flowx-yaml")
    print(f'video: {json.dumps(str(r.get("id", "")))}' if (json := __import__("json")) else "")
    print("```")


if __name__ == "__main__":
    main()

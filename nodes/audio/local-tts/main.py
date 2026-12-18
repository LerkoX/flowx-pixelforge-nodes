"""local-tts：CosyVoice3 本地文本转语音（零云 API）。

服务端算子独立 venv 子进程推理（不污染主 transformers/diffusers 环境）；
本节点把返回的 AUDIO 对象下载到 Studio 本地 output_dir，输出本地 file_path
（可直接接 audio-replace 等本地 ffmpeg 节点）。
"""
import json
import os
import time

from flowx_client import (emit, ensure_plugin, get_bytes, param, submit_job,
                          token, wait_job)

_SELF_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    url = param("service_url").rstrip("/")
    tok = token()
    op_name = ensure_plugin(url, "tts.synthesize",
                            plugin_path=os.path.join(_SELF_DIR, "server_op.py"),
                            tok=tok)
    inputs = {
        "text": param("text"),
        "prompt_text": param("prompt_text", ""),
        "reference_audio": param("reference_audio", ""),
        "mode": param("mode", "zero_shot"),
        "speed": param("speed", 1.0, float),
        "sample_rate": 24000,
        "out_dir": param("output_dir", "/var/lib/flowx-inference/output/tts"),
        "filename_prefix": param("filename_prefix", "tts_"),
        "seed": param("seed", -1, int),
        "job_timeout": param("job_timeout", 1800, int),
        "poll_interval": param("poll_interval", 5, int),
    }
    jid = submit_job(url, {"name": op_name, "inputs": inputs}, tok)
    print(f"[local-tts] job={jid[:8]} op={op_name}", flush=True)
    res = wait_job(url, jid, tok, timeout=param("job_timeout", 1800, int),
                   poll=2.0)
    outputs = (res or {}).get("outputs", {})
    flat = {k: m.get("id", m.get("value")) for k, m in outputs.items()}
    aid = flat.get("audio")
    if not aid:
        raise RuntimeError(f"local-tts: 算子未返回 audio 对象: {flat}")
    wav = get_bytes(url, f"/audios/{aid}", tok, timeout=300)
    local_dir = os.path.expanduser(param("local_output_dir", "~/flowx-output"))
    os.makedirs(local_dir, exist_ok=True)
    prefix = param("filename_prefix", "tts_")
    path = os.path.join(local_dir, f"{prefix}{time.strftime('%Y%m%d_%H%M%S')}.wav")
    with open(path, "wb") as f:
        f.write(wav)
    seconds = float(flat.get("seconds") or 0)
    sr = int(flat.get("sample_rate") or 32000)
    print(f"[local-tts] saved local wav {path} ({len(wav)} bytes, {seconds}s)", flush=True)
    emit(audio=aid, file_path=path, seconds=seconds, sample_rate=sr)


if __name__ == "__main__":
    main()

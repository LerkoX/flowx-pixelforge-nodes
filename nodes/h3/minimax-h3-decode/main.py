"""minimax-h3-decode：MiniMax-H3 解码（gen 的拆分段，联合 LATENT → VIDEO）。

双 VAE 解码 + ImageNet 反归一化 + 32kHz 立体声，落盘自动 mux 进 mp4。
silent=1 静音模式：跳过 audio_vae 解码，输出无音轨纯视频 mp4。
model_ref 接 minimax-h3-pipe（取 vae/audio_vae 组件，pipe 常驻不重载）。
秒级任务，但解码 124 帧也需数十秒，仍走 /jobs 异步通道。
"""
import time

from flowx_client import (emit, emit_preview, emit_result_preview,
                          ensure_plugin, host_base, param,
                          ref, submit_job, wait_job, token)


def main():
    url = param("service_url").rstrip("/")
    pbase = host_base(url)
    tok = token()

    ensure_plugin(url, "minimax.h3.decode", tok=tok)

    latent_id = param("latent", "")
    if not latent_id:
        raise RuntimeError(
            "minimax-h3-decode: latent 必填（接 minimax-h3-sample 输出）")
    inputs = {
        "model": ref(param("model_ref")),
        "latent": ref(latent_id),
        "silent": param("silent", 0, int),
    }
    print(f"[minimax-h3-decode] latent={latent_id} "
          f"silent={param('silent', 0, int)}", flush=True)

    t0 = time.time()
    jid = submit_job(url, {"name": "minimax.h3.decode", "inputs": inputs}, tok)
    emit_preview(f"{pbase}/preview/{jid}", 0.0, tok, base=pbase, job_id=jid)
    print(f"[minimax-h3-decode] job={jid} submitted", flush=True)

    def on_poll(view):
        # 解码阶段进度/进度卡片（服务端 _prog 写入 PreviewBuffer）
        p = view.get("progress") or {}
        cur, tot = p.get("current", 0), p.get("total", 0)
        if cur > 0 and tot > 0:
            emit_preview(f"{pbase}/preview/{jid}", cur / tot, tok,
                         base=pbase, job_id=jid)

    result = wait_job(url, jid, tok,
                      timeout=param("job_timeout", 1800, int),
                      poll=param("poll_interval", 3, int),
                      on_poll=on_poll)
    outs = result["outputs"]
    seed = outs["seed"].get("value")
    video_id = outs["video"].get("id")
    print(f"[minimax-h3-decode] done in {time.time()-t0:.1f}s "
          f"-> video={video_id} seed={seed}", flush=True)
    if video_id:
        emit_result_preview(pbase, video_id, tok, kind="videos")
    emit(video=video_id, seed=seed)


if __name__ == "__main__":
    main()

"""h3-latent-upscale 节点：H3 latent 神经放大（LBH-123 2D v1）→ 二采直连。"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flowx_client import (param, ref, submit_job, wait_job,  # noqa: E402
                          emit_preview, host_base, ensure_plugin)


def main():
    url = param("service_url")
    tok = param("service_token")
    pbase = host_base(url)
    lid = param("latent", "")
    if not lid.strip():
        raise RuntimeError("latent 必填（接一采 minimax-h3-sample 的 latent 输出）")

    inputs = {
        "latent": ref(lid),
        "scale": float(param("scale", "1.6") or "1.6"),
        "target_width": param("target_width", 0, int),
        "target_height": param("target_height", 0, int),
        "tier": param("tier", 2, int),
        "precision": param("precision", "fp16"),
        "chunk_frames": param("chunk_frames", 64, int),
        "force_unload": param("force_unload", 1, int),
        "model_name": param("model_name", ""),
    }
    print(f"[h3-latent-upscale] target={inputs['target_width']}x{inputs['target_height']} "
          f"scale={inputs['scale']} tier={inputs['tier']}", flush=True)

    op_name = ensure_plugin(url, "minimax.h3.latent_upscale", tok=tok)
    t0 = time.time()
    jid = submit_job(url, {"name": op_name, "inputs": inputs}, tok)
    emit_preview(f"{pbase}/preview/{jid}", 0.0, tok, base=pbase, job_id=jid)
    result = wait_job(url, jid, tok, timeout=param("job_timeout", 3600, int),
                      poll=param("poll_interval", 5, int))
    outs = result["outputs"]
    lat = outs.get("latent", "")
    print(f"[h3-latent-upscale] done in {time.time()-t0:.1f}s latent={lat}", flush=True)
    print("```flowx-yaml")
    print(f"latent: \"{lat}\"")
    print(f"width: {outs.get('width', 0)}")
    print(f"height: {outs.get('height', 0)}")
    print("```")


if __name__ == "__main__":
    main()

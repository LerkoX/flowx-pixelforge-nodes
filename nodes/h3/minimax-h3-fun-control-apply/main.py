"""minimax-h3-fun-control-apply：H3 Fun ControlNet 应用。

CONTROL_NET + MODEL + 控制视频 → MODEL（零拷贝绑定，patch 在 gen 执行时
按 sigma 窗激活）。控制视频必须与生成帧数/画布严格一致（17n+5 帧、同 H×W）。
"""
from flowx_client import (emit, emit_preview, ensure_plugin, host_base, param,
                          ref, submit_job, wait_job, token)


def main():
    url = param("service_url").rstrip("/")
    pbase = host_base(url)
    tok = token()

    ensure_plugin(url, "minimax.h3.fun_control_apply", tok=tok)
    inputs = {
        "model": ref(param("model_ref")),
        "fun_control": ref(param("fun_control")),
        "control_video": ref(param("control_video")),
        "strength": param("strength", 1.0, float),
        "start_percent": param("start_percent", 0.0, float),
        "end_percent": param("end_percent", 1.0, float),
    }
    print(f"[h3-fun-apply] model={inputs['model']} strength={inputs['strength']} "
          f"sigma=[{inputs['end_percent']},{inputs['start_percent']}] "
          f"control_video={inputs['control_video']}", flush=True)

    jid = submit_job(url, {"name": "minimax.h3.fun_control_apply",
                           "inputs": inputs}, tok)
    emit_preview(f"{pbase}/preview/{jid}", 0.0, tok, base=pbase, job_id=jid)
    result = wait_job(url, jid, tok,
                      timeout=param("job_timeout", 600, int), poll=3)
    out = {k: m.get("id", m.get("value"))
           for k, m in result.get("outputs", {}).items()}
    print(f"[h3-fun-apply] done -> model={out['model']}", flush=True)
    emit(model=out["model"])


if __name__ == "__main__":
    main()

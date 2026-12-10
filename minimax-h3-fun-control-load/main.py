"""minimax-h3-fun-control-load：H3 Fun ControlNet-Union 组件加载。

输出 CONTROL_NET 对象（dict：model + info）→ minimax-h3-fun-control-apply。
pruned int8 convrot curve-form 权重（~4.2GB int8 常驻），offload 逐层上卡。
分钟级任务（int8 反量化），走异步 job 通道。
"""
from flowx_client import (emit, emit_preview, ensure_plugin, host_base, param,
                          submit_job, wait_job, token)


def main():
    url = param("service_url").rstrip("/")
    pbase = host_base(url)
    tok = token()

    ensure_plugin(url, "minimax.h3.fun_control_load", tok=tok)
    inputs = {
        "controlnet": param(
            "controlnet",
            "minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors"),
        "dtype": param("dtype", "bf16"),
        "offload": param("offload", "sequential"),
    }
    print(f"[h3-fun-load] controlnet={inputs['controlnet']} "
          f"dtype={inputs['dtype']} offload={inputs['offload']}", flush=True)

    jid = submit_job(url, {"name": "minimax.h3.fun_control_load",
                           "inputs": inputs}, tok)
    emit_preview(f"{pbase}/preview/{jid}", 0.0, tok, base=pbase, job_id=jid)
    result = wait_job(url, jid, tok,
                      timeout=param("job_timeout", 3600, int), poll=5)
    out = {k: m.get("id", m.get("value"))
           for k, m in result.get("outputs", {}).items()}
    print(f"[h3-fun-load] done -> fun_control={out['fun_control']}", flush=True)
    emit(fun_control=out["fun_control"])


if __name__ == "__main__":
    main()

"""minimax-h3-lora-load：H3 LoRA 真·合并节点（独立节点版）。

对已加载的 transformer 组件原地挂 LoRA 旁路（服务端 h3.lora_apply）：
register_buffer 随 offload hook 上下卡，offload 之后挂载也安全；幂等——
同一组件重复挂同名@同强度自动跳过。
接法：minimax-h3-transformer-load → 本节点 → minimax-h3-pipe。
注意：合并不可逆，换 LoRA 组合需先驱逐组件（/model/unload 或重启服务）。
"""
from flowx_client import (emit, emit_preview, ensure_plugin, host_base, param,
                          ref, submit_job, wait_job, token)


def main():
    url = param("service_url").rstrip("/")
    pbase = host_base(url)
    tok = token()
    actual_op = ensure_plugin(url, "h3.lora_apply", tok=tok)
    inputs = {
        "transformer": ref(param("transformer")),
        "lora": param("lora", ""),
        "lora_scale": param("lora_scale", 1.0, float),
    }
    print(f"[h3-lora-apply] lora={inputs['lora'] or 'none'}", flush=True)
    jid = submit_job(url, {"name": actual_op, "inputs": inputs}, tok)
    emit_preview(f"{pbase}/preview/{jid}", 0.0, tok, base=pbase, job_id=jid)
    result = wait_job(url, jid, tok, timeout=param("job_timeout", 1800, int),
                      poll=param("poll_interval", 5, int))
    out = {k: m2.get("id", m2.get("value"))
           for k, m2 in result.get("outputs", {}).items()}
    print(f"[h3-lora-apply] done -> transformer={out.get('transformer')}",
          flush=True)
    emit(transformer=out["transformer"])


if __name__ == "__main__":
    main()

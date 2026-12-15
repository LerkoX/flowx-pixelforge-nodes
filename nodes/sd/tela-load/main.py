"""tela-load：启动/复用 tela serve sidecar（sfumato-ai/tela 裸金属引擎）。

幂等语义在服务端算子 tela.load 实现（server_op.py 自注册）；本节点只做
参数透传 + 状态回显。产出 server 状态串（port/gpu/vram/pid）。
"""
import json
import time

from flowx_client import (emit, ensure_plugin, param, submit_job, token,
                          wait_job)


def main():
    url = param("service_url").rstrip("/")
    tok = token()

    ensure_plugin(url, "tela.load", tok=tok)

    inputs = {
        "checkpoint": param("checkpoint", "minimax-h3-ref2va-int4.safetensors"),
        "quant": param("quant", "dit=w4a8"),
        "vram_budget": param("vram_budget", "auto"),
        "lora_spec": param("lora_spec", ""),
        "spark": param("spark", 1, int),
        "extra_flags": param("extra_flags", ""),
        "port": param("port", 8765, int),
        "load_timeout": param("load_timeout", 600, int),
    }
    print(f"[tela-load] checkpoint={inputs['checkpoint']} "
          f"quant={inputs['quant']} budget={inputs['vram_budget']} "
          f"lora_spec={inputs['lora_spec'] or '(无)'} spark={inputs['spark']}",
          flush=True)

    t0 = time.time()
    jid = submit_job(url, {"name": "tela.load", "inputs": inputs}, tok)
    result = wait_job(url, jid, tok,
                      timeout=param("job_timeout", 900, int),
                      poll=param("poll_interval", 5, int))
    server = result["outputs"]["server"].get("value") or ""
    info = {}
    try:
        info = json.loads(server)
    except ValueError:
        pass
    print(f"[tela-load] done in {time.time()-t0:.1f}s: {info}", flush=True)
    emit(server=server)


if __name__ == "__main__":
    main()

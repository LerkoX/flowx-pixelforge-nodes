"""tela-refmod：把参考图/视频/音频预编码为可复用 RefMod latent 模块。

算子 tela.refmod 调用 `tela refmod` 子命令（只加载 VAE，不加载 DiT）。
本节点透传参数并把对象引用转成服务端对象引用。
"""
import time

from flowx_client import (emit, ensure_plugin, param, ref, submit_job, token,
                          wait_job)


def _opt(p):
    v = param(p, "")
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    return v


def main():
    url = param("service_url").rstrip("/")
    tok = token()
    ensure_plugin(url, "tela.refmod", tok=tok)

    inputs = {
        "name": param("name", ""),
        "dtype": param("dtype", "bf16"),
        "ref_mp": param("ref_mp", 1.0, float),
        "max_seconds": param("max_seconds", 30.0, float),
    }
    for key in ("image", "image_refs", "video", "audio", "mask_image"):
        v = _opt(key)
        if v is not None:
            inputs[key] = ref(v) if key != "image_refs" else v
    for key, cast in (("size", str), ("concept", str), ("description", str),
                      ("retention", str), ("frames", int)):
        v = _opt(key)
        if v is not None:
            inputs[key] = cast(v)

    print(f"[tela-refmod] name={inputs['name']} dtype={inputs['dtype']} "
          f"refs: image={'Y' if 'image' in inputs else 'N'} "
          f"video={'Y' if 'video' in inputs else 'N'} "
          f"audio={'Y' if 'audio' in inputs else 'N'}", flush=True)
    t0 = time.time()
    jid = submit_job(url, {"name": "tela.refmod", "inputs": inputs}, tok)
    result = wait_job(url, jid, tok,
                      timeout=param("job_timeout", 900, int),
                      poll=param("poll_interval", 5, int))
    outs = result["outputs"]
    refmod = (outs.get("refmod") or {}).get("value") or inputs["name"]
    path = (outs.get("path") or {}).get("value") or ""
    print(f"[tela-refmod] done in {time.time()-t0:.1f}s -> {refmod} ({path})",
          flush=True)
    emit(refmod=refmod, path=path)


if __name__ == "__main__":
    main()

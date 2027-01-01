"""tela-upscale：tela 超分编排（纯本地）。"""
import re

from flowx_client import emit, param

_UPSCALER_RE = re.compile(r"^(relayvsr|seedvr2|seedvr2-7b)(:x\d+|:[a-z]+=[0-9.]+)?$", re.I)
_LATENT_RE = re.compile(r"^[A-Za-z0-9_.-]+(:[\d+]+)?(:[a-z]+=[^:]+)*$")


def resolve_upscale(upscaler="", latent_upscaler=""):
    up = str(upscaler or "").strip()
    lu = str(latent_upscaler or "").strip()
    if up and lu:
        raise ValueError("tela-upscale: upscaler（像素超分）与 latent_upscaler（潜空间提升）互斥")
    if up and not _UPSCALER_RE.match(up):
        raise ValueError("tela-upscale: upscaler 格式应为 relayvsr:x2 / relayvsr:detail=0.85 / "
                         "seedvr2:x2 / seedvr2-7b:x2，当前 %r" % up)
    if lu and not _LATENT_RE.match(lu):
        raise ValueError("tela-upscale: latent_upscaler 格式应为 <file>[:S1+S2][:denoise=d][:size=WxH|xN]，"
                         "当前 %r" % lu)
    warnings = []
    if lu and re.search(r":\d+\+\d+", lu):
        warnings.append("提示：latent split 模式需 --steps=S1+S2 —— 请把 tela-sampling 的 steps 设成同样的 S1+S2")
    if lu:
        warnings.append("提示：latent_upscaler 不支持时间窗（window_frames）")
    if up:
        warnings.append("提示：链式像素超分在生成完成后自动释放 DiT 再超分（保留 FPS 与音轨）")
    return {"upscaler": up, "latent_upscaler": lu,
            "summary": ("像素超分 %s" % up) if up else (("潜空间提升 %s" % lu) if lu else "不超分"),
            "warnings": "\n".join(warnings)}


def main():
    out = resolve_upscale(param("upscaler", ""), param("latent_upscaler", ""))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[tela-upscale] %s" % out["summary"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

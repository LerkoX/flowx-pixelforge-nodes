"""wan-animate2-lora：Wan-Animate-2 LoRA 编排（纯本地）。"""
from flowx_client import emit, param


def resolve_lora(lora="", relight_lora="", relight_scale=1.0):
    lo = str(lora or "").strip()
    rl = str(relight_lora or "").strip()
    try:
        sc = float(relight_scale if relight_scale not in (None, "") else 1.0)
    except (TypeError, ValueError):
        raise ValueError("wan-animate2-lora: relight_scale 必须是数字，当前 %r" % (relight_scale,))
    if sc < 0:
        raise ValueError("wan-animate2-lora: relight_scale 不能为负")
    warnings = []
    if not rl and sc != 1.0:
        warnings.append("提示：未给 relight_lora，relight_scale=%.2f 不生效" % sc)
    if rl:
        warnings.append("提示：Relighting LoRA 治「图层感」（人物光照匹配背景），replace 模式推荐开")
    if lo and "," in lo:
        warnings.append("提示：多 LoRA 逗号分隔挂载，注意总强度叠加")
    return {"lora": lo, "relight_lora": rl, "relight_scale": sc,
            "summary": "lora=%s · relight=%s@%.2f" % (lo or "(无)", rl or "(无)", sc),
            "warnings": "\n".join(warnings)}


def main():
    out = resolve_lora(param("lora", ""), param("relight_lora", ""),
                       param("relight_scale", 1.0, float))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[wan-animate2-lora] %s" % out["summary"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

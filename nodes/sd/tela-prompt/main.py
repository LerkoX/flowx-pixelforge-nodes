"""tela-prompt：tela 提示词编排（纯本地，不调 API）。"""
from flowx_client import emit, param


def build_prompt(prompt="", prompt_neg=""):
    main = "\n".join(" ".join(l.split()) for l in str(prompt or "").strip().splitlines()).strip()
    if not main:
        raise ValueError("tela-prompt: prompt 不能为空")
    neg = " ".join(str(prompt_neg or "").split())
    warnings = []
    if neg:
        warnings.append("提示：tela 是无 CFG 蒸馏模型——prompt_neg 仅在 tela-sampling 的 cfg>1.0 时生效")
    return {"prompt": main, "prompt_neg": neg, "length": len(main),
            "warnings": "\n".join(warnings)}


def main():
    out = build_prompt(param("prompt", ""), param("prompt_neg", ""))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[tela-prompt] %d chars" % out["length"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

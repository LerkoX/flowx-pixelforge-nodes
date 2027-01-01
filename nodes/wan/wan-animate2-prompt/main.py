"""wan-animate2-prompt：Wan-Animate-2 提示词编排（纯本地）。"""
from flowx_client import emit, param


def build_prompt(prompt="", negative_prompt="", prompt_embeds_path="",
                 negative_embeds_path=""):
    main = "\n".join(" ".join(l.split()) for l in str(prompt or "").strip().splitlines()).strip()
    if not main:
        raise ValueError("wan-animate2-prompt: prompt 不能为空")
    neg = " ".join(str(negative_prompt or "").split())
    pe = str(prompt_embeds_path or "").strip()
    ne = str(negative_embeds_path or "").strip()
    warnings = []
    if pe and main:
        warnings.append("提示：给了 prompt_embeds_path —— 预计算向量会替代在线文本编码")
    if bool(pe) != bool(ne):
        warnings.append("提示：prompt_embeds_path 与 negative_embeds_path 建议成对给")
    if not neg:
        warnings.append("提示：未给负向提示词——Wan 有 CFG，guidance_scale>1 时建议补负向")
    return {"prompt": main, "negative_prompt": neg, "prompt_embeds_path": pe,
            "negative_embeds_path": ne, "length": len(main),
            "warnings": "\n".join(warnings)}


def main():
    out = build_prompt(param("prompt", ""), param("negative_prompt", ""),
                       param("prompt_embeds_path", ""), param("negative_embeds_path", ""))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[wan-animate2-prompt] %d chars" % out["length"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

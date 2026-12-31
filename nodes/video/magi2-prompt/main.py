"""magi2-prompt：MAGI-2 提示词编排（纯本地，无推理服务调用）。"""
import re

from flowx_client import emit, param

_R2V_HINT_RE = re.compile(r"(?<!\w)(ref_\d+|@Image\d+|@Video\d+|@Audio\d+|@Figure\d+)", re.I)


def build_prompt(prompt, sound=""):
    main = " ".join(str(prompt or "").strip().split())
    if not main:
        raise ValueError("magi2-prompt: prompt 不能为空")
    extra = " ".join(str(sound or "").strip().split())
    full = main + (f"\n\nSound: {extra}" if extra else "")
    warns = []
    if not extra and not re.search(r"\b(sound|audio|music|ambien|voice|dialogue|speech)\b", main, re.I):
        warns.append("提示：未描述声音（sound 留空）——MAGI-2 原生生成音轨，建议补环境音/动作音/配乐描述")
    if re.search(r"[\u4e00-\u9fff]", main):
        warns.append("提示：检测到中文——MAGI-2 支持中文，但英文提示词在镜头/动作遵循上更稳")
    return {"prompt": full, "warnings": "\n".join(warns), "length": len(full)}


def main():
    out = build_prompt(param("prompt", ""), param("sound", ""))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print(f"[magi2-prompt] {out['length']} chars", flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

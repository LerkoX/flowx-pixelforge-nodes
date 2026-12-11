"""h3-prompt-builder：H3 提示词直通框（纯本地，无服务端依赖）。

一个提示词框写完整英文 prompt → 清洗空白 + 护栏静态检查 → 输出给
h3-text-encode / minimax-h3-gen 的 prompt 输入。

（2026-12-10 用户定版：去掉结构化字段模式，只保留一个大文本框 raw。
推荐语序仍可参考：[镜头] + [主体外观+身份锚 as in <Picture N>] + [动作] + [环境光] + [风格]）

护栏（警告不阻塞）：
  否定词（H3 无 CFG 负向通道，否定词会被当正向描述）/
  过曝材质词（white robe 系）/ 中文（H3 以英文训练为主）。
"""
import re

from flowx_client import emit, param

_CN_RE = re.compile(r"[一-鿿]")
_NEG_RE = re.compile(r"\b(no|without|remove|not)\b", re.I)
_OVEREXPOSE_RE = re.compile(r"\b(white robe|glowing white|pure white)\b", re.I)


def _clean(s):
    return " ".join((s or "").strip().split())


def lint(text):
    """护栏静态检查：只保留对 raw 全文有意义的检查（节拍数已删——逗号是正常语序）。"""
    warns = []
    all_text = _clean(text)
    if _NEG_RE.search(all_text):
        warns.append("⚠️ 含否定词（no/without/remove/not）：H3 无 CFG 负向"
                     "通道，否定词会被当正向描述——请改成正向描述期望内容")
    if _OVEREXPOSE_RE.search(all_text):
        warns.append("⚠️ 含过曝材质词（white robe/glowing white）：建议改用"
                     " grey/light-grey silk + realistic fabric folds")
    if _CN_RE.search(all_text):
        warns.append("⚠️ 检测到中文：H3 官方训练以英文为主，推荐英文 prompt"
                     "（中文可跑但语义服从度低）")
    return warns


def main():
    raw = str(param("raw", ""))
    prompt = _clean(raw)
    warns = lint(raw)
    for w in warns:
        print(w, flush=True)
    print(f"[h3-prompt-builder] mode=raw -> \"{prompt}\"", flush=True)
    emit(prompt=prompt, warnings="\n".join(warns), scene="raw")


if __name__ == "__main__":
    main()

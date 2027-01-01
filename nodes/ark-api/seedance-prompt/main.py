"""seedance-prompt：Seedance 提示词编排（纯本地，不调 API）。"""
from flowx_client import emit, param


def build_prompt(prompt=""):
    text = "\n".join(" ".join(l.split()) for l in str(prompt or "").strip().splitlines()).strip()
    warnings = []
    if not text:
        warnings.append("提示：prompt 为空——仅在给了 draft_task_id（草稿续跑）时合法，"
                        "否则云端会拒（InvalidParameter）")
    return {"prompt": text, "length": len(text), "warnings": "\n".join(warnings)}


def main():
    out = build_prompt(param("prompt", ""))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[seedance-prompt] %d chars" % out["length"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

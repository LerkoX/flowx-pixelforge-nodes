"""mm-video-prompt：MiniMax 云端视频提示词编排（纯本地，不调 API）。"""
import re

from flowx_client import emit, param

H3_MODEL = "MiniMax-H3"
H3_TEXT_MAX = 7000          # 与 _common/minimax_api.py VIDEO_V2_TEXT_MAX 同口径
_LABEL_RE = re.compile(r"<(Picture|Video|Audio|Subject)\s*\d+>", re.I)
_SOUND_RE = re.compile(
    r"\b(sound|soundscape|audio|music|ambien\w*|voice|dialogue|speech|wind|engine)\b"
    r"|声音|环境音|配乐|对白", re.I)


def build_prompt(prompt, model=H3_MODEL):
    text = str(prompt or "").strip()
    if not text:
        raise ValueError("mm-video-prompt: prompt 不能为空")
    # 只压缩行内连续空白，保留段落换行（分镜/六段式结构靠换行）
    lines = [" ".join(line.split()) for line in text.splitlines()]
    full = "\n".join(lines).strip()
    m = str(model or H3_MODEL).strip() or H3_MODEL
    warnings = []
    if m == H3_MODEL and len(full) > H3_TEXT_MAX:
        raise ValueError("mm-video-prompt: prompt %d 字符超过 H3 上限 %d"
                         % (len(full), H3_TEXT_MAX))
    if m == H3_MODEL:
        if not _LABEL_RE.search(full):
            warnings.append("提示：未出现 <Picture N>/<Video N>/<Audio N> 引用——"
                            "接了参考媒体时用标签点名，否则模型可能忽略参考")
        if not _SOUND_RE.search(full):
            warnings.append("提示：未描述声音——H3 会自行生成音轨，"
                            "建议补环境音/动作音/配乐描述")
    return {"prompt": full, "length": len(full), "warnings": "\n".join(warnings)}


def main():
    out = build_prompt(param("prompt", ""), param("model", H3_MODEL))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[mm-video-prompt] %d chars" % out["length"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

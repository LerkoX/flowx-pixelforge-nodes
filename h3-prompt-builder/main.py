"""h3-prompt-builder：MiniMax-H3 提示词构造器（纯本地，无服务端依赖）。

把 minimax-h3-prompt skill 的定版经验做成结构化字段 → 拼接出符合
H3 语序的英文 prompt，输出给 h3-text-encode / minimax-h3-gen 的 prompt 输入。

语序（§1 推荐）：[镜头] + [主体外观] + [动作] + [环境光] + [风格] + [声音]
场景配方（§2）：
  t2v/i2v     全结构自由创作（i2v 描述首帧之后发生什么）
  flf2v       描述首帧→末帧的过渡过程
  ref2va      极简 + 身份锚（wearing the same X as in <Picture 1>/the picture）
  inpaint     只描述遮罩区期望内容
  viggle      一句话极简（冻结文本嵌入，prompt 影响弱）
  continuation 接力续接：官方句式声明首帧=上段尾帧，只写接下来的动作

护栏（§3 反模式静态检查，警告不阻塞）：否定词 / 过曝材质词 /
动作节拍 >3 / 中文 prompt。
"""
import re

from flowx_client import emit, param

_CN_RE = re.compile(r"[一-鿿]")
_NEG_RE = re.compile(r"\b(no|without|remove|not)\b", re.I)
_OVEREXPOSE_RE = re.compile(r"\b(white robe|glowing white|pure white)\b", re.I)


def _clean(s):
    return " ".join((s or "").strip().split())


def _action_beats(action):
    """按逗号/分号/句号数动作节拍。"""
    parts = [p for p in re.split(r"[,;。，；]", action or "") if p.strip()]
    return len(parts)


def _picture_ref(n):
    return f"<Picture {n}>"


def build(scene, shot, subject, action, environment, style, sound,
          identity_anchor, picture_refs, custom):
    parts = []
    if scene in ("t2v", "i2v", "flf2v", "inpaint"):
        for seg in (shot, subject, action, environment, style):
            seg = _clean(seg)
            if seg:
                parts.append(seg)
    elif scene == "ref2va":
        # 极简 + 身份锚：参考图质量 >> prompt，过度描述反而稀释信号
        # 但镜头语言必须保留——参考图只定身份/场景，构图靠 shot 句
        sh = _clean(shot)
        if sh:
            parts.append(sh)
        subj = _clean(subject)
        anchor = _clean(identity_anchor)
        if anchor and subj:
            ref = (_picture_ref(picture_refs) if picture_refs >= 1
                   else "the picture")
            subj = f"{subj}, wearing the same {anchor} as in {ref}"
        if subj:
            parts.append(subj)
        act = _clean(action)
        if act:
            parts.append(act)
        env = _clean(environment)
        if env:
            parts.append(env)
        st = _clean(style)
        if st:
            parts.append(st)
    elif scene == "viggle":
        # 一句话极简：姿态靠驱动视频、身份靠参考图
        for seg in (subject, action):
            seg = _clean(seg)
            if seg:
                parts.append(seg)
    elif scene == "continuation":
        # 官方续接句式：声明首帧对齐，只写接下来的动作
        head = ("Target video is a seamless continuation of <video_0>. "
                "First frame is the last frame of <video_0>.")
        parts.append(head)
        act = _clean(action)
        if act:
            parts.append(act)
        subj = _clean(subject)
        if subj:
            parts.append(subj)
    else:
        raise ValueError(f"h3-prompt-builder: 未知 scene {scene!r}")

    cust = _clean(custom)
    if cust:
        parts.append(cust)
    snd = _clean(sound)
    if snd:
        parts.append(snd)
    if scene == "continuation":
        # 续接头独立成句在前，后续段逗号连
        prompt = parts[0] + " " + ", ".join(parts[1:])
        return prompt
    body = [p for p in parts if p != snd]
    prompt = ", ".join(body)
    if snd:
        # 声音描述独立成句结尾（§1 示例句式）
        prompt = (prompt + ". " + snd) if prompt else snd
    return prompt


def lint(scene, subject, action, environment, style, sound):
    warns = []
    all_text = " ".join(_clean(s) for s in
                        (subject, action, environment, style, sound))
    if _NEG_RE.search(all_text):
        warns.append("⚠️ 含否定词（no/without/remove/not）：H3 无 CFG 负向"
                     "通道，否定词会被当正向描述——请改成正向描述期望内容")
    if _OVEREXPOSE_RE.search(all_text):
        warns.append("⚠️ 含过曝材质词（white robe/glowing white）：建议改用"
                     " grey/light-grey silk + realistic fabric folds")
    beats = _action_beats(action)
    if beats > 3:
        warns.append(f"⚠️ 动作节拍 {beats} 个（>3）：15s 内建议 2~3 个，"
                     "太多模型会赶场、每个动作都不完整")
    if _CN_RE.search(all_text):
        warns.append("⚠️ 检测到中文：H3 官方训练以英文为主，推荐英文 prompt"
                     "（中文可跑但语义服从度低）")
    return warns


def main():
    scene = str(param("scene", "t2v")).strip().lower()
    shot = param("shot", "")
    subject = param("subject", "")
    action = param("action", "")
    environment = param("environment", "")
    style = param("style", "")
    sound = param("sound", "")
    identity_anchor = param("identity_anchor", "")
    picture_refs = param("picture_refs", 0, int)
    custom = param("custom", "")

    prompt = build(scene, shot, subject, action, environment, style, sound,
                   identity_anchor, picture_refs, custom)
    warns = lint(scene, subject, action, environment, style, sound)
    for w in warns:
        print(w, flush=True)
    print(f"[h3-prompt-builder] scene={scene} -> \"{prompt}\"", flush=True)
    emit(prompt=prompt, warnings="\n".join(warns), scene=scene)


if __name__ == "__main__":
    main()

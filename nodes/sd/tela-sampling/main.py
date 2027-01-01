"""tela-sampling：tela 采样参数编排（纯本地）。"""
import re

from flowx_client import emit, param

SAMPLERS = ("lcm", "euler", "piflow")
AUDIO_MODES = ("forced", "generate", "none")
_SHIFT_RE = re.compile(r"^\d+(\.\d+)?/\d+(\.\d+)?$")


def resolve_sampling(sampler="lcm", steps=0, cfg=1.0, shift="", seed=-1,
                     audio_mode="", crf=16):
    s = str(sampler or "lcm").strip() or "lcm"
    if s not in SAMPLERS:
        raise ValueError("tela-sampling: sampler 仅支持 %s，当前 %r" % ("/".join(SAMPLERS), s))
    try:
        st = int(float(steps if steps not in (None, "") else 0))
    except (TypeError, ValueError):
        raise ValueError("tela-sampling: steps 必须是整数，当前 %r" % (steps,))
    if st < 0:
        raise ValueError("tela-sampling: steps 不能为负")
    try:
        c = float(cfg if cfg not in (None, "") else 1.0)
    except (TypeError, ValueError):
        raise ValueError("tela-sampling: cfg 必须是数字，当前 %r" % (cfg,))
    if c < 1.0:
        raise ValueError("tela-sampling: cfg 不能小于 1.0（当前 %.2f）" % c)
    sh = str(shift or "").strip()
    if sh and not _SHIFT_RE.match(sh):
        raise ValueError("tela-sampling: shift 格式为 V/A（如 12/3），当前 %r" % sh)
    try:
        sd = int(float(seed if seed not in (None, "") else -1))
    except (TypeError, ValueError):
        raise ValueError("tela-sampling: seed 必须是整数，当前 %r" % (seed,))
    am = str(audio_mode or "").strip()
    if am.startswith("(") or am.startswith("（"):
        am = ""  # widget 占位符
    if am and am not in AUDIO_MODES:
        raise ValueError("tela-sampling: audio_mode 仅支持 %s，当前 %r"
                         % ("/".join(AUDIO_MODES), am))
    try:
        cr = int(float(crf if crf not in (None, "") else 16))
    except (TypeError, ValueError):
        raise ValueError("tela-sampling: crf 必须是整数，当前 %r" % (crf,))
    if not 0 <= cr <= 51:
        raise ValueError("tela-sampling: crf 需在 0~51（当前 %d）" % cr)

    warnings = []
    if st == 0:
        warnings.append("提示：steps=0 → 用调度表默认长度（lcm 默认 6 步）")
    if c > 1.0 and not sh:
        warnings.append("提示：cfg>1.0 需配 prompt_neg（tela-prompt），且 guidance 才能生效")
    if am == "generate":
        warnings.append("提示：audio_mode=generate 且无音频参考时，tela 历史上出过嘶声（0.5.21 已改善）；"
                        "要精确控制声音用 forced + 音频参考")
    summary = "%s · steps=%s · cfg=%.2f · seed=%d · audio=%s · crf=%d" % (
        s, st or "默认", c, sd, am or "跟随 guide", cr)
    return {"sampler": s, "steps": st, "cfg": c, "shift": sh, "seed": sd,
            "audio_mode": am, "crf": cr, "summary": summary,
            "warnings": "\n".join(warnings)}


def main():
    out = resolve_sampling(param("sampler", "lcm"), param("steps", 0, int),
                           param("cfg", 1.0, float), param("shift", ""),
                           param("seed", -1, int), param("audio_mode", ""),
                           param("crf", 16, int))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[tela-sampling] %s" % out["summary"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

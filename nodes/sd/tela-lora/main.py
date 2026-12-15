"""tela-lora：tela LoRA 规格编排（纯节点，无推理服务调用）。

把 lora_1..4 中的规格（每槽可逗号写多个）校验后拼成 tela-load.lora_spec
使用的逗号串：file[:strength[:fold|branch|ref]]。不加载权重、不做去重/折叠
（这些属于 tela 引擎职责，编排节点只负责收集与格式校验）。
"""
import math

from flowx_client import emit, param

_MODES = ("fold", "branch", "ref")
_SLOTS = 4


def _parse_spec(raw):
    s = str(raw or "").strip()
    if not s:
        return None
    parts = s.split(":")
    if len(parts) > 3:
        raise ValueError(
            f"tela-lora: 规格 '{s}' 超过 3 段（wanted file[:strength[:fold|branch|ref]]）")
    fname = parts[0].strip()
    if not fname:
        raise ValueError(f"tela-lora: 规格 '{s}' 缺文件名")
    out = [fname]
    if len(parts) >= 2:
        strength = parts[1].strip()
        if strength:
            try:
                val = float(strength)
            except ValueError:
                raise ValueError(
                    f"tela-lora: 规格 '{s}' 的强度不是数字：{strength!r}")
            if not math.isfinite(val):
                raise ValueError(f"tela-lora: 规格 '{s}' 的强度非有限值")
        out.append(strength)
    if len(parts) == 3:
        mode = parts[2].strip().lower()
        if mode not in _MODES:
            raise ValueError(
                f"tela-lora: 规格 '{s}' 的模式 {parts[2]!r} 非法，"
                f"可选 {_MODES}")
        out.append(mode)
    return ":".join(out)


def main():
    specs = []
    for i in range(1, _SLOTS + 1):
        raw = str(param(f"lora_{i}", "") or "")
        for tok in raw.replace("\n", ",").split(","):
            sp = _parse_spec(tok)
            if sp is not None:
                specs.append(sp)
    lora = ",".join(specs)
    print(f"[tela-lora] count={len(specs)} lora={lora or '(空)'}", flush=True)
    emit(lora=lora, count=len(specs))


if __name__ == "__main__":
    main()

"""seedance-auth：Seedance 凭证与执行设置（纯本地，不调 API）。key 不打印。"""
import os

from ark_api import SEEDANCE_MODELS
from flowx_client import emit, param

WAIT_MODES = ("submit_wait", "submit_only")


def build_auth(api_key="", base_url="", model="", wait_mode="submit_wait",
               poll_interval=10, timeout=1800, cancel_on_abort=1,
               filename_prefix="seedance", output_dir="~/flowx-output"):
    warnings = []
    key = str(api_key or "").strip()
    if not key:
        warnings.append("提示：api_key 留空 → 回退执行机环境变量 ARK_API_KEY")
    mdl = str(model or "").strip()
    if mdl not in SEEDANCE_MODELS:
        raise ValueError("seedance-auth: 未知 Seedance 模型 %r（可选 %s）"
                         % (mdl, ", ".join(SEEDANCE_MODELS)))
    wm = str(wait_mode or "submit_wait").strip() or "submit_wait"
    if wm not in WAIT_MODES:
        raise ValueError("seedance-auth: wait_mode 仅支持 %s，当前 %r" % ("/".join(WAIT_MODES), wm))

    def _int(name, v, default):
        try:
            return int(float(v if v not in (None, "") else default))
        except (TypeError, ValueError):
            raise ValueError("seedance-auth: %s 必须是整数，当前 %r" % (name, v))

    poll = _int("poll_interval", poll_interval, 10)
    to = _int("timeout", timeout, 1800)
    if poll < 5:
        warnings.append("提示：poll_interval=%d 偏小（建议 ≥10s）" % poll)
    coa = _int("cancel_on_abort", cancel_on_abort, 1)
    if coa not in (0, 1):
        raise ValueError("seedance-auth: cancel_on_abort 只能是 0/1，当前 %d" % coa)
    prefix = str(filename_prefix or "seedance").strip() or "seedance"
    out_dir = os.path.expanduser(str(output_dir or "~/flowx-output").strip() or "~/flowx-output")
    if not os.path.isdir(out_dir):
        try:
            os.makedirs(out_dir, exist_ok=True)
            warnings.append("提示：落盘目录不存在，已创建 %s" % out_dir)
        except OSError as e:
            raise ValueError("seedance-auth: 无法创建落盘目录 %s：%s" % (out_dir, e))
    return {"api_key": key, "base_url": str(base_url or "").strip(), "model": mdl,
            "wait_mode": wm, "poll_interval": poll, "timeout": to,
            "cancel_on_abort": coa, "filename_prefix": prefix,
            "output_dir": out_dir, "warnings": "\n".join(warnings)}


def main():
    out = build_auth(param("api_key", ""), param("base_url", ""), param("model", ""),
                     param("wait_mode", "submit_wait"), param("poll_interval", 10, int),
                     param("timeout", 1800, int), param("cancel_on_abort", 1, int),
                     param("filename_prefix", "seedance"),
                     param("output_dir", "~/flowx-output"))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[seedance-auth] model=%s wait=%s poll=%ds timeout=%ds out=%s"
          % (out["model"], out["wait_mode"], out["poll_interval"], out["timeout"],
             out["output_dir"]), flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

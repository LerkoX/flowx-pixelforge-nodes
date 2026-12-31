"""mm-api-auth：MiniMax 云端凭证与执行设置（纯本地，不调 API）。

把 api_key / region / model / wait_mode / 轮询 / 落盘 这些「与内容无关」的设置
从生成节点里拆出来，多条流水线可共用一个凭证节点（画布上改一处全生效）。
key 只透传给下游节点，**不打印、不写日志**。
"""
import os

from flowx_client import emit, param

REGIONS = ("cn", "global", "auto")
WAIT_MODES = ("submit_wait", "submit_only")
MODELS = ("MiniMax-H3", "MiniMax-Hailuo-2.3", "MiniMax-Hailuo-02",
          "T2V-01", "T2V-01-Director", "I2V-01", "I2V-01-live")


def build_auth(api_key="", region="cn", model="MiniMax-H3", wait_mode="submit_wait",
               poll_interval=10, filename_prefix="mm-video", output_dir="~/flowx-output"):
    warnings = []
    key = str(api_key or "").strip()
    if not key:
        warnings.append("提示：api_key 留空——将回退执行机环境变量 MINIMAX_API_KEY")
    elif not key.startswith("sk-"):
        warnings.append("提示：api_key 不是 sk- 开头，请确认是否复制完整")

    reg = str(region or "cn").strip() or "cn"
    if reg not in REGIONS:
        raise ValueError("mm-api-auth: region 仅支持 %s，当前 %r" % ("/".join(REGIONS), reg))

    mdl = str(model or "MiniMax-H3").strip() or "MiniMax-H3"
    if mdl not in MODELS:
        warnings.append("提示：未知模型 %r（云端会裁决，2013=参数不合法或套餐不支持）" % mdl)

    wm = str(wait_mode or "submit_wait").strip() or "submit_wait"
    if wm not in WAIT_MODES:
        raise ValueError("mm-api-auth: wait_mode 仅支持 %s，当前 %r" % ("/".join(WAIT_MODES), wm))

    try:
        poll = int(float(poll_interval if poll_interval not in (None, "") else 10))
    except (TypeError, ValueError):
        raise ValueError("mm-api-auth: poll_interval 必须是整数秒，当前 %r" % (poll_interval,))
    if poll < 10:
        warnings.append("提示：poll_interval=%d 小于官方建议的 10s，已按 10s 生效" % poll)
        poll = 10

    prefix = str(filename_prefix or "mm-video").strip() or "mm-video"
    out_dir = os.path.expanduser(str(output_dir or "~/flowx-output").strip() or "~/flowx-output")
    if not os.path.isdir(out_dir):
        try:
            os.makedirs(out_dir, exist_ok=True)
            warnings.append("提示：落盘目录不存在，已创建 %s" % out_dir)
        except OSError as e:
            raise ValueError("mm-api-auth: 无法创建落盘目录 %s：%s" % (out_dir, e))

    return {"api_key": key, "region": reg, "model": mdl, "wait_mode": wm,
            "poll_interval": poll, "filename_prefix": prefix,
            "output_dir": out_dir, "warnings": "\n".join(warnings)}


def main():
    out = build_auth(param("api_key", ""), param("region", "cn"),
                     param("model", "MiniMax-H3"), param("wait_mode", "submit_wait"),
                     param("poll_interval", 10, int),
                     param("filename_prefix", "mm-video"),
                     param("output_dir", "~/flowx-output"))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[mm-api-auth] region=%s model=%s wait_mode=%s poll=%ds out=%s"
          % (out["region"], out["model"], out["wait_mode"], out["poll_interval"],
             out["output_dir"]), flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

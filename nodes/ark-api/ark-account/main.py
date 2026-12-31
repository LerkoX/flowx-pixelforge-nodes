"""ark-account：方舟账号自检——列模型 + 逐模型探测「是否已开通」。

为什么需要：模型 ID 带日期后缀极易记错；且 **key 能 GET /models 看到模型 ≠ 已开通**，
未开通的模型调用时统一报 ModelNotOpen（本次接入就踩到：56 个模型全未开通）。

探测方式全部是**零成本**请求（必然被服务端校验拒绝，不会创建任务、不计费）：
- 视频（Seedance）：POST /contents/generations/tasks {"model":M,"content":[]}
    → ModelNotOpen = 未开通；InvalidParameter（content 为空）= 已开通
- 图片（Seedream）：POST /images/generations {"model":M}
    → ModelNotOpen = 未开通；MissingParameter(prompt) = 已开通
- 音频（Seed Audio）：POST /contents/generations {"model":M,"content":[]}
    → ModelNotOpen = 未开通；其他错误（如"不支持 content generation"）= 已开通
"""
import json
import os
import sys
import time

from ark_api import (SEED_AUDIO_MODELS, SEEDANCE_MODELS, SEEDREAM_MODELS, ArkClient,
                     ArkError, split_list)
from flowx_client import emit, param

INTERESTING = ("seedance", "seedream", "seed-audio", "seed3d")


def _probe(cli, model):
    """返回 (是否已开通, 说明)。"""
    is_image = "seedream" in model
    try:
        if is_image:
            cli.post("/images/generations", json_body={"model": model}, timeout=20)
        else:
            cli.post("/contents/generations/tasks",
                     json_body={"model": model, "content": []}, timeout=20)
        # 竟然成功了（不应发生）：保守视为已开通
        return True, "请求未被拒绝（异常）"
    except ArkError as e:
        if e.is_model_not_open:
            return False, "未开通（ModelNotOpen）"
        if e.code in ("AuthenticationError", "AccessDenied"):
            raise
        # 其他错误 = 模型可识别但请求体不合法 → 视为已开通
        return True, "已开通（探测请求被参数校验拒绝：%s）" % e.code


def main():
    key = param("api_key", "") or os.environ.get("ARK_API_KEY", "")
    base_url = param("base_url", "") or None
    cli = ArkClient(key, base_url=base_url or "https://ark.cn-beijing.volces.com/api/v3")
    wanted = split_list(param("probe_models", ""))

    t0 = time.time()
    try:
        resp = cli.get("/models", timeout=30)
    except ArkError as e:
        print("[error] %s" % e, file=sys.stderr, flush=True)
        sys.exit(1)
    items = (resp or {}).get("data") or []
    all_models = [m.get("id") for m in items if isinstance(m, dict) and m.get("id")]

    if not wanted:
        wanted = [m for m in all_models if any(k in m for k in INTERESTING)]
        if not wanted:
            wanted = list(SEEDANCE_MODELS) + list(SEEDREAM_MODELS) + list(SEED_AUDIO_MODELS)

    opened, not_opened, notes = [], [], {}
    for m in wanted:
        try:
            ok, note = _probe(cli, m)
        except ArkError as e:
            print("[error] 鉴权失败：%s" % e, file=sys.stderr, flush=True)
            sys.exit(1)
        (opened if ok else not_opened).append(m)
        notes[m] = note
        print("[probe] %-36s %s" % (m, note), flush=True)

    emit(models=json.dumps(all_models, ensure_ascii=False),
         opened=json.dumps(opened, ensure_ascii=False),
         not_opened=json.dumps(not_opened, ensure_ascii=False),
         notes=json.dumps(notes, ensure_ascii=False),
         count=len(all_models),
         elapsed_seconds=int(time.time() - t0))


if __name__ == "__main__":
    main()

"""mm-image-load：纯本地图片加载 + MiniMax H3 素材约束预检（不调 API、不经推理服务）。

为什么需要独立节点：mm-video-generate 的图片入参是**路径字符串**，画布上看不到
「到底加载了哪张图」，也不校验云端硬约束（格式/体积/边长/宽高比）——提交到云端
才报错，一次浪费几分钟。本节点把「加载 + 预览 + 预检」前置。

预览三件套：
  1. widget `kind:'file'` 控件自带就地缩略图（选择/拖入即显示）；
  2. `mediaImageParam:'image_path'` 直读本地图片（不经推理服务对象）；
  3. 执行后 `emit_media(kind="result", path=...)` 登记本地文件 → 画布结果预览
     （Studio 媒体缓存登记不复制，路径须落在 media.roots 白名单内）。

尺寸探测与约束校验在共享件 mm_image_probe.py（sync-common 分发）。
"""
from flowx_client import emit, emit_media, param
from mm_image_probe import inspect_image


def main():
    out = inspect_image(param("image_path", ""), tag="mm-image-load")
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[mm-image-load] %s" % out["summary"], flush=True)
    emit(**out)
    # 执行后结果预览：本地文件登记（不复制），画布 widget mediaImageOutput 渲染
    emit_media("result", path=out["path"], mode="replace", mime=out["mime"])


if __name__ == "__main__":
    main()

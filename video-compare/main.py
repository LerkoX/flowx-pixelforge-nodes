"""video-compare：两路视频 A/B 对比展示（纯展示节点，不做任何视频处理）。

契约见 docs/plans/video-widget-contract.md（画布 videoCompare 渲染区）：

- emit_media(kind='input_a'/'input_b')：把两侧视频**物化**到 Studio 媒体缓存——推理
  服务的 VIDEO 对象是内存态，GC / 服务重启 / 对象 TTL（1 小时）后 `/videos/{id}` 必
  404；物化产物落在 Studio 媒体缓存（TTL 72h），刷新页面 / Studio 重启后仍可播。
  `mode="replace"` 必须显式给（缺省非 frame 类按 append 处理 ⇒ 旧文件堆积、指向最新
  那份却语义上是「序列」）；`name` 带 `.mp4` 让 Studio 按扩展名回 Content-Type，
  否则 `<video>` 拒播。
- emit_result_preview(kind='videos')：把右侧（B）视频上报为结果预览帧——画布对比区
  的显示判据对「有 preview 的节点」要求 progress>=1，本节点没有生成任务，给一份幂等
  的预览即可覆盖 emit() 的自动预览，避免画布多挂一个播放器。
- outputs 附带 __inputs_resolved（video_a / video_b 对象 ID），作物化缺失时画布经
  节点级代理 GET /videos/{id} 实时拉取的降级链（键名必须与 widget spec.videoCompare
  里的输入键同名）。
"""
import json

from flowx_client import emit, emit_media, emit_result_preview, host_base, param, token


def main():
    base = param("service_url").rstrip("/")
    # Studio 宿主机侧可达地址：docker 节点的 service_url 是容器内网地址，Studio 拉不到
    host = host_base(base)
    tok = token()
    va = param("video_a")
    vb = param("video_b")
    if not va or not vb:
        raise RuntimeError("video-compare 需要 video_a 与 video_b 两个视频对象 ID")

    for kind, oid in (("input_a", va), ("input_b", vb)):
        emit_media(
            kind,
            url=f"{host}/videos/{oid}",
            mode="replace",
            name=f"{kind}.mp4",
            mime="video/mp4",
            tok=tok,
            base=host,
        )

    # 右侧作结果预览帧（幂等覆盖 emit() 的自动预览）
    emit_result_preview(host, vb, tok, kind="videos")
    print(f"[video-compare] a={va} b={vb} host={host}", flush=True)
    emit(video_a=va, video_b=vb,
         __inputs_resolved=json.dumps({"video_a": va, "video_b": vb},
                                      ensure_ascii=False))


if __name__ == "__main__":
    main()

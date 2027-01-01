"""seedance-refs：Seedance 参考媒体编排（纯本地）。

云端硬约束：首帧/尾帧与全模态参考（参考图/视频/音频）**互斥**；
数量上限随模型系列；2.0 系列音频不可单独输入。
"""
from ark_api import SEEDANCE_SERIES, seedance_series
from flowx_client import emit, param


def _split(s):
    out = []
    for part in str(s or "").replace("\n", ",").split(","):
        p = part.strip()
        if p and not p.startswith(("(", "（")):
            out.append(p)
    return out


def resolve_refs(model="", first_frame="", last_frame="",
                 ref_images="", ref_videos="", ref_audio=""):
    m = str(model or "").strip()
    series = seedance_series(m)
    if series is None:
        raise ValueError("seedance-refs: 无法识别 Seedance 模型系列：%r" % m)
    spec = SEEDANCE_SERIES[series]
    ff = str(first_frame or "").strip()
    lf = str(last_frame or "").strip()
    imgs, vids, auds = _split(ref_images), _split(ref_videos), _split(ref_audio)
    has_frame = bool(ff or lf)
    has_ref = bool(imgs or vids or auds)
    if has_frame and has_ref:
        raise ValueError("seedance-refs: 首帧/尾帧与全模态参考（参考图/视频/音频）互斥，不可混用")
    for name, lst, cap in (("参考图", imgs, spec["ref_images"]),
                           ("参考视频", vids, spec["ref_videos"]),
                           ("参考音频", auds, spec["ref_audios"])):
        if len(lst) > cap:
            raise ValueError("seedance-refs: %s 系列%s最多 %d 个（当前 %d）"
                             % (series, name, cap, len(lst)))
    if auds and not (imgs or vids) and not spec["audio_alone"]:
        raise ValueError("seedance-refs: %s 系列不可单独输入音频，须至少搭配 1 个参考图或参考视频" % series)
    warnings = []
    if series == "1.0" and (has_ref or lf):
        raise ValueError("seedance-refs: Seedance 1.0 系列仅支持文生视频 / 首帧生视频")
    if not has_frame and not has_ref:
        warnings.append("提示：未接任何参考媒体 → 纯文生视频")
    if has_ref:
        warnings.append("提示：全模态参考建议在 seedance-size 里设 task_type=reference")
    summary = "帧 %d/%d · 图 %d/%d · 视频 %d/%d · 音频 %d/%d" % (
        int(bool(ff)), 1, len(imgs), spec["ref_images"], len(vids), spec["ref_videos"],
        len(auds), spec["ref_audios"])
    return {"first_frame": ff, "last_frame": lf,
            "ref_images": ",".join(imgs), "ref_videos": ",".join(vids),
            "ref_audio": ",".join(auds),
            "n_images": len(imgs), "n_videos": len(vids), "n_audios": len(auds),
            "summary": summary, "warnings": "\n".join(warnings)}


def main():
    out = resolve_refs(param("model", ""), param("first_frame", ""),
                       param("last_frame", ""), param("ref_images", ""),
                       param("ref_videos", ""), param("ref_audio", ""))
    for w in [x for x in out["warnings"].split("\n") if x]:
        print(w, flush=True)
    print("[seedance-refs] %s" % out["summary"], flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

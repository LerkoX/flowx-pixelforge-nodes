"""magi2-sampling：MAGI-2 采样参数编排（纯本地，无推理服务调用）。"""
from flowx_client import emit, param

CACHE_MODES = ("Off (Exact)", "Fast (1.5x)", "Turbo (1.9x)")


def normalize(steps=16, seed=-1, cache_mode="Off (Exact)", sampler="euler",
              scheduler="magi2_shifted", video_shift=7.0, audio_shift=3.0,
              top_k=8, attention_backend="Default"):
    n = int(steps)
    if n < 1 or n > 64:
        raise ValueError(f"magi2-sampling: steps 超出范围 1~64：{steps}")
    cache = str(cache_mode or "Off (Exact)").strip()
    if cache not in CACHE_MODES:
        raise ValueError(f"magi2-sampling: 未知 cache_mode {cache!r}，可选 {list(CACHE_MODES)}")
    samp = str(sampler or "euler").strip() or "euler"
    sched = str(scheduler or "magi2_shifted").strip() or "magi2_shifted"
    vshift, ashift = float(video_shift), float(audio_shift)
    if vshift <= 0 or ashift <= 0:
        raise ValueError("magi2-sampling: video_shift/audio_shift 必须 >0")
    tk = int(top_k)
    if tk < 1:
        raise ValueError(f"magi2-sampling: top_k 必须 >=1：{top_k}")
    ab = str(attention_backend or "Default").strip() or "Default"
    warn = ""
    if n < 4:
        warn = f"⚠️ steps={n} 仅供冒烟，画面必然模糊；正式出片用 16 步（DMD2 LoRA 用 4~6 步）"
    summary = f"steps={n} seed={int(seed)} cache={cache} sampler={samp} scheduler={sched}"
    return {"steps": n, "seed": int(seed), "cache_mode": cache,
            "sampler": samp, "scheduler": sched, "video_shift": vshift,
            "audio_shift": ashift, "top_k": tk,
            "attention_backend": ab, "summary": summary, "_warn": warn}


def main():
    out = normalize(param("steps", 16, int), param("seed", -1, int),
                    param("cache_mode", "Off (Exact)"),
                    param("sampler", "euler"), param("scheduler", "magi2_shifted"),
                    param("video_shift", 7.0, float),
                    param("audio_shift", 3.0, float),
                    param("top_k", 8, int),
                    param("attention_backend", "Default"))
    warn = out.pop("_warn", "")
    if warn:
        print(warn, flush=True)
    print(f"[magi2-sampling] {out['summary']}", flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

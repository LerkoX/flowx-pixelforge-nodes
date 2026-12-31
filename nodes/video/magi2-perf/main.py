"""magi2-perf：MAGI-2 显存/性能参数编排（纯本地，无推理服务调用）。"""
from flowx_client import emit, param

VRAM_PRESETS = (
    "Auto (Detect GPU)", "8-12 GB (Ultra Low VRAM)", "16 GB (Low VRAM)",
    "24 GB (Balanced)", "32 GB (Fast)", "Manual",
)


def normalize(vram_preset="Auto (Detect GPU)", vram_cache_gb=0.0,
              ram_cache_gb=0.0, experts_per_batch=64, token_chunk=1024,
              tile_size=-1):
    vp = str(vram_preset or "Auto (Detect GPU)").strip()
    if vp not in VRAM_PRESETS:
        raise ValueError(f"magi2-perf: 未知 vram_preset {vp!r}，可选 {list(VRAM_PRESETS)}")
    vc, rc = float(vram_cache_gb), float(ram_cache_gb)
    if vc < 0 or rc < 0:
        raise ValueError("magi2-perf: vram_cache_gb/ram_cache_gb 不能为负")
    epb, chunk, tile = int(experts_per_batch), int(token_chunk), int(tile_size)
    if epb < 1 or chunk < 1:
        raise ValueError("magi2-perf: experts_per_batch/token_chunk 必须 >=1")
    summary = f"{vp} · ram_cache={rc:g}G · tile={tile}"
    return {"vram_preset": vp, "vram_cache_gb": vc, "ram_cache_gb": rc,
            "experts_per_batch": epb, "token_chunk": chunk,
            "tile_size": tile, "summary": summary}


def main():
    out = normalize(param("vram_preset", "Auto (Detect GPU)"),
                    param("vram_cache_gb", 0.0, float),
                    param("ram_cache_gb", 0.0, float),
                    param("experts_per_batch", 64, int),
                    param("token_chunk", 1024, int),
                    param("tile_size", -1, int))
    print(f"[magi2-perf] {out['summary']}", flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

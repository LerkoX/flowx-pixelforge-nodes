#!/usr/bin/env python3
"""一次性迁移脚本：节点平铺目录 → nodes/<分类>/<节点>/（git mv 保历史）。"""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

def cat(name: str):
    if name.startswith("minimax-h3") or name.startswith("h3-"):
        return "h3"
    if name.startswith("wan-"):
        return "wan"
    if name.startswith("qwen-"):
        return "qwen"
    if name.startswith("flux-"):
        return "flux"
    if name in ("video-enhance", "video-flashvsr"):
        return "enhance"
    if name.startswith("video-") or name in (
            "frames-to-video", "audio-replace", "motion-loader", "load-video"):
        return "video"
    if name == "image-person-mask":
        return "mask"
    if name.startswith("image-") or name in ("breakout-compose", "grid-compose"):
        return "image"
    if name.startswith(("mask-", "matting-", "sam-", "grounding-")):
        return "mask"
    if name.startswith("preprocess-"):
        return "preprocess"
    # instantid 族（face-mask/face-similarity 与 instantid-* 同族文件）
    if name in ("face-mask", "face-similarity"):
        return "sd"
    if name.startswith(("sd3-", "ksampler", "checkpoint-loader", "clip-",
                        "cond-", "latent-", "vae-", "controlnet-", "brushnet-",
                        "ipadapter-", "instantid-", "tela-")):
        return "sd"
    if name in ("embedding-load", "lora-loader", "empty-latent", "detail-refine"):
        return "sd"
    if name in ("face-restore", "upscale-model-load", "upscale-model-apply",
                "tiled-upscale-plan", "tiled-upscale-apply", "colorize",
                "colorize-load", "iclight", "iclight-load", "beautify-batch",
                "grid-picker"):
        return "enhance"
    if name in ("load-image", "load-audio", "save-image", "save-video",
                "checkpoint-save", "checkpoint-restore", "echo-node", "env-dump",
                "inference-ensure", "inference-op", "lease-release",
                "model-unload", "service-monitor", "vram-ops", "vram-policy",
                "pose-gate"):
        return "core"
    if name in ("catvton-load", "catvton-tryon", "tripo-sr", "zero123",
                "save-mesh"):
        return "misc"
    return None

def main():
    dry = "--apply" not in sys.argv
    nodes = sorted(p for p in ROOT.iterdir()
                   if p.is_dir() and not p.name.startswith(("_", "."))
                   and p.name not in ("docs", "skills")
                   and (p / "flowx.json").is_file())
    plan, unmapped = [], []
    for p in nodes:
        c = cat(p.name)
        (plan.append((p.name, c)) if c else unmapped.append(p.name))
    if unmapped:
        print("✗ 未映射：", unmapped)
        return 1
    seen = {}
    for n, c in plan:
        if n in seen:
            print(f"✗ 重名 {n}: {seen[n]} vs {c}")
            return 1
        seen[n] = c
    from collections import Counter
    print("分类统计:", dict(Counter(c for _, c in plan)))
    print(f"共 {len(plan)} 个节点")
    if dry:
        print("（dry-run，加 --apply 执行）")
        return 0
    for n, c in plan:
        dst = ROOT / "nodes" / c
        dst.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "mv", n, str(dst / n)], cwd=ROOT, check=True)
    print("✓ 迁移完成")
    return 0

if __name__ == "__main__":
    sys.exit(main())

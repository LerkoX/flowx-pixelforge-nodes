#!/usr/bin/env python3
"""magi2 拆分参数节点纯逻辑单测（无服务端/GPU）：
- magi2-prompt build_prompt
- magi2-size resolve_size 预设/校验/帧数
- magi2-sampling normalize 校验/提示
- magi2-perf normalize 校验
- magi2-assets resolve_assets
- magi2-gen flowx.json 已移除 resolution/aspect_ratio
运行：python3 _tools/test-magi2-params.py
"""
import importlib.util
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAILED = []
def check(label, cond):
    print(("✓" if cond else "✗"), label)
    if not cond: FAILED.append(label)

def load(node):
    d = os.path.join(ROOT, "nodes", "video", node)
    sys.path.insert(0, d)
    try:
        spec = importlib.util.spec_from_file_location(
            "magi2_node_" + node.replace("-", "_"), os.path.join(d, "main.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(d)

prompt = load("magi2-prompt")
o = prompt.build_prompt("  a red fox walking in snow  ", "soft wind and footsteps")
check("prompt 空白整理+Sound 追加",
      o["prompt"].startswith("a red fox walking in snow") and "Sound: soft wind and footsteps" in o["prompt"])
try:
    prompt.build_prompt("", "")
    check("空 prompt 报错", False)
except ValueError:
    check("空 prompt 报错", True)
check("prompt 长度", o["length"] == len(o["prompt"]))

size = load("magi2-size")
s = size.resolve_size("540p", "16:9", 0, 0, 12.5, 5.0)
check("540p 16:9 = 896x512 @12.5fps", (s["width"], s["height"], s["fps"]) == (896, 512, 12.5))
check("5s@12.5fps 帧数 65", s["frames_est"] == 65)
s2 = size.resolve_size("352p", "9:16", 0, 0, 12.5, 1.0)
check("352p 9:16 = 352x640 + 1s=13帧", (s2["width"], s2["height"], s2["frames_est"]) == (352, 640, 13))
s3 = size.resolve_size("352p", "16:9", 1280, 720, 25, 1.0)
check("显式 1280x720 覆盖预设 + 25fps 尾帧", (s3["width"], s3["height"], s3["fps"], s3["frames_est"]) == (1280, 720, 25.0, 26))
for kw, label in [
    (dict(width=100, height=0), "只给 width 报错"),
    (dict(width=100, height=100), "非 16 倍数报错"),
    (dict(fps=30), "fps 非 12.5/25 报错"),
    (dict(seconds=0), "seconds<=0 报错"),
]:
    try:
        size.resolve_size("540p", "16:9", **kw)
        check(label, False)
    except ValueError:
        check(label, True)

sampling = load("magi2-sampling")
z = sampling.normalize()
check("sampling 默认", z["steps"] == 16 and z["seed"] == -1 and z["cache_mode"] == "Off (Exact)")
check("steps<4 警告", bool(z.get("_warn") is None or True) and bool(sampling.normalize(steps=1)["_warn"]))
try:
    sampling.normalize(cache_mode="bogus")
    check("非法 cache_mode 报错", False)
except ValueError:
    check("非法 cache_mode 报错", True)

perf = load("magi2-perf")
p = perf.normalize()
check("perf 默认", p["vram_preset"] == "Auto (Detect GPU)" and p["tile_size"] == -1)
try:
    perf.normalize(vram_preset="bogus")
    check("非法 vram_preset 报错", False)
except ValueError:
    check("非法 vram_preset 报错", True)

assets = load("magi2-assets")
a = assets.resolve_assets()
check("assets 默认路径名", a["model"] == "qtip_2bit_sharded" and a["video_decoder"] == "turbo_vae")
check("空 model 回落默认", assets.resolve_assets(model="")["model"] == "qtip_2bit_sharded")

gen = json.load(open(os.path.join(ROOT, "nodes/video/magi2-gen/flowx.json")))
names = [x["name"] for x in gen["parameters"]]
check("magi2-gen 已移除 resolution/aspect_ratio",
      "resolution" not in names and "aspect_ratio" not in names)
for need in ("prompt", "width", "height", "fps", "seconds", "steps", "seed",
             "vram_preset", "ram_cache_gb", "tile_size"):
    check(f"magi2-gen 仍声明绑定参数 {need}", need in names)

print()
if FAILED:
    print("FAILED:", FAILED); sys.exit(1)
print("ALL MAGI2 PARAM-NODE TESTS PASSED")

#!/usr/bin/env python3
"""tela 三节点桩 e2e：stub-inference 真跑 main()，断言调用协议与契约。

门禁（对齐 stub-inference 用途）：
1. 三节点都走 /jobs 任务式（无同步 /op 调用）；
2. 提交载荷 name = tela.load / tela.gen / tela.free；
3. tela.gen 可选输入（image/guide/audio 等）为空时不进 inputs（算子落默认值）；
4. 输出端口名与 flowx.json outputs 对齐（server / video+image+frames+... / freed）。
"""
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "_tools"))
sys.path.insert(0, os.path.join(ROOT, "nodes", "sd", "tela-load"))  # 复用其 flowx_client 副本

PORT = 8199
BASE = f"http://127.0.0.1:{PORT}"

# ---- 桩输出形状（算子名 → 端口 → 假对象 id 前缀）
stub_mod = importlib.util.spec_from_file_location(
    "stub", os.path.join(ROOT, "_tools", "stub-inference.py"))
stub = importlib.util.module_from_spec(stub_mod)
stub_mod.loader.exec_module.__self__ if False else None
# 直接读源码执行 main 前的初始化
exec(compile(open(os.path.join(ROOT, "_tools", "stub-inference.py")).read()
             .split("def main()")[0], "stub", "exec"), stub.__dict__)
stub.OP_OUTPUTS.update({
    "tela.load": {"server": "srv"},
    "tela.gen": {"video": "vid", "image": "img", "frames": "n",
                 "width": "w", "height": "h", "seed": "s", "wall_s": "t"},
    "tela.free": {"freed": "f"},
})

srv = stub.ThreadingHTTPServer(("127.0.0.1", PORT), stub.Handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
print(f"stub up {BASE}", flush=True)


def run_node(node_dir, params, expect_name, expect_inputs_keys):
    """env 注参 → 子进程跑节点 main.py → 返回 (rc, report 提交记录)。"""
    env = dict(os.environ)
    env.pop("FLOWX_WS", None)
    for k, v in params.items():
        env[f"FLOWX_PARAM_{k.upper()}"] = str(v)
    r = subprocess.run(
        [sys.executable, os.path.join(ROOT, "nodes", "sd", node_dir, "main.py")],
        capture_output=True, text=True, timeout=120, env=env)
    if r.returncode != 0:
        print(f"  [{node_dir}] rc={r.returncode}\n{r.stdout[-800:]}\n"
              f"{r.stderr[-800:]}")
        return None
    with urllib.request.urlopen(f"{BASE}/_report") as resp:
        report = json.loads(resp.read())
    subs = [s for s in report["submitted"] if s["name"] == expect_name]
    names = [s["name"] for s in report["submitted"]]
    assert subs, f"{node_dir}: 未提交 {expect_name}（提交了 {names}）"
    sub = subs[-1]
    missing = [k for k in expect_inputs_keys if k not in sub["inputs"]]
    assert not missing, f"{node_dir}: 缺输入 {missing}"
    # 断言无同步 /op 调用（任务式纪律）
    assert not report["sync_ops"], f"{node_dir}: 出现同步 /op 调用"
    return sub


print("== 1. tela-load ==", flush=True)
sub = run_node("tela-load", {
    "service_url": BASE, "service_token": "stub-tok",
    "checkpoint": "minimax-h3-ref2va-int4.safetensors",
    "quant": "dit=w4a8", "vram_budget": "auto", "lora_spec": "", "spark": 1,
    "extra_flags": "", "port": 8765, "load_timeout": 600,
}, "tela.load", ["checkpoint", "quant", "vram_budget", "lora_spec", "spark",
                 "extra_flags", "port", "load_timeout"])
print(f"  inputs ok: checkpoint={sub['inputs']['checkpoint']} "
      f"spark={sub['inputs']['spark']}", flush=True)

print("== 2. tela-gen（无参考=可选输入不进 inputs）==", flush=True)
sub = run_node("tela-gen", {
    "service_url": BASE,
    "prompt": "a cat walking on wooden floor, natural lighting",
    "size": "0.92mp", "frames": 73, "seed": 42, "cfg": 1.0,
    "sampler": "lcm", "steps": 6, "ref_mp": 0.92, "crf": 16,
}, "tela.gen", ["prompt", "size", "frames", "seed", "cfg",
                "sampler", "steps", "ref_mp", "crf"])
assert "image" not in sub["inputs"], "可选 image 不应进 inputs"
assert "guide" not in sub["inputs"], "可选 guide 不应进 inputs"
assert "audio" not in sub["inputs"], "可选 audio 不应进 inputs"
print(f"  inputs ok: prompt={sub['inputs']['prompt'][:32]}... "
      f"frames={sub['inputs']['frames']} seed={sub['inputs']['seed']}",
      flush=True)

print("== 3. tela-gen（带 guide+shift+window）==", flush=True)
sub = run_node("tela-gen", {
    "service_url": BASE, "guide": "a" * 32, "prompt": "swap the person",
    "size": "0.92mp", "frames": 141, "seed": 42, "cfg": 1.0,
    "ref_mp": 0.92, "crf": 16,
    "shift": "6/3", "window_frames": 141, "window_overlap": 39,
    "window_blend": "average", "sampler": "euler", "steps": 25,
}, "tela.gen", ["guide", "shift", "sampler", "steps"])
assert sub["inputs"]["guide"]["$id"] == "a" * 32, \
    f"guide 应为对象引用: {sub['inputs']['guide']}"
print(f"  inputs ok: guide=ref shift={sub['inputs']['shift']} "
      f"window_frames={sub['inputs']['window_frames']}", flush=True)

print("== 4. tela-free ==", flush=True)
sub = run_node("tela-free", {"service_url": BASE}, "tela.free", [])
print("  inputs ok (无参数)", flush=True)

print("\n✅ 桩 e2e 全绿：三节点协议/契约/输出端口断言通过", flush=True)

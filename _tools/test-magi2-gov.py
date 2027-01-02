#!/usr/bin/env python3
"""magi2 治理层纯 stdlib 单测（无 GPU/无 sidecar）：
state 多实例、路径解析/校验、音频统计定位、HTTP helper 失败路径。
运行：python3 _tools/test-magi2-gov.py
"""
import importlib.util
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "magi2_op", os.path.join(ROOT, "_common", "server_ops", "magi2.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

FAILED = []
def check(label, cond):
    print(("✓" if cond else "✗"), label)
    if not cond:
        FAILED.append(label)

# state 多实例
with tempfile.TemporaryDirectory() as d:
    m.STATE_FILE = os.path.join(d, "state.json")
    with open(m.STATE_FILE, "w") as f:
        json.dump({"pid": 11, "port": 8767, "fingerprint": "abc"}, f)
    st = m._read_state()
    check("legacy 平铺自动迁移", st.get("pid") == 11 and st["port"] == 8767)
    m._write_state({"pid": 22, "port": 8768, "fingerprint": "def"})
    check("多实例互不覆盖", m._read_state(8767).get("pid") == 11
          and m._read_state(8768).get("pid") == 22)
    check("_port 取 last_port", m._port() == 8768)
    check("_all_state_ports", m._all_state_ports() == [8767, 8768])
    m._remove_state(8768)
    check("删实例 last_port 回落", m._port() == 8767)

# 路径解析 + 校验
with tempfile.TemporaryDirectory() as d:
    os.makedirs(os.path.join(d, "diffusion_models", "qtip_2bit_sharded"))
    md = os.path.join(d, "diffusion_models", "qtip_2bit_sharded")
    with open(os.path.join(md, "model.safetensors.index.json"), "w") as f:
        f.write("{}")
    with open(os.path.join(d, "diffusion_models", "audio_latent_stats.safetensors"), "w") as f:
        f.write("x")
    os.makedirs(os.path.join(d, "text_encoders", "Qwen3.5-27B"))
    tok = os.path.join(d, "text_encoders", "Qwen3.5-27B")
    with open(os.path.join(tok, "config.json"), "w") as f: f.write("{}")
    te = os.path.join(d, "text_encoders", "qwen3.5_27b_w4a8_int.safetensors")
    open(te, "w").write("x")
    vd = os.path.join(d, "vae", "turbo_vae"); os.makedirs(vd)
    open(os.path.join(vd, "config.json"), "w").write("{}")
    open(os.path.join(vd, "model.safetensors"), "w").write("x")
    ad = os.path.join(d, "vae", "ear_vae"); os.makedirs(os.path.join(ad, "pretrained_weight"))
    open(os.path.join(ad, "pretrained_weight", "ear_vae_44k.pyt"), "w").write("x")
    vae = os.path.join(d, "vae", "Wan2.2_VAE.pth"); open(vae, "w").write("x")
    paths = m._resolve_all("", "", "", "", "", "", d)
    check("默认名解析", paths["model"] == md
          and paths["tokenizer"] == tok and paths["audio_decoder"] == ad)
    check("校验通过（无错）", m._validate_paths(paths) == [])
    check("audio_stats 定位", m._find_audio_stats(paths["model"]) ==
          os.path.join(d, "diffusion_models", "audio_latent_stats.safetensors"))
    paths2 = dict(paths, model=os.path.join(d, "nope"))
    check("缺模型报错", any("model" in e for e in m._validate_paths(paths2)))

# HTTP helper 连接失败返回 status 0（tela 教训同款）
st, body = m._http_call("GET", "http://127.0.0.1:1/health", timeout=1)
check("连接失败 status=0 不抛异常", st == 0 and isinstance(body, str))

# 磁盘检查
with tempfile.TemporaryDirectory() as d:
    old_root, old_min = m.TMP_ROOT, m.MIN_DISK_FREE_MB
    m.TMP_ROOT, m.MIN_DISK_FREE_MB = os.path.join(d, "tmp", "magi2"), 0
    check("磁盘检查正常", isinstance(m._check_disk_space(), int))
    m.MIN_DISK_FREE_MB = 10**9
    try:
        m._check_disk_space(); check("磁盘不足报错", False)
    except RuntimeError as e:
        check("磁盘不足报错", "磁盘可用" in str(e))
    finally:
        m.TMP_ROOT, m.MIN_DISK_FREE_MB = old_root, old_min

# 算子 _op_free 冒烟（stub sidecar HTTP：/free 返回 ok）
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        n=int(self.headers.get("Content-Length") or 0); self.rfile.read(n)
        raw=json.dumps({"ok": True, "vram_free_mb": 11000, "vram_total_mb": 11912}).encode()
        self.send_response(200); self.send_header("Content-Type","application/json")
        self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)
port = ThreadingHTTPServer(("127.0.0.1", 0), H).server_address[1]
srv = ThreadingHTTPServer(("127.0.0.1", port), H)
# 用同一端口重建（上面的占位 socket 释放）
srv.server_close()
srv = ThreadingHTTPServer(("127.0.0.1", port), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()

class _FakeReg:
    def __init__(self): self.ops = {}
    def register(self, name, inputs, outputs, description=""):
        def deco(fn):
            self.ops[name.split("@")[0]] = fn
            return fn
        return deco

with tempfile.TemporaryDirectory() as d:
    m.STATE_FILE = os.path.join(d, "state.json")
    m._write_state({"pid": 999999, "port": port, "fingerprint": "x"})
    reg = _FakeReg(); m.register(reg)
    out = reg.ops["magi2.free"](port=0)
    info = json.loads(out["freed"])
    check("magi2.free 调 /free 返回 ok", info.get("ok") is True
          and info.get("vram_free_mb") == 11000)
srv.shutdown()

# 外部引擎账本：_touch_engine（gen 前刷新）不得把声明显存清零；只有 free 显式归零
import types
calls = []
class _FakeExt:
    @staticmethod
    def register(name, **kw):
        calls.append((name, kw))
        return {"name": name, **kw}
with tempfile.TemporaryDirectory() as d:
    old_state = m.STATE_FILE
    m.STATE_FILE = os.path.join(d, "state.json")
    m._write_state({"pid": os.getpid(), "port": 8799, "fingerprint": "x",
                    "vram_mb_declared": 8338})
    fake_app = types.ModuleType("app")
    fake_app.ext_engines = _FakeExt
    old_app = sys.modules.get("app")
    old_ext = sys.modules.get("app.ext_engines")
    sys.modules["app"] = fake_app
    sys.modules["app.ext_engines"] = _FakeExt
    try:
        calls.clear()
        m._touch_engine(8799)
        check("_touch_engine 回填 vram_mb_declared（不清零）",
              len(calls) == 1 and calls[0][1].get("vram_mb") == 8338)
        calls.clear()
        m._register_ext_engine(8799, vram_mb=0)
        check("free 显式归零 vram_mb",
              len(calls) == 1 and calls[0][1].get("vram_mb") == 0)
    finally:
        m.STATE_FILE = old_state
        if old_app is None:
            sys.modules.pop("app", None)
        else:
            sys.modules["app"] = old_app
        if old_ext is None:
            sys.modules.pop("app.ext_engines", None)
        else:
            sys.modules["app.ext_engines"] = old_ext

print()
if FAILED:
    print("FAILED:", FAILED); sys.exit(1)
print("ALL MAGI2 GOVERNANCE TESTS PASSED")

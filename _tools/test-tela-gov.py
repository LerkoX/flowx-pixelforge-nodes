#!/usr/bin/env python3
"""tela 治理层纯 stdlib 单测（无真实 tela 二进制）：
多实例 state、vram 预算解析、取消检查点（轮询中 DELETE job）、输出 delete flag。
运行：python3 _tools/test-tela-gov.py
"""
import importlib.util
import json
import os
import sys
import tempfile
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "tela_op", os.path.join(ROOT, "_common", "server_ops", "tela.py"))
tela = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tela)

FAILED = []


def check(label, cond):
    print(("✓" if cond else "✗"), label)
    if not cond:
        FAILED.append(label)


# 1. state 多实例
with tempfile.TemporaryDirectory() as d:
    tela.STATE_FILE = os.path.join(d, "state.json")
    # legacy flat
    with open(tela.STATE_FILE, "w") as f:
        json.dump({"pid": 111, "port": 8766, "fingerprint": "abc"}, f)
    st = tela._read_state()
    check("legacy 平铺自动迁移读取", st.get("pid") == 111 and st["port"] == 8766)
    tela._write_state({"pid": 222, "port": 8767, "fingerprint": "def"})
    check("写第二实例不覆盖第一实例",
          tela._read_state(8766).get("pid") == 111
          and tela._read_state(8767).get("pid") == 222)
    check("last_port 指向后写的实例", tela._port() == 8767)
    check("_all_state_ports 两个端口", tela._all_state_ports() == [8766, 8767])
    tela._remove_state(8767)
    check("删除实例后 last_port 回落", tela._port() == 8766)
    check("删除实例只剩一个", tela._all_state_ports() == [8766])

check("vram_budget 解析 8gb", tela._parse_vram_budget_mb("8gb") == 8192)
check("vram_budget 解析 auto=0", tela._parse_vram_budget_mb("auto") == 0)
check("vram_budget 解析 512mb", tela._parse_vram_budget_mb("512mb") == 512)

# 磁盘余量检查：阈值调高应拒绝（返回/抛 RuntimeError）
with tempfile.TemporaryDirectory() as d:
    old_root, old_min = tela.TMP_ROOT, tela.MIN_DISK_FREE_MB
    tela.TMP_ROOT, tela.MIN_DISK_FREE_MB = os.path.join(d, "tmp", "tela"), 0
    check("磁盘检查正常返回", isinstance(tela._check_disk_space(), int))
    tela.MIN_DISK_FREE_MB = 10**9
    try:
        tela._check_disk_space()
        check("磁盘余量不足应报错", False)
    except RuntimeError as e:
        check("磁盘余量不足应报错", "磁盘可用" in str(e))
    finally:
        tela.TMP_ROOT, tela.MIN_DISK_FREE_MB = old_root, old_min

# 2. 取消：轮询中发现取消 → 抛异常 + finally DELETE /v1/videos/{id}
class Handler(BaseHTTPRequestHandler):
    deleted = []
    polls = [0]

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(n)
        if self.path == "/v1/videos":
            self._json(202, {"id": "vid_x", "status": "queued"})
        else:
            self._json(404, {"error": "no"})

    def do_GET(self):
        if self.path == "/v1/videos/vid_x":
            Handler.polls[0] += 1
            self._json(200, {"id": "vid_x", "status": "in_progress",
                             "progress": 10})
        else:
            self._json(404, {"error": "no"})

    def do_DELETE(self):
        Handler.deleted.append(self.path)
        self._json(200, {"ok": True})

    def _json(self, code, body):
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()

calls = {"n": 0}


class _Cancelled(Exception):
    pass


def _fake_check():
    calls["n"] += 1
    if calls["n"] >= 2:
        raise _Cancelled("cancelled")


fake_app = types.ModuleType("app")
fake_exec = types.ModuleType("app.execution")
fake_exec.check_cancelled = _fake_check
fake_app.execution = fake_exec
sys.modules["app"] = fake_app
sys.modules["app.execution"] = fake_exec

with tempfile.TemporaryDirectory() as d:
    out = os.path.join(d, "out.mp4")
    try:
        tela._v1_video_render(port, {"prompt": "x", "frames": 5}, out,
                              timeout=30, poll_interval=0.05)
        check("取消应抛异常而不是等完成", False)
    except _Cancelled:
        check("取消抛异常中断轮询", True)
    check("取消后 DELETE tela job", "/v1/videos/vid_x" in Handler.deleted)
    check("输出文件未生成", not os.path.exists(out))

# 3. 输出 dict 带 _delete_source
with tempfile.TemporaryDirectory() as d:
    fp = os.path.join(d, "v.mp4")
    open(fp, "wb").write(b"x")
    vd = tela._out_video_dict(fp, 5)
    check("_out_video_dict 带 _delete_source 且字段齐全",
          vd.get("_delete_source") is True and vd.get("num_frames") == 5
          and vd.get("path") == fp and "fps" in vd)

srv.shutdown()
print()
if FAILED:
    print("FAILED:", FAILED)
    sys.exit(1)
print("ALL TELA GOVERNANCE TESTS PASSED")

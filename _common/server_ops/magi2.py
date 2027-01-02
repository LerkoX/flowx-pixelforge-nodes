"""magi2 族：MAGI-2（SandAI 482B MoE 音视频模型）sidecar 集成（tela 同款模式）。

架构（同 tela 治理范式）：
- 本文件既是**推理服务插件**（register 注册 magi2.load/gen/free/stop 算子），
  也是**独立 sidecar 进程入口**（`MAGI2_PYTHON <本文件> --serve ...`）：
  推理服务里只跑 stdlib 胶水，模型/后端全部在独立 venv 的 sidecar 进程里运行
  （MAGI2_PYTHON 默认 /opt/magi2-venv/bin/python；后端 = 社区
  alisson-anjos/MAGI-2-ComfyUI 的 backend 包，默认 /opt/magi2/repo）。
- 服务端外部引擎账本：load/gen 前登记 `magi2@<port>`（health_url=/health，
  release_url=/free，auto_release=True）→ /health 可见、torch 族加载显存不足
  时可自动 /free；gen 前会先卸载服务端空闲 torch 模型（MAGI-2 需要整卡）。
- state 文件按 port 多实例化（magi2-serve.json，兼容旧平铺）；
- 算子：magi2.load / magi2.gen / magi2.free / magi2.stop；
  输出 mp4 带 44.1kHz 立体声 AAC 音轨，走对象仓库预编码直通（_delete_source）。

MAGI-2 能力：T2V / I2V（首帧图）/ R2V（图片/视频/音频参考），352p/540p/720p，
12.5/25 fps，16 步（或社区 DMD2 4-6 步 LoRA），原生 44.1kHz 立体声。
"""
import json
import os
import random
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request

# OP_VERSION 由 nodes/_tools/sync-common.py 依本文件内容自动改写（幂等），禁止手改。
OP_VERSION = "ed0e101014de"
OP_FAMILY = "magi2"


class _VersionedRegistry:
    def __init__(self, inner, version):
        self._inner = inner
        self._version = version

    def register(self, name, inputs, outputs, description=""):
        return self._inner.register(f"{name}@{self._version}", inputs,
                                    outputs, description)


# ---------------------------------------------------------------------------
MAGI2_PYTHON = os.environ.get("MAGI2_PYTHON", "/opt/magi2-venv/bin/python")
MAGI2_REPO = os.environ.get("MAGI2_REPO", "/opt/magi2/repo")
MAGI2_MODELS = os.environ.get("MAGI2_MODELS", "/opt/magi2/models")
MAGI2_STATE_DIR = os.environ.get("MAGI2_STATE_DIR", "/var/lib/flowx-inference")
STATE_FILE = os.path.join(MAGI2_STATE_DIR, "magi2-serve.json")
LOG_FILE = os.path.join(MAGI2_STATE_DIR, "log", "magi2-serve.log")
TMP_ROOT = os.path.join(MAGI2_STATE_DIR, "tmp", "magi2")
_DEFAULT_PORT = 8766
TMP_MAX_AGE = float(os.environ.get("MAGI2_TMP_MAX_AGE", "600"))
MIN_DISK_FREE_MB = int(os.environ.get("MAGI2_MIN_DISK_FREE_MB", "1024"))
SIDECAR_VERSION = "magi2-comfyui-backend"

# 模型资产默认名（相对 MAGI2_MODELS 分类目录；也可传绝对路径）
DEFAULTS = {
    "model": "qtip_2bit_sharded",
    "text_encoder": "qwen3.5_27b_w4a8_int.safetensors",
    "video_decoder": "turbo_vae",
    "audio_decoder": "ear_vae",
    "vae": "Wan2.2_VAE.pth",
    "tokenizer": "Qwen3.5-27B",
}

# ------------------------------------------------------------------ state
# 多实例：{"instances": {"<port>": {...}}, "last_port": int}；兼容旧平铺迁移。
def _load_state_all():
    try:
        with open(STATE_FILE) as f:
            raw = json.load(f)
    except (OSError, ValueError):
        raw = {}
    if isinstance(raw, dict) and isinstance(raw.get("instances"), dict):
        try:
            last = int(raw.get("last_port") or _DEFAULT_PORT)
        except (TypeError, ValueError):
            last = _DEFAULT_PORT
        return {"instances": raw["instances"], "last_port": last}
    if isinstance(raw, dict) and raw.get("pid"):
        try:
            p = int(raw.get("port") or _DEFAULT_PORT)
        except (TypeError, ValueError):
            p = _DEFAULT_PORT
        inst = dict(raw)
        inst["port"] = p
        return {"instances": {str(p): inst}, "last_port": p}
    return {"instances": {}, "last_port": _DEFAULT_PORT}


def _save_state_all(st):
    os.makedirs(os.path.dirname(STATE_FILE) or ".", exist_ok=True)
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, ensure_ascii=False)
    os.replace(tmp, STATE_FILE)


def _read_state(port=None):
    st = _load_state_all()
    if port is None:
        port = st.get("last_port") or _DEFAULT_PORT
    try:
        p = int(port)
    except (TypeError, ValueError):
        p = _DEFAULT_PORT
    return dict(st["instances"].get(str(p)) or {})


def _write_state(instance, set_last=True):
    inst = dict(instance)
    try:
        p = int(inst.get("port") or _DEFAULT_PORT)
    except (TypeError, ValueError):
        p = _DEFAULT_PORT
    inst["port"] = p
    st = _load_state_all()
    st["instances"][str(p)] = inst
    if set_last:
        st["last_port"] = p
    _save_state_all(st)
    return inst


def _remove_state(port):
    st = _load_state_all()
    st["instances"].pop(str(int(port)), None)
    if int(st.get("last_port") or 0) == int(port):
        st["last_port"] = int(next(iter(st["instances"]), _DEFAULT_PORT))
    _save_state_all(st)


def _all_state_ports():
    st = _load_state_all()
    return sorted(int(p) for p in st["instances"])


def _pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (TypeError, ValueError, OSError):
        return False


# ------------------------------------------------------------- path resolve
def _resolve_asset(models_dir, value, kind):
    """把资产名/路径解析为绝对路径（存在则校验；返回 str）。

    kind: diffusion_models / text_encoders / vae
    """
    value = str(value or "").strip()
    if not value:
        return ""
    cand = value if os.path.isabs(value) else os.path.join(
        models_dir, kind, value)
    return os.path.abspath(cand)


def _resolve_all(model, text_encoder, video_decoder, audio_decoder, vae,
                 tokenizer, models_dir):
    md = os.path.abspath(str(models_dir or MAGI2_MODELS))
    return {
        "models_dir": md,
        "model": _resolve_asset(md, model or DEFAULTS["model"], "diffusion_models"),
        "text_encoder": _resolve_asset(md, text_encoder or DEFAULTS["text_encoder"], "text_encoders"),
        "video_decoder": _resolve_asset(md, video_decoder or DEFAULTS["video_decoder"], "vae"),
        "audio_decoder": _resolve_asset(md, audio_decoder or DEFAULTS["audio_decoder"], "vae"),
        "vae": _resolve_asset(md, vae or DEFAULTS["vae"], "vae"),
        "tokenizer": _resolve_asset(md, tokenizer or DEFAULTS["tokenizer"], "text_encoders"),
    }


def _find_audio_stats(model_path):
    """audio_latent_stats.safetensors：模型目录旁 / 父目录。"""
    cands = []
    if os.path.isdir(model_path):
        cands += [os.path.join(model_path, "audio_latent_stats.safetensors"),
                  os.path.join(os.path.dirname(model_path.rstrip("/")), "audio_latent_stats.safetensors")]
    else:
        cands += [os.path.join(os.path.dirname(model_path), "audio_latent_stats.safetensors"),
                  os.path.join(os.path.dirname(os.path.dirname(model_path)), "audio_latent_stats.safetensors")]
    for p in cands:
        if os.path.isfile(p):
            return p
    return ""


def _validate_paths(paths):
    errs = []
    m = paths["model"]
    if not (os.path.isfile(m) or (os.path.isdir(m) and os.path.isfile(os.path.join(m, "model.safetensors.index.json")))):
        errs.append(f"model 不存在或不是 safetensors/分片目录: {m}")
    te = paths["text_encoder"]
    if not os.path.isfile(te):
        errs.append(f"text_encoder 不存在: {te}")
    tok = paths["tokenizer"]
    if not (os.path.isdir(tok) and os.path.isfile(os.path.join(tok, "config.json"))):
        errs.append(f"tokenizer 目录缺 config.json: {tok}")
    vd = paths["video_decoder"]
    if not (os.path.isdir(vd) and os.path.isfile(os.path.join(vd, "config.json"))
            and os.path.isfile(os.path.join(vd, "model.safetensors"))):
        errs.append(f"video_decoder 需为含 config.json+model.safetensors 的目录: {vd}")
    ad = paths["audio_decoder"]
    if not (os.path.isdir(ad) and os.path.isfile(os.path.join(ad, "pretrained_weight", "ear_vae_44k.pyt"))):
        errs.append(f"audio_decoder 需为含 pretrained_weight/ear_vae_44k.pyt 的目录: {ad}")
    vae = paths["vae"]
    if not os.path.isfile(vae):
        errs.append(f"vae (Wan2.2_VAE.pth) 不存在: {vae}")
    stats = _find_audio_stats(m)
    if not stats:
        errs.append(f"audio_latent_stats.safetensors 不存在（应在 {os.path.dirname(m)} 或模型目录内）")
    return errs


def _existing_dir(path):
    p = os.path.abspath(str(path or "/"))
    while p and p != "/" and not os.path.exists(p):
        parent = os.path.dirname(p.rstrip("/"))
        if not parent or parent == p:
            p = "/"
            break
        p = parent
    return p or "/"


def _check_disk_space(min_mb=None):
    need = int(min_mb if min_mb is not None else MIN_DISK_FREE_MB)
    root = _existing_dir(TMP_ROOT)
    try:
        free_mb = int(shutil.disk_usage(root).free // 1024**2)
    except OSError:
        return None
    if need > 0 and free_mb < need:
        raise RuntimeError(
            f"magi2.load: 磁盘可用 {free_mb}MB < 最小值 {need}MB（目录 {root}）。"
            f"请清理 tmp/magi2 / object_cache 后重试，或调低 MAGI2_MIN_DISK_FREE_MB。")
    return free_mb


# ------------------------------------------------------------ HTTP helpers
def _http_call(method, url, payload=None, timeout=60, raw=False):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
            if raw:
                return r.status, body
            try:
                return r.status, json.loads(body.decode())
            except ValueError:
                return r.status, body.decode(errors="replace")
    except urllib.error.HTTPError as e:
        body = e.read()
        if raw:
            return e.code, body
        try:
            return e.code, json.loads(body.decode())
        except ValueError:
            return e.code, body.decode(errors="replace")
    except OSError as e:
        return 0, str(e)


def _err_text(status, body):
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            return f"HTTP {status}: {err.get('message') or err.get('code') or ''}"
        if err:
            return f"HTTP {status}: {err}"
        return f"HTTP {status}: {json.dumps(body, ensure_ascii=False)[:300]}"
    return f"HTTP {status}: {str(body)[:300]}"


def _health(port):
    st, body = _http_call("GET", f"http://127.0.0.1:{int(port)}/health", timeout=8)
    return body if st == 200 and isinstance(body, dict) else None


def _fingerprint(paths, port):
    raw = json.dumps([paths, int(port), OP_VERSION], sort_keys=True)
    import hashlib
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _stop_pid(pid):
    try:
        os.kill(int(pid), 15)
    except OSError:
        return
    for _ in range(20):
        if not _pid_alive(pid):
            return
        time.sleep(0.5)
    try:
        os.kill(int(pid), 9)
    except OSError:
        pass
    time.sleep(1.0)


def _serve_cmd(paths, port):
    if not os.path.exists(MAGI2_PYTHON):
        raise FileNotFoundError(
            f"magi2.load: 未找到 MAGI2_PYTHON={MAGI2_PYTHON}（可 env 覆盖）")
    return [
        MAGI2_PYTHON, os.path.abspath(__file__), "--serve",
        "--listen", f"127.0.0.1:{int(port)}",
        "--repo", MAGI2_REPO,
        "--models", paths["models_dir"],
        "--model", paths["model"],
        "--text-encoder", paths["text_encoder"],
        "--video-decoder", paths["video_decoder"],
        "--audio-decoder", paths["audio_decoder"],
        "--vae", paths["vae"],
        "--tokenizer", paths["tokenizer"],
    ]


def _log_tail(n=40):
    try:
        with open(LOG_FILE, "rb") as f:
            lines = f.read().decode(errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except OSError:
        return "(无日志)"


def _await_ready(port, timeout, proc=None):
    deadline = time.time() + max(5, int(timeout))
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            return None
        h = _health(port)
        if h and h.get("ok") and h.get("ready"):
            if proc is not None and proc.poll() is not None:
                return None
            return h
        time.sleep(1.0)
    return None


# ------------------------------------------------ sidecar 启动闸门（2027-01）
def _auto_vram_need_mb(frac=0.7):
    """vram_preset=Auto 时的保守需求估计：物理总量 × frac（拿不到 → 0=未知）。"""
    try:
        import torch
        if torch.cuda.is_available():
            _free, total = torch.cuda.mem_get_info()
            return int(total // 1024 ** 2 * frac)
    except Exception:  # noqa: BLE001
        pass
    return 0


def _reserve_vram(name, need_mb):
    """spawn sidecar 前预留显存：不足时 LRU 释放其它 sidecar / 淘汰无租约 torch 模型。

    为什么需要（2027-01）：`_pause_torch_models` 只卸载 torch 模型，**不会释放其它
    sidecar** —— exec 2780 实证：tela 占 7.22GiB 时 magi2 只拿到 4.08GiB 直接 OOM。
    旧服务端没有 reserve() 时降级放行。
    """
    try:
        from app import ext_engines
        # ⚠️ ModelManager 单例在 app.main（不是 app.models 模块）——写成
        # `from app import models` 会静默 ImportError、闸门被跳过（真机踩过）。
        from app.main import models
    except Exception as e:  # noqa: BLE001 - 旧服务端/无 torch 环境降级放行
        print(f"[magi2] reserve 不可用（放行）: {type(e).__name__}: {e}", flush=True)
        return {"ok": True, "skipped": f"{type(e).__name__}: {e}"[:160]}
    if not hasattr(ext_engines, "reserve"):
        print(f"[magi2] 服务端无 ext_engines.reserve（旧版本），放行", flush=True)
        return {"ok": True, "skipped": "服务端无 reserve（旧版本）"}
    try:
        res = ext_engines.reserve(
            name, int(need_mb or 0),
            probe_free=lambda: models._free_bytes(),
            evict_torch=lambda need: models.evict_for_external(need))
    except Exception as e:  # noqa: BLE001 - 闸门故障不阻断启动
        print(f"[magi2] reserve 异常（放行）: {e}", flush=True)
        return {"ok": True, "skipped": str(e)[:160]}
    print(f"[magi2] reserve {name} need={need_mb}MB -> ok={res.get('ok')} "
          f"released={[r.get('name') for r in res.get('released', []) if r.get('ok')]} "
          f"evicted={[e.get('key') for e in res.get('evicted', [])]} "
          f"busy={res.get('skipped_busy')} shortfall={res.get('shortfall_mb')}MB",
          flush=True)
    return res


def _cancel_reserve(name):
    try:
        from app import ext_engines
        if hasattr(ext_engines, "cancel_reservation"):
            ext_engines.cancel_reservation(name)
    except Exception:  # noqa: BLE001
        pass


def _ensure_server(paths, port, load_timeout):
    fp = _fingerprint(paths, port)
    port = int(port)
    st = _read_state(port)
    if st.get("fingerprint") == fp and _pid_alive(st.get("pid")):
        h = _health(port)
        if h and h.get("ok") and h.get("ready"):
            return st, True, h
        if _await_ready(port, min(int(load_timeout), 30)) is not None:
            return st, True, _health(port) or {}
    if st.get("pid") and _pid_alive(st.get("pid")):
        _stop_pid(int(st["pid"]))
    elif _health(port) and (_health(port) or {}).get("ready"):
        raise RuntimeError(
            f"magi2.load: 端口 {port} 已被其它进程占用（state pid="
            f"{st.get('pid')} 已死但 /health 有 ready 响应）——换 port 或清理占用进程")
    errs = _validate_paths(paths)
    if errs:
        raise RuntimeError("magi2.load: 模型资产缺失：\n- " + "\n- ".join(errs))
    _check_disk_space()
    # 启动前显存闸门：不足时 LRU 释放其它 sidecar（tela 等）/ 淘汰无租约 torch 模型
    _need_mb = _auto_vram_need_mb()
    _rsv = _reserve_vram(_ext_engine_name(port), _need_mb)
    if not _rsv.get("ok"):
        _cancel_reserve(_ext_engine_name(port))
        raise RuntimeError(
            "magi2.load: 显存不足，拒绝启动 sidecar —— 需 %dMB，仍差 %sMB"
            "（已释放 %s / 淘汰 %s / 忙碌跳过 %s）"
            % (_need_mb, _rsv.get("shortfall_mb"),
               [r.get("name") for r in _rsv.get("released", []) if r.get("ok")],
               [e.get("key") for e in _rsv.get("evicted", [])],
               _rsv.get("skipped_busy")))
    os.makedirs(os.path.dirname(LOG_FILE) or ".", exist_ok=True)
    log = open(LOG_FILE, "ab", buffering=0)
    log.write(f"\n===== magi2 serve spawn {time.strftime('%F %T')} fp={fp} =====\n".encode())
    cmd = _serve_cmd(paths, port)
    env = dict(os.environ)
    env["MAGI2_REPO"] = MAGI2_REPO
    env["MAGI2_MODELS"] = paths["models_dir"]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True,
                            cwd=os.path.dirname(MAGI2_REPO) or None,
                            env=env)
    st = {"pid": proc.pid, "port": port, "fingerprint": fp,
          "started": time.time(), "paths": paths}
    st = _write_state(st)
    h = _await_ready(port, int(load_timeout), proc=proc)
    if h is None:
        _cancel_reserve(_ext_engine_name(port))
        tail = _log_tail()
        alive = proc.poll() is None
        raise RuntimeError(
            f"magi2.load: serve 未就绪（{int(load_timeout)}s 内 /health 无 ready，"
            f"pid={proc.pid} {'存活' if alive else '已退出'}）\n看日志 {LOG_FILE}\n{tail}")
    return st, False, h


# ------------------------------------------------------ external engine 账本
def _ext_engine_name(port):
    return f"magi2@{int(port)}"


def _register_ext_engine(port, st=None, vram_mb=None):
    """登记/刷新外部引擎账本。

    ⚠️ vram_mb 默认 None（不是 0）：None = 从 state 的 vram_mb_declared 回填
    （magi2.free 后归零、下次 gen 前 _touch_engine 要抬回声明值）；只有
    magi2.free 显式传 0。之前默认 0 导致每次 magi2.gen 的 _touch_engine 都把
    账本显存清零、总预算对 magi2 失明。
    """
    try:
        from app import ext_engines
    except Exception:
        return
    try:
        port = int(port or _DEFAULT_PORT)
        st = st if st is not None else _read_state(port)
        if not st or not st.get("pid"):
            return
        if vram_mb is None:
            declared = st.get("vram_mb_declared")
            vram_mb = declared if declared is not None else _auto_vram_need_mb()
        paths = st.get("paths") or {}
        ext_engines.register(
            _ext_engine_name(port), kind="sidecar", pid=st.get("pid"),
            port=port, vram_mb=int(vram_mb or 0),
            health_url=f"http://127.0.0.1:{port}/health",
            release_url=f"http://127.0.0.1:{port}/free",
            auto_release=True,
            meta={"family": "magi2",
                  "model": paths.get("model", ""),
                  "fingerprint": st.get("fingerprint", "")})
    except Exception as e:  # noqa: BLE001
        print(f"[magi2] ext_engines 登记失败（忽略）: {e}", flush=True)


def _unregister_ext_engine(port):
    try:
        from app import ext_engines
        ext_engines.unregister(_ext_engine_name(port))
    except Exception:
        pass


def _touch_engine(port=None):
    p = int(port or _port())
    st = _read_state(p)
    if not st or not _pid_alive(st.get("pid")):
        return
    _register_ext_engine(p, st=st)


def _port(port=None):
    if port:
        return int(port)
    st = _read_state()
    return int(st.get("port") or _DEFAULT_PORT)


def _pause_torch_models(tag=""):
    """MAGI-2 需要整卡/大量显存：先卸载服务端空闲 torch 模型（pin/其它租约跳过）。"""
    try:
        from app.main import models as _models
        done = _models.unload(None)
        if done:
            print(f"[magi2] {tag} 先卸载 torch 常驻模型: {done}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[magi2] 卸载 torch 模型跳过: {e}", flush=True)


def _cancel_check():
    try:
        from app import execution
        execution.check_cancelled()
    except ImportError:
        return


# --------------------------------------------------------------- 对象桥接
def _store():
    from app.main import store
    return store


def _current_job():
    try:
        from app import execution
        return execution.current()
    except Exception:
        return None


def _progress(job, cur, total):
    if job is not None:
        try:
            job.set_progress(int(cur), int(total))
        except Exception:
            pass


def _new_work(prefix):
    _clean_old_tmp()
    os.makedirs(TMP_ROOT, exist_ok=True)
    d = os.path.join(TMP_ROOT, f"{prefix}_{int(time.time())}_{random.randint(1000, 9999)}")
    os.makedirs(d, exist_ok=True)
    return d


def _clean_old_tmp(max_age=None):
    if max_age is None:
        max_age = TMP_MAX_AGE
    try:
        now = time.time()
        for name in os.listdir(TMP_ROOT):
            p = os.path.join(TMP_ROOT, name)
            try:
                if os.path.isfile(p):
                    if now - os.path.getmtime(p) > max_age:
                        os.unlink(p)
                elif os.path.isdir(p):
                    if not os.listdir(p) or now - os.path.getmtime(p) > max_age:
                        shutil.rmtree(p, ignore_errors=True)
            except OSError:
                continue
    except OSError:
        pass


def _audio_to_wav(item, path):
    import numpy as np
    t = item["audio"]
    if hasattr(t, "detach"):
        t = t.detach().cpu().float().numpy()
    else:
        t = np.asarray(t, dtype=np.float32)
    t = np.clip(t, -1.0, 1.0)
    sr = int(item.get("sample_rate") or 44100)
    inter = (t * 32767.0).astype(np.int16).T
    if inter.ndim == 1:
        inter = inter.reshape(-1, 1)
    n_ch = int(inter.shape[1])
    if n_ch == 1:
        inter = np.repeat(inter, 2, axis=1)
        n_ch = 2
    pcm16 = inter.tobytes()
    byte_rate = sr * n_ch * 2
    hdr = (b"RIFF" + (36 + len(pcm16)).to_bytes(4, "little") + b"WAVE"
           + b"fmt " + (16).to_bytes(4, "little")
           + (1).to_bytes(2, "little") + n_ch.to_bytes(2, "little")
           + sr.to_bytes(4, "little") + byte_rate.to_bytes(4, "little")
           + (n_ch * 2).to_bytes(2, "little") + (16).to_bytes(2, "little")
           + b"data" + len(pcm16).to_bytes(4, "little"))
    with open(path, "wb") as f:
        f.write(hdr + pcm16)
    return path


def _materialize_images(work, imgs, tmp_files, prefix="ref_img"):
    paths = []
    for i, pil in enumerate(imgs):
        p = os.path.join(work, f"{prefix}{i}.png")
        pil.convert("RGB").save(p)
        tmp_files.append(p)
        paths.append(p)
    return paths


def _video_path(obj):
    p = obj.get("path") if isinstance(obj, dict) else None
    if not p or not os.path.isfile(str(p)):
        raise ValueError("magi2: 视频对象无落盘 path——上游须经 load-video/save-video 落盘形态")
    return str(p)


def _image_ref_list(image, image_refs):
    imgs = []
    if image is not None:
        imgs.append(image if not isinstance(image, list) else image[0])
    for rid in [s.strip() for s in str(image_refs or "").split(",") if s.strip()]:
        data = _store().get(rid, "IMAGE")["data"]
        imgs.append(data if not isinstance(data, list) else data[0])
    return imgs


def _build_ref_groups(work, image, image_refs, video, audio, tmp_files,
                      first_image_mode=True):
    """构造 MAGI-2 reference_groups（顺序即 ref_1/ref_2...）。

    首帧 image 走 image_path（I2V），其余参考图/视频+音频/独立音频组成 R2V 组。
    """
    groups = []
    ref_imgs = _image_ref_list(None if first_image_mode else image, image_refs)
    for p in _materialize_images(work, ref_imgs, tmp_files, "ref_img"):
        groups.append({"image_path": p})
    vpath = _video_path(video) if video is not None else None
    apath = None
    if audio is not None:
        apath = _audio_to_wav(audio, os.path.join(work, "ref_audio.wav"))
        tmp_files.append(apath)
    if vpath:
        g = {"video_path": vpath}
        if apath:
            g["audio_path"] = apath
        groups.append(g)
    elif apath:
        groups.append({"audio_path": apath})
    return groups


# ------------------------------------------------------------ 算子 register
def register(registry):
    registry = _VersionedRegistry(registry, OP_VERSION)

    @registry.register(
        "magi2.load",
        inputs={"model": "STRING", "text_encoder": "STRING",
                "video_decoder": "STRING", "audio_decoder": "STRING",
                "vae": "STRING", "tokenizer": "STRING",
                "models_dir": "STRING", "port": "INT",
                "load_timeout": "INT"},
        outputs={"server": "STRING"},
        description="启动/复用 MAGI-2 sidecar（MAGI2_PYTHON 独立 venv 跑 "
                    "alisson-anjos/MAGI-2-ComfyUI backend；默认资产 /opt/magi2/models "
                    "软链共享盘 qtip_2bit_sharded + qwen3.5_27b_w4a8_int + turbo_vae/"
                    "ear_vae/Wan2.2_VAE）。幂等：pid 存活+health ready+指纹一致→复用；"
                    "否则杀旧起新并把 sidecar 登记到服务端外部引擎账本（magi2@port）。"
                    "默认 T2V；magi2.gen 给 image 即 I2V，给 references 即 R2V。")
    def _op_load(model=DEFAULTS["model"], text_encoder=DEFAULTS["text_encoder"],
                 video_decoder=DEFAULTS["video_decoder"],
                 audio_decoder=DEFAULTS["audio_decoder"],
                 vae=DEFAULTS["vae"], tokenizer=DEFAULTS["tokenizer"],
                 models_dir="", port=_DEFAULT_PORT, load_timeout=300):
        t0 = time.time()
        _pause_torch_models("magi2.load")
        paths = _resolve_all(model, text_encoder, video_decoder, audio_decoder,
                             vae, tokenizer, models_dir or MAGI2_MODELS)
        st, reused, h = _ensure_server(paths, int(port), int(load_timeout))
        # 登记声明显存（原来写死 0 → 账本对 magi2 失明，闸门算不出它要占多少）；
        # 声明值落到 state 里，_touch_engine（/free 后再次 gen）据此抬回账本。
        _need_mb = _auto_vram_need_mb()
        if st.get("vram_mb_declared") != _need_mb:
            st = _write_state({**st, "vram_mb_declared": _need_mb})
        _register_ext_engine(int(st["port"]), st=st, vram_mb=_need_mb)
        _clean_old_tmp()
        info = {"port": st["port"], "reused": reused,
                "gpu": h.get("gpu", "?"), "version": h.get("version", "?"),
                "vram_free_mb": h.get("vram_free_mb"),
                "vram_total_mb": h.get("vram_total_mb"),
                "model": paths["model"], "pid": st.get("pid"),
                "boot_s": round(time.time() - t0, 1)}
        print(f"[magi2] load {'复用' if reused else '新起'}: {info}", flush=True)
        return {"server": json.dumps(info, ensure_ascii=False)}

    @registry.register(
        "magi2.gen",
        inputs={"prompt": "STRING", "image": "IMAGE",
                "reference_images": "STRING", "reference_video": "VIDEO",
                "reference_audio": "AUDIO",
                "resolution": "STRING", "aspect_ratio": "STRING",
                "width": "INT", "height": "INT", "fps": "FLOAT",
                "seconds": "FLOAT", "steps": "INT", "seed": "INT",
                "top_k": "INT", "cache_mode": "STRING",
                "sampler": "STRING", "scheduler": "STRING",
                "video_shift": "FLOAT", "audio_shift": "FLOAT",
                "vram_preset": "STRING", "vram_cache_gb": "FLOAT",
                "ram_cache_gb": "FLOAT", "experts_per_batch": "INT",
                "token_chunk": "INT", "tile_size": "INT",
                "attention_backend": "STRING", "port": "INT",
                "render_timeout": "INT"},
        outputs={"video": "VIDEO", "frames": "INT", "width": "INT",
                 "height": "INT", "seed": "INT", "wall_s": "FLOAT"},
        description="MAGI-2 生成（T2V / I2V 给 image / R2V 给 "
                    "reference_images+reference_video+reference_audio）：prompt 里 "
                    "reference 依次是 ref_1/ref_2...；输出带 44.1kHz 立体声 AAC 音轨的 "
                    "mp4（H.264 352p/540p/720p，12.5/25fps，默认 16 步无 CFG）。"
                    "支持 job 取消（DELETE sidecar job）；进度按采样层映射 0..100。")
    def _op_gen(prompt="", image=None, reference_images="", reference_video=None,
                reference_audio=None, resolution="352p", aspect_ratio="16:9",
                width=0, height=0, fps=12.5, seconds=5.0, steps=16, seed=-1,
                top_k=8, cache_mode="Off (Exact)", sampler="euler",
                scheduler="magi2_shifted", video_shift=7.0, audio_shift=3.0,
                vram_preset="Auto (Detect GPU)", vram_cache_gb=0.0,
                ram_cache_gb=0.0, experts_per_batch=64, token_chunk=1024,
                tile_size=-1, attention_backend="Default", port=0,
                render_timeout=3600):
        t0 = time.time()
        job = _current_job()
        _progress(job, 0, 100)
        if int(seed) < 0:
            seed = random.randint(1, 2 ** 31 - 1)
        seed = int(seed)
        p = _port(port)
        st = _read_state(p)
        if not st or not _pid_alive(st.get("pid")):
            raise RuntimeError(
                f"magi2.gen: 端口 {p} 的 sidecar 未运行（先跑 magi2-load）")
        _touch_engine(p)
        _pause_torch_models("magi2.gen")

        work = _new_work("gen")
        tmp_files = []
        try:
            # 首帧图（I2V）
            img_path = None
            if image is not None:
                ip = os.path.join(work, "first_frame.png")
                (image if not isinstance(image, list) else image[0]).convert("RGB").save(ip)
                tmp_files.append(ip)
                img_path = ip
            # R2V references（image 作为首帧时不进 references）
            groups = _build_ref_groups(work, image, reference_images,
                                       reference_video, reference_audio,
                                       tmp_files, first_image_mode=True)
            payload = {
                "prompt": str(prompt), "width": int(width), "height": int(height),
                "resolution": str(resolution), "aspect_ratio": str(aspect_ratio),
                "fps": float(fps), "seconds": float(seconds),
                "steps": int(steps), "seed": seed, "top_k": int(top_k),
                "cache_mode": str(cache_mode), "sampler": str(sampler),
                "scheduler": str(scheduler), "video_shift": float(video_shift),
                "audio_shift": float(audio_shift),
                "vram_preset": str(vram_preset), "vram_cache_gb": float(vram_cache_gb),
                "ram_cache_gb": float(ram_cache_gb),
                "experts_per_batch": int(experts_per_batch),
                "token_chunk": int(token_chunk), "tile_size": int(tile_size),
                "attention_backend": str(attention_backend),
            }
            if img_path:
                payload["image_path"] = img_path
            if groups:
                payload["reference_groups"] = groups
            base = f"http://127.0.0.1:{p}"
            print(f"[magi2] 提交 gen: {resolution} {width}x{height} {fps}fps "
                  f"{seconds}s steps={steps} seed={seed} refs={len(groups)} "
                  f"i2v={'Y' if img_path else 'N'}", flush=True)
            stc, body = _http_call("POST", f"{base}/v1/videos", payload, timeout=120)
            if stc not in (200, 202) or not isinstance(body, dict) or not body.get("id"):
                raise RuntimeError(f"magi2: POST /v1/videos 失败: {_err_text(stc, body)}")
            vid = body["id"]
            deadline = time.time() + max(10, int(render_timeout))
            last_pct = -1
            final = body
            cancelled = False
            try:
                while True:
                    stc, info = _http_call("GET", f"{base}/v1/videos/{vid}", timeout=60)
                    if stc != 200 or not isinstance(info, dict):
                        raise RuntimeError(f"magi2: 查询 job {vid} 失败: {_err_text(stc, info)}")
                    status = info.get("status")
                    pct = int(info.get("progress") or 0)
                    if pct != last_pct:
                        _progress(job, max(1, min(99, pct)), 100)
                        last_pct = pct
                    if status == "completed":
                        final = info
                        break
                    if status == "cancelled":
                        raise RuntimeError("magi2: 生成被取消")
                    if status == "failed":
                        raise RuntimeError(
                            f"magi2: 生成失败: {info.get('error') or 'unknown error'}")
                    if time.time() > deadline:
                        raise RuntimeError(
                            f"magi2: 生成超时（{render_timeout}s，最后 status={status} pct={pct}）")
                    try:
                        _cancel_check()
                    except BaseException:
                        cancelled = True
                        raise
                    time.sleep(1.0)
            finally:
                if cancelled:
                    try:
                        _http_call("DELETE", f"{base}/v1/videos/{vid}", timeout=30)
                    except Exception:
                        pass
            out_path = final.get("output") or ""
            if not out_path or not os.path.isfile(out_path):
                raise RuntimeError(f"magi2: 产物不存在: {out_path}")
            frames = int(final.get("frames") or 0)
            w = int(final.get("width") or width or 0)
            h = int(final.get("height") or height or 0)
            out_fps = float(final.get("fps") or fps)
            wall_s = round(float(final.get("wall_s") or (time.time() - t0)), 1)
            _progress(job, 100, 100)
            print(f"[magi2] gen ok: {frames}帧 {w}x{h} fps={out_fps} seed={seed} "
                  f"wall={wall_s}s total={time.time()-t0:.1f}s", flush=True)
            return {"video": {"path": out_path, "fps": out_fps,
                              "num_frames": frames, "_delete_source": True},
                    "frames": frames, "width": w, "height": h,
                    "seed": seed, "wall_s": wall_s}
        finally:
            for f in tmp_files:
                try:
                    os.unlink(f)
                except OSError:
                    pass
            _clean_old_tmp()

    @registry.register(
        "magi2.free",
        inputs={"port": "INT"},
        outputs={"freed": "STRING"},
        description="MAGI-2 sidecar POST /free：gc + empty_cache 回收显存/内存"
                    "（保留进程；下次 gen 自动重新加载）。port=0 释放全部已知实例。")
    def _op_free(port=0):
        req_port = int(port or 0)
        ports = _all_state_ports() if req_port == 0 else [req_port]
        if not ports:
            ports = [_DEFAULT_PORT]
        results = []
        ok_all = True
        for p in ports:
            st = _read_state(p)
            pp = int(st.get("port") or p)
            stc, body = _http_call("POST", f"http://127.0.0.1:{pp}/free",
                                   {}, timeout=120)
            ok = stc == 200 and isinstance(body, dict) and bool(body.get("ok"))
            resp = body if isinstance(body, (dict, list)) else str(body)
            if not ok:
                ok_all = False
            else:
                _register_ext_engine(pp, vram_mb=0)
            results.append({"port": pp, "ok": ok, "response": resp})
            print(f"[magi2] free port={pp} status={stc}: {resp}", flush=True)
        if len(results) == 1:
            r0 = results[0]
            if not r0["ok"]:
                raise RuntimeError(f"magi2.free: /free 失败（port={r0['port']}）: {r0['response']}")
            return {"freed": json.dumps(r0["response"], ensure_ascii=False)}
        if not ok_all:
            bad = [r["port"] for r in results if not r["ok"]]
            raise RuntimeError(f"magi2.free: 部分实例 /free 失败 ports={bad}: {results}")
        return {"freed": json.dumps({"ok": True, "results": results}, ensure_ascii=False)}

    @registry.register(
        "magi2.stop",
        inputs={"port": "INT"},
        outputs={"stopped": "STRING"},
        description="停止 MAGI-2 sidecar 进程并清理状态/外部引擎登记（port=0 默认"
                    "停全部已知实例）。/free 只回收显存保留进程；stop 直接退出。")
    def _op_stop(port=0):
        req_port = int(port or 0)
        ports = _all_state_ports() if req_port == 0 else [req_port]
        stopped = []
        for p in ports:
            st = _read_state(p)
            pid = st.get("pid")
            killed = False
            if pid and _pid_alive(pid):
                _stop_pid(int(pid))
                killed = not _pid_alive(int(pid))
            _remove_state(p)
            _unregister_ext_engine(p)
            stopped.append({"port": p, "pid": pid, "killed": killed})
            print(f"[magi2] stop port={p} pid={pid} killed={killed}", flush=True)
        return {"stopped": json.dumps({"stopped": stopped}, ensure_ascii=False)}


# ===========================================================================
# Sidecar 进程入口（`MAGI2_PYTHON magi2.py --serve ...`，独立 venv）
# ===========================================================================
def _serve_main(argv=None):
    import argparse
    import gc
    import sys
    import traceback

    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--listen", default=f"127.0.0.1:{_DEFAULT_PORT}")
    ap.add_argument("--repo", default=MAGI2_REPO)
    ap.add_argument("--models", default=MAGI2_MODELS)
    ap.add_argument("--model", default="")
    ap.add_argument("--text-encoder", default="")
    ap.add_argument("--video-decoder", default="")
    ap.add_argument("--audio-decoder", default="")
    ap.add_argument("--vae", default="")
    ap.add_argument("--tokenizer", default="")
    args = ap.parse_args(argv)

    host, _, port_s = args.listen.rpartition(":")
    port = int(port_s)

    # 后端路径
    if args.repo not in sys.path:
        sys.path.insert(0, args.repo)

    from pathlib import Path as _Path

    import torch
    from PIL import Image

    from backend import paths as PPaths
    from backend import pipeline as P

    code_dir = PPaths.find_magi2_code_dir()
    paths = {
        "models_dir": os.path.abspath(args.models),
        "model": os.path.abspath(args.model),
        "text_encoder": os.path.abspath(args.text_encoder),
        "video_decoder": os.path.abspath(args.video_decoder),
        "audio_decoder": os.path.abspath(args.audio_decoder),
        "vae": os.path.abspath(args.vae),
        "tokenizer": os.path.abspath(args.tokenizer),
    }
    errs = _validate_paths(paths)
    if errs:
        print("[magi2-serve] 资产校验失败:\n- " + "\n- ".join(errs), flush=True)
        raise SystemExit(2)
    audio_stats = _find_audio_stats(paths["model"])
    os.makedirs(TMP_ROOT, exist_ok=True)

    # 采样尺寸预设（同 CLI）
    presets = {
        "352p": {"16:9": (640, 352), "9:16": (352, 640), "4:3": (512, 384),
                 "3:4": (384, 512), "1:1": (448, 448), "21:9": (768, 320)},
        "540p": {"16:9": (896, 512), "9:16": (512, 896), "4:3": (768, 576),
                 "3:4": (576, 768), "1:1": (672, 672), "21:9": (1024, 432)},
        "720p": {"16:9": (1280, 720), "9:16": (720, 1280), "4:3": (1104, 832),
                 "3:4": (832, 1104), "1:1": (960, 960), "21:9": (1472, 624)},
    }

    class JobCancelled(Exception):
        pass

    jobs = {}
    jobs_lock = threading.Lock()
    active = {"job": None}
    render_count = {"n": 0}

    def _raise_if_cancelled():
        j = active.get("job")
        if j is not None and j.get("cancel_event") is not None and j["cancel_event"].is_set():
            raise JobCancelled("cancelled")

    # 后端在每个阶段/每层调用 pipeline.check_interrupted() —— 接到 job 取消上
    P.check_interrupted = _raise_if_cancelled

    def _vram():
        try:
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                return round(free / 1024**2), round(total / 1024**2)
        except Exception:
            pass
        return None, None

    def _release_memory():
        try:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
        except Exception:
            pass

    def _save_mp4(images, audio, fps, out_path):
        import numpy as np
        import soundfile as sf
        import tempfile
        frames = (images.clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
        wav = audio["waveform"][0].numpy().T
        sr = int(audio["sample_rate"])
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wf:
            wav_path = wf.name
        try:
            sf.write(wav_path, wav, sr)
            _, h, w, _ = frames.shape
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                "-r", f"{float(fps):g}", "-i", "pipe:0",
                "-i", wav_path,
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                "-c:a", "aac", "-b:a", "192k", "-shortest",
                str(out_path),
            ]
            subprocess.run(cmd, input=frames.tobytes(), check=True)
        finally:
            try:
                os.unlink(wav_path)
            except OSError:
                pass

    def _run_job(jid, req):
        job = jobs[jid]
        j = job
        job["status"] = "running"
        job["started"] = time.time()
        active["job"] = job
        t0 = time.time()

        def _set_progress(cur, total, preview=None):
            try:
                cur = int(cur)
                total = int(total)
            except (TypeError, ValueError):
                return
            # 采样阶段占 15..92
            pct = 15.0 + (min(max(cur, 0), max(total, 1)) / max(total, 1)) * 77.0
            job["progress"] = int(max(1, min(99, pct)))
            job["step"] = {"cur": cur, "total": total}

        def _emit(event):
            job["events"].append(event)
            if len(job["events"]) > 200:
                del job["events"][:100]

        try:
            prompt = str(req.get("prompt") or "")
            if not prompt.strip():
                raise ValueError("prompt 不能为空")
            width = int(req.get("width") or 0)
            height = int(req.get("height") or 0)
            if not (width > 0 and height > 0):
                res = str(req.get("resolution") or "352p")
                ar = str(req.get("aspect_ratio") or "16:9")
                if res not in presets or ar not in presets[res]:
                    raise ValueError(f"不支持的 resolution/aspect_ratio: {res} {ar}")
                width, height = presets[res][ar]
            fps = float(req.get("fps") or 12.5)
            seconds = float(req.get("seconds") or 5.0)
            steps = int(req.get("steps") or 16)
            top_k = int(req.get("top_k") or 8)
            seed = int(req.get("seed") or 42)
            cache_mode = str(req.get("cache_mode") or "Off (Exact)")
            sampler_name = str(req.get("sampler") or "euler")
            scheduler = str(req.get("scheduler") or "magi2_shifted")
            video_shift = float(req.get("video_shift") or 7.0)
            audio_shift = float(req.get("audio_shift") or 3.0)
            attention_backend = str(req.get("attention_backend") or "Default")

            job["progress"] = 3
            ref_groups = req.get("reference_groups") or None
            img_path = str(req.get("image_path") or "").strip()

            # 1) 文本编码（+R2V 参考文本槽）
            _raise_if_cancelled()
            cond = P.encode_text(
                _Path(paths["text_encoder"]), prompt, code_dir,
                tokenizer_override=paths["tokenizer"],
                reference_groups=ref_groups,
            )
            job["progress"] = 10

            # 2) R2V 参考媒体 latent
            ref_latents = None
            if ref_groups:
                _raise_if_cancelled()
                ref_spec = {"groups": ref_groups}
                ref_latents = P.encode_references(
                    ref_spec,
                    vae_path=_Path(paths["vae"]),
                    audio_decoder_path=_Path(paths["audio_decoder"]),
                    code_dir=code_dir,
                    audio_stats_override=audio_stats,
                )
                job["progress"] = 16

            # 3) 首帧（I2V）
            first_frame = None
            if img_path:
                _raise_if_cancelled()
                first_frame = P.encode_first_frame(
                    _Path(paths["vae"]), Image.open(img_path), width, height, code_dir)
                job["progress"] = 18

            # 4) 采样
            _raise_if_cancelled()
            swap = P.SwapConfig(
                vram_preset=str(req.get("vram_preset") or "Auto (Detect GPU)"),
                experts_per_batch=int(req.get("experts_per_batch") or 64),
                token_chunk=int(req.get("token_chunk") or 1024),
                prefetch=True, fast_grouped_mm=True,
                ram_cache_gb=float(req.get("ram_cache_gb") or 0.0),
                vram_cache_gb=float(req.get("vram_cache_gb") or 0.0),
                direct_io=True, keep_in_ram=False,
            )
            model_bundle = {"model_path": _Path(paths["model"]),
                            "code_dir": code_dir, "swap": swap}
            job["progress"] = 20
            samples = P.sample_latents(
                model_bundle, cond, width, height, seconds, fps, steps,
                top_k, seed,
                first_frame=first_frame,
                progress_cb=_set_progress,
                cache_mode=cache_mode, batch_size=1,
                sampler_name=sampler_name, scheduler=scheduler,
                video_shift=video_shift, audio_shift=audio_shift,
                ref_latents=ref_latents,
                attention_backend=attention_backend,
            )
            job["progress"] = 93
            _raise_if_cancelled()

            # 5) 解码
            tile = int(req.get("tile_size") if req.get("tile_size") is not None else -1)
            images, audio, out_fps = P.decode_samples(
                samples,
                _Path(paths["video_decoder"]), _Path(paths["audio_decoder"]),
                tile_size=tile, audio_stats_override=audio_stats,
            )
            job["progress"] = 97
            _raise_if_cancelled()

            # 6) 落盘 mp4
            out_path = os.path.join(TMP_ROOT, f"magi2_{jid}.mp4")
            _save_mp4(images, audio, out_fps, out_path)
            frames = int(images.shape[0])
            job.update({
                "status": "completed", "progress": 100,
                "output": out_path, "frames": frames,
                "width": width, "height": height, "fps": float(out_fps),
                "seed": seed, "wall_s": round(time.time() - t0, 1),
                "finished": time.time(),
            })
            render_count["n"] += 1
            print(f"[magi2-serve] job {jid[:8]} done {frames}帧 {width}x{height} "
                  f"fps={out_fps} seed={seed} wall={job['wall_s']}s", flush=True)
        except JobCancelled:
            job.update({"status": "cancelled", "error": "cancelled",
                        "finished": time.time()})
            print(f"[magi2-serve] job {jid[:8]} cancelled", flush=True)
        except BaseException as e:  # noqa: BLE001
            tb = traceback.format_exc(limit=8)
            job.update({"status": "failed", "error": f"{type(e).__name__}: {e}",
                        "traceback": tb[-2000:], "finished": time.time()})
            print(f"[magi2-serve] job {jid[:8]} failed: {e}\n{tb}", flush=True)
        finally:
            active["job"] = None
            _release_memory()

    # ---- HTTP server
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _json(self, code, body):
            raw = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b""
            try:
                return json.loads(raw.decode()) if raw else {}
            except ValueError:
                return {}

        def do_GET(self):
            if self.path == "/health":
                free, total = _vram()
                with jobs_lock:
                    vals = list(jobs.values())
                    running = sum(1 for j in vals if j["status"] == "running")
                    queued = sum(1 for j in vals if j["status"] == "queued")
                gpu = "cpu"
                try:
                    if torch.cuda.is_available():
                        gpu = torch.cuda.get_device_name(0)
                except Exception:
                    pass
                self._json(200, {
                    "ok": True, "ready": True, "status": "ok",
                    "version": SIDECAR_VERSION, "gpu": gpu,
                    "vram_free_mb": free, "vram_total_mb": total,
                    "jobs_in_progress": running, "jobs_queued": queued,
                    "renders": render_count["n"],
                    "pid": os.getpid(), "port": port,
                })
                return
            if self.path.startswith("/v1/videos/"):
                jid = self.path.split("/v1/videos/", 1)[1].split("?", 1)[0]
                with jobs_lock:
                    j = jobs.get(jid)
                    if not j:
                        self._json(404, {"error": "job not found"})
                        return
                    out = {k: v for k, v in j.items()
                           if k not in ("events", "cancel_event")}
                self._json(200, out)
                return
            self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path == "/free":
                _release_memory()
                free, total = _vram()
                self._json(200, {"ok": True, "vram_free_mb": free,
                                 "vram_total_mb": total})
                return
            if self.path == "/v1/videos":
                req = self._body()
                jid = os.urandom(8).hex()
                ev = threading.Event()
                with jobs_lock:
                    # 清理 2 小时前的旧完成 job 记录
                    now = time.time()
                    for k in list(jobs):
                        if (jobs[k]["status"] in ("completed", "failed", "cancelled")
                                and now - jobs[k].get("finished", now) > 7200):
                            jobs.pop(k, None)
                    jobs[jid] = {
                        "id": jid, "status": "queued", "progress": 0,
                        "created": now, "events": [], "cancel_event": ev,
                    }
                th = threading.Thread(target=_run_job, args=(jid, req), daemon=True)
                th.start()
                self._json(202, {"id": jid, "status": "queued"})
                return
            self._json(404, {"error": "not found"})

        def do_DELETE(self):
            if self.path.startswith("/v1/videos/"):
                jid = self.path.split("/v1/videos/", 1)[1].split("?", 1)[0]
                with jobs_lock:
                    j = jobs.get(jid)
                    if not j:
                        self._json(404, {"error": "job not found"})
                        return
                    ev = j.get("cancel_event")
                    if ev is not None:
                        ev.set()
                    if j["status"] == "queued":
                        j["status"] = "cancelled"
                    try:
                        if j.get("output") and os.path.isfile(j["output"]):
                            os.unlink(j["output"])
                    except OSError:
                        pass
                self._json(200, {"ok": True, "id": jid})
                return
            self._json(404, {"error": "not found"})

    srv = ThreadingHTTPServer((host or "127.0.0.1", port), H)
    print(f"[magi2-serve] listening {host}:{port} model={paths['model']} "
          f"te={os.path.basename(paths['text_encoder'])}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    _serve_main()

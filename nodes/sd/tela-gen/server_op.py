"""tela 族：sfumato-ai/tela（裸金属 C++20/CUDA H3 推理引擎）sidecar 集成。

算子（v2，2026-12-15 对齐 tela v0.5.21）：
- tela.load(checkpoint, quant, vram_budget, lora_spec, spark, extra_flags, port,
  load_timeout) → server（STRING）：幂等 spawn/复用 `tela serve` 常驻子进程
- tela.gen(image/image_refs/guide/audio/extend_video/dub_video/control_*,
  prompt, ... 采样/尺寸/窗口/refmod/upscaler/latent_upscaler/guidance/slg)
  → video（VIDEO）/ image（IMAGE）+ frames/width/height/seed/wall_s
- tela.edit(video|image, mask_*, ref_image, prompt, denoise, facefix,
  diff_diffusion, ...) → video/ image + 尺寸耗时（局部重绘 / 修脸）
- tela.refmod(image/image_refs/video/audio, name, concept, ...) → refmod（STRING）
  （`tela refmod` 子命令：预编码参考为可复用 latent 模块 refmods/<name>.safetensors）
- tela.upscale(video|image, upscaler, ...) → video/image + 尺寸耗时
  （standalone RelayVSR / SeedVR2 超分，无需 prompt/checkpoint）
- tela.free() → freed（STRING）：POST /free 释放 DiT/codec 显存

背景（2026-12-05 调研 v0.4.11；2026-12-12 二进制升 v0.5.19；
2026-12-15 节点切到 v0.5.21 的 `/v1/*` 接口）：
tela 是零 Python 单二进制引擎，`tela serve` 常驻 HTTP/JSON（127.0.0.1:8765），
权重 + Qwen3-VL KV 前缀缓存跨请求常驻，POST /free 秒级回收 ~12.7GiB。
相对 diffusers 栈：INT4/W4A8 预校准权重 11.8GB（HF sfumato-ai/MiniMax-H3-INT4，
sm_86+ 通用）、加载 ~1.4s、比 ComfyUI 快 2.4~3.2×、6GB 档显存可跑。
License：Sfumato Source-Available Community License（个人/非商业/营收
<$1M 免费； Redistribution 须保留 LICENSE）。

架构（sidecar）：算子跑在推理服务进程内，tela serve 是**独立子进程**
（start_new_session，不随 uvicorn 重启而死）：
  状态文件 {TELA_STATE_DIR}/tela-serve.json 记 {pid,port,fingerprint}；
  复用条件 = pid 存活 + GET /health ready + 配置指纹一致；否则杀旧起新。
  spawn 带 `--allow-local-paths`（/v1/* 允许本地路径 refs/canvas/mask——我们
  在服务端本地物化临时文件后以路径传参，省 base64 体积）与
  `--allow-legacy-render`（兼容旧版调用，0.5.x 该路由默认禁用且已 deprecated）。

服务契约（v0.5.21 `native/apps/tela/serve/*` 实证）：
- GET  /health → {ok,ready,version,gpu,vram_free_mb,vram_total_mb}
- POST /v1/videos → 202 入队 {id:"vid_...",status:"queued",...}；
  GET /v1/videos/{id} → {status queued|in_progress|completed|failed,
  progress 0..100, width/height/frames/seconds/size, tela:{wall_ms,dit_ms,...}}；
  GET /v1/videos/{id}/content → mp4 字节；DELETE /v1/videos/{id} 清临时文件。
  请求：refs（字符串或结构化 {data,size,window,prompt_only}）、mask /
  inpaint_mask（顶层，白=重绘）+ mask_invert/mask_grow/mask_feather(0..256)、
  options（key=value 数组，含 canvas=/denoise=/facefix=on/diff-diffusion=/
  extend=/dub=/controlnet=/control=/upscaler=/latent-upscaler=/guidance=/
  slg=/refmod=/shift=/window-* 等）以及 prompt/frames/size/seed/sampler/
  steps/cfg/audio/crf 等标量字段。
- POST /v1/images/generations|edits → 同步 {data:[{url}|{b64_json}],size}；
  edits 的 image + mask 自动提升为 canvas+mask（局部重绘）。
- POST /free → {ok,vram_free_mb,vram_total_mb}
- `tela refmod --ref <path>[:mp] ... -o <name>` → $TELA_MODELS/refmods/<name>.safetensors
  子命令（VAE 编码，不加载 DiT；独立进程运行）。
- `--extend`/`--dub`/`--controlnet`/`--guidance`/`--slg` 等为 0.5.20/0.5.21 新增；
  `shots`/`--metadata`/`--from` 仅 CLI 参数（serve 的 HTTP spec 不支持），未接线。

权重布局（--models 目录，与 ComfyUI 同构）：
  diffusion_models/  INT4 DiT（自包含：minimax-h3-ref2va|fl2va|image-int4.safetensors）
  text_encoders/     qwen3vl_32b_minimax_h3_int8_convrot.safetensors
  vae/               minimax_h3_video_vae_int8_convrot + audio_vae_fp32
  loras/             turbo/DMD/Pika 等
  refmods/           `tela refmod` 产出（v4 单项 / v5 多项 bundle）
  model_patches/     Fun ControlNet-Union v2（--controlnet）
  upscale_models/    RelayVSR / SeedVR2 权重；latent_upscale_models/ 3D-Conv latent upscaler

对象桥接：tela 只认本地文件路径——IMAGE 对象（PIL）物化为临时 png；
VIDEO 对象用落盘 path 直通；AUDIO 对象（tensor (2,N) f32）写 PCM16 wav
（复刻 app/main.py GET /audios 的手工 RIFF 封装）。产出 mp4 走对象仓库
「预编码直通」（{"path",...} → _adopt_video_file 拷贝入库，不重编码）。
"""
import json
import os
import random
import re
import shlex
import shutil
import subprocess
import time
import urllib.error
import urllib.request

# --- F1 族版本化（dev-plan §47）：算子身份 = 实现内容 ------------------------
# OP_VERSION 由 nodes/_tools/sync-common.py 依本文件内容自动改写（幂等），禁止手改。
OP_VERSION = "b82b4ce6391d"
OP_FAMILY = "tela"  # 必须等于本文件 stem（gate J 校验）


class _VersionedRegistry:
    def __init__(self, inner, version):
        self._inner = inner
        self._version = version

    def register(self, name, inputs, outputs, description=""):
        return self._inner.register(f"{name}@{self._version}", inputs,
                                    outputs, description)


# ---------------------------------------------------------------------------

# v0.4.11 release tar 布局：二进制在 bin/ 子目录（/opt/tela/bin/tela）；
# 机器上另有 /opt/tela/tela 软链兜底。env 可覆盖。
TELA_BIN = os.environ.get("TELA_BIN", "/opt/tela/bin/tela")
TELA_MODELS = os.environ.get(
    "TELA_MODELS", "/var/lib/flowx-inference/models/tela")
TELA_STATE_DIR = os.environ.get(
    "TELA_STATE_DIR", "/var/lib/flowx-inference")
STATE_FILE = os.path.join(TELA_STATE_DIR, "tela-serve.json")
LOG_FILE = os.path.join(TELA_STATE_DIR, "log", "tela-serve.log")
TMP_ROOT = os.path.join(TELA_STATE_DIR, "tmp", "tela")
_DEFAULT_PORT = 8765
_REFMOD_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
# 临时产物清理阈值（秒）：tela 输出 mp4 入库时拷贝后即删源，残余 png/wav 与
# 空目录最多留这么久（旧默认 7200s 太长，100GB 盘容易吃紧）。
TMP_MAX_AGE = float(os.environ.get("TELA_TMP_MAX_AGE", "600"))
# tela.load 前的最小可用磁盘（MB）：vram_budget 小档会 spill 到磁盘，历史上
# 出现过 SpillSession 磁盘不足（12.37GB < 12.58GB）导致加载失败。
MIN_DISK_FREE_MB = int(os.environ.get("TELA_MIN_DISK_FREE_MB", "2048"))


# ---------------------------------------------------------------- 状态与进程
# 多实例支持（治理）：state 文件由旧的单对象平铺结构升级为
#   {"instances": {"<port>": {...}}, "last_port": <int>}
# 旧平铺结构读取时自动迁移（兼容升级前后的状态文件）；按 port 分 key
# 避免第二个 tela.load 覆盖前一个实例的 pid/port 造成孤儿进程泄漏显存。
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
    # 旧版平铺 {pid, port, fingerprint, ...}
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
    """取某个 port 的实例状态（port=None = last_port/默认端口）。"""
    st = _load_state_all()
    if port is None:
        port = st.get("last_port") or _DEFAULT_PORT
    try:
        p = int(port)
    except (TypeError, ValueError):
        p = _DEFAULT_PORT
    return dict(st["instances"].get(str(p)) or {})


def _write_state(instance, set_last=True):
    """写入/更新某 port 的实例状态；返回落盘后的实例 dict。"""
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


def _parse_vram_budget_mb(vb):
    """vram_budget 字符串 → MB（auto/空 → 0=未知）。"""
    m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(gb|gib|mb)?\s*$",
                 str(vb or "").lower())
    if not m:
        return 0
    val = float(m.group(1))
    unit = m.group(2) or "gb"
    if unit == "mb":
        return int(val)
    return int(val * 1024)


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
    """加载前磁盘余量检查（防 spill/写盘失败后才报晦涩错误）。返回可用 MB。"""
    need = int(min_mb if min_mb is not None else MIN_DISK_FREE_MB)
    root = _existing_dir(TMP_ROOT)
    try:
        free_mb = int(shutil.disk_usage(root).free // 1024**2)
    except OSError:
        return None
    if need > 0 and free_mb < need:
        raise RuntimeError(
            f"tela.load: 磁盘可用 {free_mb}MB < 最小值 {need}MB（目录 {root}）。"
            f"请清理 object_cache / tmp/tela / .cache/tela/prompts 后重试，"
            f"或调低 TELA_MIN_DISK_FREE_MB。")
    return free_mb


# ------------------------------------------------- 外部引擎登记（治理账本）
# 服务端 app.ext_engines 登记簿：/health 透出 tela 显存/存活；余量不足时
# ModelManager 自动 POST /free（release_url），不再依赖人肉插 tela-free 节点。
def _ext_engine_name(port):
    return f"tela@{int(port)}"


def _register_ext_engine(port, st=None, vram_mb=None):
    """把 tela sidecar 登记到服务端外部引擎账本（老服务端无此模块时跳过）。"""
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
            vram_mb = int(st.get("vram_mb_declared")
                          or _parse_vram_budget_mb(st.get("vram_budget")) or 0)
        ext_engines.register(
            _ext_engine_name(port), kind="sidecar", pid=st.get("pid"),
            port=port, vram_mb=int(vram_mb or 0),
            health_url=f"http://127.0.0.1:{port}/health",
            release_url=f"http://127.0.0.1:{port}/free",
            auto_release=True,
            meta={"family": "tela",
                  "checkpoint": st.get("checkpoint", ""),
                  "fingerprint": st.get("fingerprint", ""),
                  "vram_budget": st.get("vram_budget", "")})
    except Exception as e:  # noqa: BLE001 - 登记失败不影响渲染
        print(f"[tela] ext_engines 登记失败（忽略）: {e}", flush=True)


def _unregister_ext_engine(port):
    try:
        from app import ext_engines
        ext_engines.unregister(_ext_engine_name(port))
    except Exception:
        pass


def _touch_engine(port=None):
    """渲染/操作前刷新外部引擎登记（服务重启后登记簿为空；/free 后 vram 归零，
    下次 render 自动重载模型，这里把声明显存抬回 vram_budget 档）。"""
    p = int(port or _port())
    st = _read_state(p)
    if not st or not _pid_alive(st.get("pid")):
        return
    _register_ext_engine(p, st=st)


def _cancel_check():
    """协作式取消检查点（异步 job 上下文生效；同步/测试上下文为空操作）。"""
    try:
        from app import execution
        execution.check_cancelled()
    except ImportError:
        return


def _run_cmd_cancellable(cmd, timeout, env, poll=0.5):
    """可取消的子进程运行（tela.upscale / refmod 长命令）：返回 (rc, out)。"""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=env)
    deadline = time.time() + max(5, int(timeout))
    out = err = ""
    while True:
        try:
            out, err = proc.communicate(timeout=poll)
            return proc.returncode, ((out or "") + (err or ""))
        except subprocess.TimeoutExpired:
            try:
                _cancel_check()
            except BaseException:
                try:
                    proc.kill()
                    proc.communicate(timeout=5)
                except Exception:
                    pass
                raise
            if time.time() > deadline:
                try:
                    proc.kill()
                    out, err = proc.communicate(timeout=5)
                except Exception:
                    pass
                raise RuntimeError(
                    f"命令超时（{timeout}s）: {((out or '') + (err or ''))[-400:]}")


def _http_json(url, payload=None, timeout=10):
    """本机 HTTP JSON；非 2xx/连接失败 → None（GET）/抛错（POST 由调用方定）。"""
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except (OSError, ValueError):
        return None


def _http_call(method, url, payload=None, timeout=60, raw=False):
    """带状态码的本机 HTTP 调用：返回 (status, body)。
    非 2xx 不抛异常（取错误响应体供错误消息）；连接失败抛 OSError。"""
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method=method)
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
        # 连接被拒绝/超时（服务未起/正在重启）：返回 status=0，由调用方决定
        # 重试或报错。⚠ 健康探测 _health 依赖此路径返回 None 而不是抛异常
        # （0.5.21 首次真机 tela-load 踩坑：spawn 前探测端口未监听直接抛
        #  URLError → 整个 tela.load job 失败）。
        return 0, str(e)


def _err_text(status, body):
    """从 OpenAI 风格错误体提取可读消息。"""
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("code") or ""
            return f"HTTP {status}: {msg}"
        if err:
            return f"HTTP {status}: {err}"
        return f"HTTP {status}: {json.dumps(body, ensure_ascii=False)[:300]}"
    return f"HTTP {status}: {str(body)[:300]}"


def _health(port):
    st, body = _http_call("GET", f"http://127.0.0.1:{port}/health",
                          timeout=10)
    return body if st == 200 and isinstance(body, dict) else None


def _fingerprint(checkpoint, quant, vram_budget, lora_spec, spark,
                 extra_flags, port):
    # ⚠ 把 OP_VERSION 纳入指纹：算子升级（如切 /v1/* 需要新 startup 旗标）
    # 后，旧指纹的常驻 sidecar 必须被重启，不能复用旧参数启动的进程。
    raw = json.dumps([checkpoint, quant, vram_budget, lora_spec, spark,
                      extra_flags, port, OP_VERSION], sort_keys=True)
    import hashlib
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _stop_pid(pid):
    """SIGTERM → 10s 宽限 → SIGKILL（tela serve 无优雅停机端点）。"""
    try:
        os.kill(pid, 15)
    except OSError:
        return
    for _ in range(20):
        if not _pid_alive(pid):
            return
        time.sleep(0.5)
    try:
        os.kill(pid, 9)
    except OSError:
        pass
    time.sleep(1.0)


def _serve_cmd(checkpoint, quant, vram_budget, lora_spec, spark,
               extra_flags, port):
    """构造 `tela serve` 命令行（契约：docs/cli.md Core Flags）。"""
    if not os.path.exists(TELA_BIN):
        raise FileNotFoundError(
            f"tela.load: 未找到 tela 二进制 {TELA_BIN}（env TELA_BIN 可覆盖）"
            "——下载 https://github.com/sfumato-ai/tela/releases 的 "
            "tela-linux-x86_64.tar.gz 解压到 /opt/tela/")
    cmd = [TELA_BIN, "serve", "--listen", f"127.0.0.1:{int(port)}"]
    ck = str(checkpoint or "").strip()
    if ck:
        cmd += ["--checkpoint", ck if os.path.sep in ck
                else os.path.join(TELA_MODELS, "diffusion_models", ck)]
    for q in [s.strip() for s in str(quant or "").split(",") if s.strip()]:
        cmd += ["--quant", q]
    for spec in [s.strip() for s in str(lora_spec or "").split(",") if s.strip()]:
        cmd += ["--lora", spec]
    vb = str(vram_budget or "auto").strip()
    if vb and vb != "auto":
        cmd += ["--vram-budget", vb]
    cmd += ["--spark", "on" if int(spark) else "off"]
    # /v1/* 接口允许本地路径参数（refs/canvas/mask/extend/dub 等）：我们在
    # 服务端本地物化临时文件后以路径传参（省 base64，且与旧 /render 行为一致）。
    cmd += ["--allow-local-paths"]
    # tela ≥0.5.x 默认禁用 legacy POST /render（推 OpenAI 风 /v1/* API）；
    # 本族 v2 已切 /v1/*，保留该旗标兼容旧版直接 /render 调试。
    cmd += ["--allow-legacy-render"]
    if str(extra_flags or "").strip():
        cmd += shlex.split(str(extra_flags))
    return cmd


# ------------------------------------------------ sidecar 启动闸门（2027-01）
def _auto_vram_need_mb(frac=0.7):
    """vram_budget=auto 时的保守需求估计：物理总量 × frac（拿不到 → 0=未知）。"""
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

    为什么需要（2027-01）：`_evict_if_needed` 只挂在 torch 模型加载路径上，插件算子
    自己 spawn sidecar 时**完全不经过 ModelManager** ⇒ tela 与 magi2 同卡互相挤占、
    必 OOM（exec 2780 实证：tela 占 7.22GiB，magi2 只拿到 4.08GiB）。
    旧服务端没有 reserve() 时降级放行（保持向后兼容）。
    """
    try:
        from app import ext_engines
        # ⚠️ ModelManager 单例在 app.main（不是 app.models 模块）——写成
        # `from app import models` 会静默 ImportError、闸门被跳过（真机踩过）。
        from app.main import models
    except Exception as e:  # noqa: BLE001 - 旧服务端/无 torch 环境降级放行
        print(f"[tela] reserve 不可用（放行）: {type(e).__name__}: {e}", flush=True)
        return {"ok": True, "skipped": f"{type(e).__name__}: {e}"[:160]}
    if not hasattr(ext_engines, "reserve"):
        print(f"[tela] 服务端无 ext_engines.reserve（旧版本），放行", flush=True)
        return {"ok": True, "skipped": "服务端无 reserve（旧版本）"}
    try:
        res = ext_engines.reserve(
            name, int(need_mb or 0),
            probe_free=lambda: models._free_bytes(),
            evict_torch=lambda need: models.evict_for_external(need))
    except Exception as e:  # noqa: BLE001 - 闸门故障不阻断启动
        print(f"[tela] reserve 异常（放行）: {e}", flush=True)
        return {"ok": True, "skipped": str(e)[:160]}
    print(f"[tela] reserve {name} need={need_mb}MB -> ok={res.get('ok')} "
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


def _ensure_server(checkpoint, quant, vram_budget, lora_spec, spark,
                   extra_flags, port, load_timeout):
    """幂等：健康且指纹一致 → 复用；否则杀旧 + spawn + 轮询 ready。"""
    fp = _fingerprint(checkpoint, quant, vram_budget, lora_spec, spark,
                      extra_flags, port)
    port = int(port)
    st = _read_state(port)
    if st.get("fingerprint") == fp and _pid_alive(st.get("pid")):
        h = _health(int(port))
        if h and h.get("ok") and h.get("ready"):
            return st, True, h
        # 指纹一致但还没 ready（首次权重加载中）——继续等，等不到再重启
        if _await_ready(int(port), min(int(load_timeout), 30)) is not None:
            return st, True, _health(int(port)) or {}
    # 指纹不一致或进程已死：清场重启
    if st.get("pid") and _pid_alive(st.get("pid")):
        _stop_pid(int(st["pid"]))
    elif _health(int(port)) and (_health(int(port)) or {}).get("ready"):
        # 端口上有活着的 ready 服务但不是我们 state 记的实例（state pid 死/
        # 无记录）——别的进程占着端口，spawn 只会撞 bind 失败或更糟：把别人
        # 的请求当成自己的。明确报错让用户换 port/清理。
        raise RuntimeError(
            f"tela.load: 端口 {port} 已被其它进程占用（state pid="
            f"{st.get('pid')} 已死但 /health 有 ready 响应）——"
            "换 port 参数或清理占用进程")
    # 启动前磁盘检查（防 spill/写盘失败后才报晦涩错误）
    _check_disk_space()
    # 启动前显存闸门：不足时 LRU 释放其它 sidecar / 淘汰无租约 torch 模型
    _need_mb = _parse_vram_budget_mb(vram_budget) or _auto_vram_need_mb()
    _rsv = _reserve_vram(_ext_engine_name(port), _need_mb)
    if not _rsv.get("ok"):
        _cancel_reserve(_ext_engine_name(port))
        raise RuntimeError(
            "tela.load: 显存不足，拒绝启动 sidecar —— 需 %dMB，仍差 %sMB"
            "（已释放 %s / 淘汰 %s / 忙碌跳过 %s）"
            % (_need_mb, _rsv.get("shortfall_mb"),
               [r.get("name") for r in _rsv.get("released", []) if r.get("ok")],
               [e.get("key") for e in _rsv.get("evicted", [])],
               _rsv.get("skipped_busy")))
    os.makedirs(os.path.dirname(LOG_FILE) or ".", exist_ok=True)
    log = open(LOG_FILE, "ab", buffering=0)
    log.write(f"\n===== tela serve spawn {time.strftime('%F %T')} "
              f"fp={fp} =====\n".encode())
    cmd = _serve_cmd(checkpoint, quant, vram_budget, lora_spec, spark,
                     extra_flags, port)
    env = dict(os.environ)
    env["TELA_MODELS"] = TELA_MODELS
    env.setdefault("TELA_OUTPUT_DIR", TMP_ROOT)
    proc = subprocess.Popen(
        cmd, stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True, cwd=os.path.dirname(TELA_BIN) or None,
        env=env)
    st = {"pid": proc.pid, "port": int(port), "fingerprint": fp,
          "started": time.time(), "checkpoint": str(checkpoint or ""),
          "vram_budget": str(vram_budget or ""),
          "vram_mb_declared": _parse_vram_budget_mb(vram_budget)}
    st = _write_state(st)
    h = _await_ready(int(port), int(load_timeout), proc=proc)
    if h is None:
        _cancel_reserve(_ext_engine_name(port))
        tail = _log_tail()
        alive = proc.poll() is None
        raise RuntimeError(
            f"tela.load: serve 未就绪（{int(load_timeout)}s 内 /health 无 ready，"
            f"pid={proc.pid} {'存活' if alive else '已退出——大概率命令行/权重报错'}）"
            f"\n看日志 {LOG_FILE}\n{tail}")
    return st, False, h


def _await_ready(port, timeout, proc=None):
    """轮询 /health 到 ready；spawn 进程中途退出立即早退（不干等超时）。

    早退判定必须用 Popen.poll()（waitpid WNOHANG，能正确识别僵尸态）而
    不是 os.kill(pid,0)——子进程退出后未 reap 前 kill 0 仍成功（亲生父进程
    不 wait 的僵尸陷阱，单测实证），会白等满 timeout。跨进程复用场景
    （旧实例是已死 uvicorn 的孤儿子进程，reparent 后由 init reap）才用
    _pid_alive，无僵尸陷阱。
    """
    deadline = time.time() + max(5, int(timeout))
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            return None  # 进程已退出（含僵尸态）——不再等 ready
        h = _health(port)
        if h and h.get("ok") and h.get("ready"):
            # 二次验活：防「health 是端口上别的进程答的 + spawn 进程秒退」
            # 竞态（exit-7 毫秒级退出窗口 vs 首次 poll，单测实证）。
            if proc is not None and proc.poll() is not None:
                return None
            return h
        time.sleep(2.0)
    return None


def _log_tail(n=40):
    try:
        with open(LOG_FILE, "rb") as f:
            lines = f.read().decode(errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except OSError:
        return "(无日志)"


# ------------------------------------------------------------------ 对象桥接
def _store():
    from app.main import store  # 延迟导入：插件注册时 main 未必就绪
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


def _pil_to_file(pil, path):
    pil.save(path)
    return path


def _new_work(prefix):
    # 顺手清理上一轮 adopt 删源后留下的空工作目录 / 超过阈值的旧目录
    _clean_old_tmp()
    os.makedirs(TMP_ROOT, exist_ok=True)
    d = os.path.join(TMP_ROOT,
                     f"{prefix}_{int(time.time())}_{random.randint(1000, 9999)}")
    os.makedirs(d, exist_ok=True)
    return d


def _audio_to_wav(item, path):
    """AUDIO 对象 → PCM16 wav（复刻 app/main.py GET /audios 封装）。

    契约：audio 为 (ch, N) f32 张量（upload 端 ffmpeg -ac 2 产出，双声道）；
    单声道兜底复制成双声道（tela H3 音轨是立体声）。纯 numpy 实现
    （torch tensor 走 detach().numpy()），本地单测无需 torch。
    """
    import numpy as np
    t = item["audio"]
    if hasattr(t, "detach"):  # torch.Tensor
        t = t.detach().cpu().float().numpy()
    else:
        t = np.asarray(t, dtype=np.float32)
    t = np.clip(t, -1.0, 1.0)
    sr = int(item.get("sample_rate") or 48000)
    inter = (t * 32767.0).astype(np.int16).T  # (N, ch) 交错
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


def _clean_old_tmp(max_age=None):
    """清理旧工作目录（默认 TMP_MAX_AGE=600s；空目录顺手清）。"""
    if max_age is None:
        max_age = TMP_MAX_AGE
    try:
        now = time.time()
        for name in os.listdir(TMP_ROOT):
            p = os.path.join(TMP_ROOT, name)
            if not os.path.isdir(p):
                continue
            try:
                empty = not os.listdir(p)
                old = now - os.path.getmtime(p) > max_age
            except OSError:
                continue
            if empty or old:
                shutil.rmtree(p, ignore_errors=True)
    except OSError:
        pass


def _ffprobe_fps(path, default=24.0):
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0",
             str(path)], capture_output=True, text=True, timeout=60)
        out = (r.stdout or "").strip().splitlines()
        if out and "/" in out[0]:
            num, _, den = out[0].partition("/")
            den = float(den) if den else 1.0
            if den and float(num):
                return float(num) / den
        if out and float(out[0] or 0):
            return float(out[0])
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return default


def _ffprobe_video_meta(path, default_fps=24.0):
    """(fps, num_frames, width, height)：ffprobe 读视频元数据（失败回落默认）。"""
    fps = _ffprobe_fps(path, default_fps)
    nframes = w = h = 0
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=nb_frames,width,height",
             "-of", "default=nw=1", str(path)],
            capture_output=True, text=True, timeout=60)
        for ln in (r.stdout or "").splitlines():
            if "=" not in ln:
                continue
            k, _, v = ln.partition("=")
            if not v.strip().isdigit():
                continue
            if k == "nb_frames":
                nframes = int(v)
            elif k == "width":
                w = int(v)
            elif k == "height":
                h = int(v)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return fps, nframes, w, h


def _has_audio_stream(path):
    """video 是否有音频流（ffprobe；失败按无音轨处理）。"""
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a",
             "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=30)
        return bool((r.stdout or "").strip())
    except (OSError, subprocess.TimeoutExpired):
        return False


def _video_path(obj):
    """VIDEO 对象（dict{path,fps,num_frames}）→ 本地落盘 path。"""
    p = obj.get("path") if isinstance(obj, dict) else None
    if not p or not os.path.isfile(str(p)):
        raise ValueError(
            "tela: 视频对象无落盘 path——上游须经 load-video/save-video "
            "落盘形态")
    return str(p)


def _image_ref_list(image, image_refs):
    imgs = []
    if image is not None:
        imgs.append(image if not isinstance(image, list) else image[0])
    for rid in [s.strip() for s in str(image_refs or "").split(",")
                if s.strip()]:
        data = _store().get(rid, "IMAGE")["data"]
        imgs.append(data if not isinstance(data, list) else data[0])
    return imgs


def _materialize_images(work, imgs, tmp_files, prefix="ref_img"):
    paths = []
    for i, pil in enumerate(imgs):
        p = _pil_to_file(pil.convert("RGB"),
                         os.path.join(work, f"{prefix}{i}.png"))
        tmp_files.append(p)
        paths.append(p)
    return paths


def _build_refs(work, image, image_refs, guide, audio, tmp_files,
                ref_mp=0.92, ref_size="", ref_window="", prompt_only=0,
                guide_size="", guide_window=""):
    """构造 /v1/* 的 refs 数组（顺序即语义：Pictures → Video → Audio）。

    结构化 ref 对象（0.5.21 serve）：{data,size,window,prompt_only}；
    size 支持 `<float>mp`/`WxH`/`match`/`max`；window 支持 `0`/`0-2`/`0,2`；
    prompt_only=true 表示只作文本/语义参考不进 VAE 外观。
    """
    refs = []
    imgs = _image_ref_list(image, image_refs)
    img_paths = _materialize_images(work, imgs, tmp_files)
    size_str = str(ref_size or "").strip()
    if not size_str and float(ref_mp or 0) > 0:
        size_str = f"{float(ref_mp)}mp"
    win = str(ref_window or "").strip()
    for p in img_paths:
        obj = {"data": p}
        if size_str:
            obj["size"] = size_str
        if win:
            obj["window"] = win
        if int(prompt_only or 0):
            obj["prompt_only"] = True
        refs.append(obj)
    if guide is not None:
        gpath = _video_path(guide)
        gobj = {"data": gpath}
        gs = str(guide_size or "").strip()
        if gs:
            gobj["size"] = gs
        gw = str(guide_window or "").strip()
        if gw:
            gobj["window"] = gw
        refs.append(gobj)
    if audio is not None:
        wav = _audio_to_wav(audio, os.path.join(work, "ref_audio.wav"))
        tmp_files.append(wav)
        refs.append(wav)
    return refs


def _split_extra_options(extra_options):
    out = []
    for kv in [s.strip() for s in str(extra_options or "").split(",")]:
        if "=" in kv:
            out.append(kv)
    return out


def _split_refmods(refmod):
    return [f"refmod={s.strip()}"
            for s in str(refmod or "").split(",") if s.strip()]


# --------------------------------------------------------------- tela v1 API
def _v1_download(url, out_path, timeout=600):
    """GET 二进制内容写到 out_path（/v1/videos/{id}/content、图片 content）。"""
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r, \
                open(out_path, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
    except urllib.error.HTTPError as e:
        raise RuntimeError(_err_text(e.code, e.read().decode(errors="replace")))


def _v1_video_render(port, payload, out_path, job=None, timeout=3600,
                     poll_interval=1.0):
    """POST /v1/videos → 轮询 progress → 下载 mp4 → 删除 job；返回终态 JSON。"""
    base = f"http://127.0.0.1:{int(port)}"
    st, body = _http_call("POST", f"{base}/v1/videos", payload, timeout=120)
    if st not in (200, 202) or not isinstance(body, dict):
        raise RuntimeError(f"tela: POST /v1/videos 失败: "
                           f"{_err_text(st, body)}")
    vid = body.get("id")
    if not vid:
        raise RuntimeError(f"tela: /v1/videos 响应缺 id: {body}")
    deadline = time.time() + max(10, int(timeout))
    last_pct = -1
    final = body
    try:
        while True:
            st, info = _http_call("GET", f"{base}/v1/videos/{vid}",
                                  timeout=60)
            if st != 200 or not isinstance(info, dict):
                raise RuntimeError(f"tela: 查询视频 job {vid} 失败: "
                                   f"{_err_text(st, info)}")
            status = info.get("status")
            pct = int(info.get("progress") or 0)
            if pct != last_pct:
                _progress(job, max(1, min(99, pct)), 100)
                last_pct = pct
            if status == "completed":
                final = info
                break
            if status == "failed":
                err = info.get("error") or {}
                msg = err.get("message") if isinstance(err, dict) else err
                raise RuntimeError(f"tela: 视频 job {vid} 失败: {msg}")
            if time.time() > deadline:
                raise RuntimeError(
                    f"tela: 视频 job {vid} 超时（{timeout}s，"
                    f"最后 status={status} progress={pct}）")
            # 协作式取消：画布取消后立即停止轮询（finally 会 DELETE tela job），
            # 不再让 sidecar 空渲染到超时（旧版取消无效，GPU 仍被占住）。
            _cancel_check()
            time.sleep(max(0.2, float(poll_interval)))
        st, raw = _http_call("GET", f"{base}/v1/videos/{vid}/content",
                             timeout=max(120, int(timeout)), raw=True)
        if st != 200 or not isinstance(raw, (bytes, bytearray)):
            raise RuntimeError(f"tela: 下载视频 {vid} 失败: "
                               f"{_err_text(st, raw)}")
        with open(out_path, "wb") as f:
            f.write(raw)
    finally:
        # 完成/失败/超时都清掉 serve 里的临时 job（content 已拷到本端）
        try:
            _http_call("DELETE", f"{base}/v1/videos/{vid}", timeout=30)
        except OSError:
            pass
    return final


def _v1_image_render(port, payload, out_path, job=None, timeout=1800):
    """POST /v1/images/generations|edits（同步）；返回 (width, height)。"""
    base = f"http://127.0.0.1:{int(port)}"
    endpoint = str(payload.pop("_endpoint", "generations"))
    p = dict(payload)
    p.setdefault("response_format", "url")
    p.setdefault("output_format", "png")
    _progress(job, 1, 2)
    st, body = _http_call("POST", f"{base}/v1/images/{endpoint}", p,
                          timeout=int(timeout))
    if st != 200 or not isinstance(body, dict):
        raise RuntimeError(f"tela: POST /v1/images/{endpoint} 失败: "
                           f"{_err_text(st, body)}")
    data = (body.get("data") or [{}])[0]
    url = data.get("url")
    if url:
        # 返回的 url 是绝对地址（指向本机 sidecar），直接下载
        _v1_download(url, out_path, timeout=300)
    elif data.get("b64_json"):
        import base64
        with open(out_path, "wb") as f:
            f.write(base64.b64decode(data["b64_json"]))
    else:
        raise RuntimeError(f"tela: 图片响应无产物: {body}")
    w = h = 0
    sz = str(body.get("size") or "")
    if "x" in sz:
        try:
            w, h = [int(x) for x in sz.lower().split("x", 1)]
        except ValueError:
            w = h = 0
    return w, h


def _resolve_audio_mode(audio_mode, audio, guide, dub):
    """对齐 tela CLI 语义的音频模式；返回 (mode|"", warn_text|"")。

    - 显式 audio_mode 原样使用（支持 forced:<start>-<end> 部分锁定）
    - 单独 AUDIO 参考 → forced（用输入音轨）
    - 无显式设置：guide 自带音轨 → forced；否则 generate
    - dub 场景（锁视频生成音轨）：留空由引擎默认 generate
    ⚠ 2026-12-12 实证（2355 噪音事件）：tela 的**无条件**音频生成全坏——
      0.4.11~0.5.19 产出 4kHz+ 高频嘶声（平坦度 ~0.65，正常 ~0.25）。有参考
      音轨（guide 自带声音或显式 audio 参考）时条件生成正常（~0.30）。需要
      真生成音频的纯生成场景请走 diffusers H3 栈（minimax-h3-* 节点）。
    """
    am = str(audio_mode or "").strip()
    guide_audio = False
    if guide is not None:
        try:
            guide_audio = _has_audio_stream(_video_path(guide))
        except ValueError:
            guide_audio = False
    if not am:
        if audio is not None:
            am = "forced"
        elif dub is not None:
            am = ""  # dub 默认 generate（由引擎处理）
            if audio is None:
                return am, ("[tela] ⚠ dub 的音频生成无音频参考：tela 无条件"
                            "音频生成存在嘶声噪声风险（见 2355 复盘）；可加 "
                            "audio 参考或 audio_mode=forced:START-END")
        elif guide is not None:
            am = "forced" if guide_audio else "generate"
        else:
            am = "generate"
    warn = ""
    if am == "generate" and audio is None and not guide_audio:
        warn = ("[tela] ⚠ audio=generate 且无任何音频参考：tela 无条件音频"
                "生成长时间存在嘶声噪声（上游引擎限制，0.4.11~0.5.19 全复"
                "现）。建议：audio_mode=forced 给音频参考 / audio_mode=none"
                " 后期配音 / 改用 minimax-h3 节点栈")
    return am, warn


def _out_video_dict(out_path, frames):
    # _delete_source：对象仓库 adopt 拷贝入对象目录后删除本临时文件（tela 治理：
    # 防止 tmp/out.mp4 留到 2h 清理占双份磁盘；object_store 未支持时该键被忽略）。
    return {"path": out_path, "fps": _ffprobe_fps(out_path),
            "num_frames": int(frames or 0), "_delete_source": True}


def _job_dims(job_json, default_frames=0):
    w = int(job_json.get("width") or 0)
    h = int(job_json.get("height") or 0)
    if (not w or not h) and job_json.get("size"):
        try:
            w, h = [int(x) for x in str(job_json["size"]).lower().split("x", 1)]
        except ValueError:
            pass
    frames = int(job_json.get("frames") or default_frames or 0)
    wall_ms = 0.0
    tela = job_json.get("tela")
    if isinstance(tela, dict):
        wall_ms = float(tela.get("wall_ms") or 0.0)
    if not wall_ms:
        wall_ms = float(job_json.get("elapsed_s") or 0.0) * 1000.0
    return frames, w, h, round(wall_ms / 1000.0, 1)


# --------------------------------------------------------------------- 算子
def register(registry):
    registry = _VersionedRegistry(registry, OP_VERSION)

    # ------------------------------------------------------------- tela.load
    @registry.register(
        "tela.load",
        inputs={"checkpoint": "STRING", "quant": "STRING",
                "vram_budget": "STRING", "lora_spec": "STRING", "spark": "INT",
                "extra_flags": "STRING", "port": "INT",
                "load_timeout": "INT"},
        outputs={"server": "STRING"},
        description="启动/复用 tela serve sidecar（sfumato-ai/tela 裸金属 "
                    "C++/CUDA H3 推理引擎）。幂等：pid 存活 + /health ready + "
                    "配置指纹一致 → 复用；否则杀旧起新。checkpoint 是 "
                    "diffusion_models/ 下的文件名（如 minimax-h3-ref2va-int4"
                    ".safetensors，INT4 自包含 11.8GB，sm_86+）或绝对路径；"
                    "quant 逗号分隔（dit=w4a8,vae-video-dec=int8,...）；"
                    "vram_budget auto|6gb|8gb|12gb|16gb；lora_spec 为逗号分隔的 "
                    "--lora 规格串 file:strength[:fold|branch|ref]（由 "
                    "tela-lora 编排节点提供，留空=不挂 LoRA）。"
                    "启动带 --allow-local-paths（/v1/* 本地路径传参）")
    def _op_load(checkpoint="minimax-h3-ref2va-int4.safetensors",
                 quant="dit=w4a8", vram_budget="auto", lora_spec="",
                 spark=1,
                 extra_flags="", port=_DEFAULT_PORT, load_timeout=600):
        t0 = time.time()
        st, reused, h = _ensure_server(
            checkpoint, quant, vram_budget, lora_spec, spark, extra_flags,
            int(port), int(load_timeout))
        # 更新状态中的显存预算声明 + 登记到服务端外部引擎账本
        vram_mb = _parse_vram_budget_mb(vram_budget)
        st = _write_state({**st, "vram_budget": str(vram_budget or ""),
                           "vram_mb_declared": vram_mb})
        _register_ext_engine(int(st["port"]), st=st, vram_mb=vram_mb)
        _clean_old_tmp()
        info = {"port": st["port"], "reused": reused,
                "gpu": h.get("gpu", "?"),
                "version": h.get("version", "?"),
                "vram_free_mb": h.get("vram_free_mb"),
                "vram_total_mb": h.get("vram_total_mb"),
                "checkpoint": st.get("checkpoint", ""),
                "pid": st.get("pid"), "boot_s": round(time.time() - t0, 1)}
        print(f"[tela] load {'复用' if reused else '新起'}: {info}",
              flush=True)
        return {"server": json.dumps(info, ensure_ascii=False)}

    # -------------------------------------------------------------- tela.gen
    @registry.register(
        "tela.gen",
        inputs={"image": "IMAGE", "image_refs": "STRING", "guide": "VIDEO",
                "audio": "AUDIO", "prompt": "STRING", "prompt_neg": "STRING",
                "size": "STRING", "frames": "INT", "seed": "INT",
                "sampler": "STRING", "steps": "INT", "cfg": "FLOAT",
                "shift": "STRING", "audio_mode": "STRING", "ref_mp": "FLOAT",
                "crf": "INT", "window_frames": "INT", "window_overlap": "INT",
                "window_blend": "STRING", "extra_options": "STRING",
                "render_timeout": "INT", "extend_video": "VIDEO",
                "extend_spec": "STRING", "dub_video": "VIDEO",
                "control_video": "VIDEO", "control_image": "IMAGE",
                "controlnet": "STRING", "upscaler": "STRING",
                "latent_upscaler": "STRING", "guidance": "STRING",
                "slg": "STRING", "refmod": "STRING", "ref_size": "STRING",
                "ref_window": "STRING", "prompt_only": "INT",
                "guide_size": "STRING", "guide_window": "STRING"},
        outputs={"video": "VIDEO", "image": "IMAGE", "frames": "INT",
                 "width": "INT", "height": "INT", "seed": "INT",
                 "wall_s": "FLOAT"},
        description="tela 生成（走 v0.5.x /v1/videos 异步 + 进度上报；"
                    "frames=1 走 /v1/images/generations 静图）。refs 顺序即 "
                    "<Picture 1..N>→<Video 1>→<Audio 1>；结构化 ref 支持 "
                    "ref_size（0.92mp/match/max）/ref_window（w0-2）/"
                    "prompt_only。新增：extend_video（无缝续接视频+音频，"
                    "extend_spec 如 '39:at=-22:soft'）、dub_video（无损视频"
                    "配音）、controlnet+control_video/control_image（Fun "
                    "ControlNet-Union v2）、upscaler（链式超分 relayvsr:x2/"
                    "seedvr2-7b）、latent_upscaler（latent 提升 6+2:size=WxH）、"
                    "guidance/slg（undistilled 引导）、refmod（预编码参考，"
                    "逗号分隔 name[:strength[:copies]]）")
    def _op_gen(image=None, image_refs="", guide=None, audio=None,
                prompt="", prompt_neg="", size="0.92mp", frames=0,
                seed=-1, sampler="", steps=0, cfg=1.0, shift="",
                audio_mode="", ref_mp=0.92, crf=16, window_frames=0,
                window_overlap=0, window_blend="", extra_options="",
                render_timeout=3600, extend_video=None, extend_spec="",
                dub_video=None, control_video=None, control_image=None,
                controlnet="", upscaler="", latent_upscaler="",
                guidance="", slg="", refmod="", ref_size="",
                ref_window="", prompt_only=0, guide_size="",
                guide_window=""):
        t0 = time.time()
        job = _current_job()
        _progress(job, 0, 100)
        _touch_engine()
        if int(seed) < 0:
            seed = random.randint(1, 4294967295)
        seed = int(seed)

        work = _new_work("gen")
        tmp_files = []
        try:
            # ---- refs 物化
            refs = _build_refs(
                work, image, image_refs, guide, audio, tmp_files,
                ref_mp=ref_mp, ref_size=ref_size, ref_window=ref_window,
                prompt_only=prompt_only, guide_size=guide_size,
                guide_window=guide_window)
            if not refs:
                print("[tela] 纯生成（无参考输入）", flush=True)

            # ---- options（全部经 key=value 透传给引擎）
            options = []
            if str(shift or "").strip():
                options.append(f"shift={str(shift).strip()}")
            if extend_video is not None:
                epath = _video_path(extend_video)
                suf = str(extend_spec or "").strip()
                if suf and not suf.startswith(":"):
                    suf = ":" + suf
                options.append(f"extend={epath}{suf}")
            if dub_video is not None:
                options.append(f"dub={_video_path(dub_video)}")
            cn = str(controlnet or "").strip()
            ctrl_imgs = _materialize_images(
                work, [control_image] if control_image is not None else [],
                tmp_files, prefix="control_img")
            ctrl_path = None
            if control_video is not None:
                ctrl_path = _video_path(control_video)
            elif ctrl_imgs:
                ctrl_path = ctrl_imgs[0]
            if cn:
                options.append(f"controlnet={cn}")
            if ctrl_path:
                options.append(f"control={ctrl_path}")
            if bool(cn) != bool(ctrl_path):
                raise ValueError(
                    "tela.gen: controlnet 与 control_video/control_image 必须"
                    "同时提供")
            if str(upscaler or "").strip():
                options.append(f"upscaler={str(upscaler).strip()}")
            if str(latent_upscaler or "").strip():
                options.append(
                    f"latent-upscaler={str(latent_upscaler).strip()}")
            if str(guidance or "").strip():
                options.append(f"guidance={str(guidance).strip()}")
            if str(slg or "").strip():
                options.append(f"slg={str(slg).strip()}")
            options += _split_refmods(refmod)
            options += _split_extra_options(extra_options)

            # ---- 音频模式
            is_still = int(frames) == 1
            am, warn = _resolve_audio_mode(audio_mode, audio, guide,
                                           dub_video)
            if warn:
                print(warn, flush=True)

            sz = str(size or "").strip()
            # ---- 公共字段
            payload = {"prompt": str(prompt), "seed": seed}
            if str(prompt_neg or "").strip():
                payload["prompt_neg"] = str(prompt_neg)
            if refs:
                payload["refs"] = refs
            if options:
                payload["options"] = options
            smp = str(sampler or "").strip().lower()
            if smp:
                payload["sampler"] = smp
            if int(steps) > 0:
                payload["steps"] = int(steps)
            if float(cfg) > 0:
                payload["cfg"] = float(cfg)
            if 0 <= int(crf) <= 51:
                payload["crf"] = int(crf)
            if is_still:
                if sz:
                    payload["size"] = sz
                # 静图默认 audio=none；仅显式 audio_mode 才传
                if str(audio_mode or "").strip():
                    payload["audio"] = str(audio_mode).strip()
                out_path = os.path.join(work, "out.png")
                print(f"[tela] 生成静图 → /v1/images/generations refs="
                      f"{len(refs)} size={sz} seed={seed}", flush=True)
                sub = dict(payload)
                sub["_endpoint"] = "generations"
                w, h = _v1_image_render(_port(), sub, out_path, job=job,
                                        timeout=int(render_timeout))
                from PIL import Image
                img = Image.open(out_path).convert("RGB")
                if not w or not h:
                    w, h = img.size
                _progress(job, 2, 2)
                wall_s = round(time.time() - t0, 1)
                print(f"[tela] 静图 ok: {w}x{h} seed={seed} "
                      f"total={wall_s}s", flush=True)
                return {"video": None, "image": img, "frames": 1,
                        "width": int(w), "height": int(h), "seed": seed,
                        "wall_s": wall_s}
            # ---- 视频
            if sz:
                payload["size"] = sz
            if int(frames) > 0:
                payload["frames"] = int(frames)
            if am:
                payload["audio"] = am
            if int(window_frames) > 0:
                payload["window_frames"] = int(window_frames)
            if int(window_overlap) > 0:
                payload["window_overlap"] = int(window_overlap)
            wb = str(window_blend or "").strip().lower()
            if wb:
                payload["window_blend"] = wb
            out_path = os.path.join(work, "out.mp4")
            print(f"[tela] 提交 /v1/videos refs={len(refs)} frames={frames} "
                  f"size={sz or '自动'} seed={seed} sampler={smp or 'lcm'} "
                  f"cfg={cfg} shift={shift or '默认'} "
                  f"options={options or '-'}", flush=True)
            final = _v1_video_render(_port(), payload, out_path, job=job,
                                     timeout=int(render_timeout))
            r_frames, r_w, r_h, wall_s = _job_dims(final)
            _progress(job, 100, 100)
            print(f"[tela] 视频 ok: {r_frames}帧 {r_w}x{r_h} seed={seed} "
                  f"wall={wall_s}s total={time.time()-t0:.1f}s", flush=True)
            return {"video": _out_video_dict(out_path, r_frames),
                    "image": None, "frames": r_frames, "width": r_w,
                    "height": r_h, "seed": seed, "wall_s": wall_s}
        finally:
            for f in tmp_files:
                try:
                    os.unlink(f)
                except OSError:
                    pass
            _clean_old_tmp()

    # ------------------------------------------------------------- tela.edit
    @registry.register(
        "tela.edit",
        inputs={"video": "VIDEO", "image": "IMAGE",
                "mask_video": "VIDEO", "mask_image": "IMAGE",
                "ref_image": "IMAGE", "prompt": "STRING",
                "prompt_neg": "STRING", "denoise": "FLOAT",
                "size": "STRING", "frames": "INT", "seed": "INT",
                "facefix": "INT", "mask_invert": "INT", "mask_grow": "INT",
                "mask_feather": "INT", "diff_diffusion": "STRING",
                "audio_mode": "STRING", "sampler": "STRING", "steps": "INT",
                "cfg": "FLOAT", "shift": "STRING", "refmod": "STRING",
                "ref_mp": "FLOAT", "upscaler": "STRING",
                "extra_options": "STRING", "crf": "INT",
                "render_timeout": "INT"},
        outputs={"video": "VIDEO", "image": "IMAGE", "frames": "INT",
                 "width": "INT", "height": "INT", "seed": "INT",
                 "wall_s": "FLOAT"},
        description="tela 局部重绘 / 修脸（v0.5.21 canvas+mask）：video 或 "
                    "image 底片 + mask_video/mask_image（白=重绘，黑=锁定；"
                    "mask_invert/mask_grow/mask_feather 0..256）→ canvas+mask "
                    "潜空间编辑（denoise 0.55~0.75 保结构 / 0.85~1.0 换内容；"
                    "diff_diffusion auto|on|off）；facefix=1 走内置裁脸放大"
                    "重绘贴回（3~7× 快于整帧，需 canvas+mask，拒绝 keyframes）。"
                    "ref_image 身份参考 / refmod 预编码参考。视频底片默认自动"
                    "保留原音轨（audio_mode 可覆盖）；图片底片走 "
                    "/v1/images/edits 同步接口")
    def _op_edit(video=None, image=None, mask_video=None, mask_image=None,
                 ref_image=None, prompt="", prompt_neg="", denoise=1.0,
                 size="", frames=0, seed=-1, facefix=0, mask_invert=0,
                 mask_grow=0, mask_feather=0, diff_diffusion="",
                 audio_mode="", sampler="", steps=0, cfg=1.0, shift="",
                 refmod="", ref_mp=0.92, upscaler="", extra_options="",
                 crf=16, render_timeout=3600):
        t0 = time.time()
        job = _current_job()
        _progress(job, 0, 100)
        if video is not None and image is not None:
            raise ValueError("tela.edit: video 与 image 只能二选一")
        if mask_video is not None and mask_image is not None:
            raise ValueError("tela.edit: mask_video 与 mask_image 只能二选一")
        if video is None and image is None:
            raise ValueError("tela.edit: 必须提供 video 或 image 底片")
        # 空底片/遮罩用 None 判断（服务端未传 optional 输入时默认 None）
        has_mask = mask_video is not None or mask_image is not None
        if int(facefix) and not has_mask:
            raise ValueError("tela.edit: facefix=1 需要 mask_video/mask_image")
        if int(seed) < 0:
            seed = random.randint(1, 4294967295)
        seed = int(seed)

        _touch_engine()
        work = _new_work("edit")
        tmp_files = []
        try:
            # ---- 底片与遮罩物化
            vpath = _video_path(video) if video is not None else None
            ipaths = _materialize_images(
                work, [image] if image is not None else [], tmp_files,
                prefix="canvas")
            ipath = ipaths[0] if ipaths else None
            mpaths = []
            if mask_video is not None:
                mpaths = [_video_path(mask_video)]
            elif mask_image is not None:
                mpaths = _materialize_images(work, [mask_image], tmp_files,
                                             prefix="mask")
            mask_path = mpaths[0] if mpaths else None
            # 遮罩对象是 PIL 时转 RGB png（tela 读 RGB 亮度，忽略 alpha）

            # ---- 复用的 refs / options
            ref_imgs = _image_ref_list(ref_image, "")
            ref_imgs = [x for x in ref_imgs if x is not None]
            rpaths = _materialize_images(work, ref_imgs, tmp_files,
                                         prefix="ref_img")
            rrefs = []
            for p in rpaths:
                robj = {"data": p}
                if float(ref_mp or 0) > 0:
                    robj["size"] = f"{float(ref_mp)}mp"
                rrefs.append(robj)
            opts = []
            if str(shift or "").strip():
                opts.append(f"shift={str(shift).strip()}")
            if 0 < float(denoise) < 1.0:
                opts.append(f"denoise={float(denoise)}")
            if int(facefix):
                opts.append("facefix=on")
            dd = str(diff_diffusion or "").strip()
            if dd:
                opts.append(f"diff-diffusion={dd}")
            if str(upscaler or "").strip():
                opts.append(f"upscaler={str(upscaler).strip()}")
            opts += _split_refmods(refmod)
            opts += _split_extra_options(extra_options)

            sz = str(size or "").strip()
            am = str(audio_mode or "").strip()

            if vpath is not None:
                # ---------------- 视频底片 → /v1/videos
                payload = {"prompt": str(prompt), "seed": seed}
                if str(prompt_neg or "").strip():
                    payload["prompt_neg"] = str(prompt_neg)
                if sz:
                    payload["size"] = sz
                if int(frames) > 0:
                    payload["frames"] = int(frames)
                smp = str(sampler or "").strip().lower()
                if smp:
                    payload["sampler"] = smp
                if int(steps) > 0:
                    payload["steps"] = int(steps)
                if float(cfg) > 0:
                    payload["cfg"] = float(cfg)
                if 0 <= int(crf) <= 51:
                    payload["crf"] = int(crf)
                if rrefs:
                    payload["refs"] = rrefs
                # 视频底片必须显式 canvas=；遮罩走顶层 mask（引擎组 edit_mask）
                vopts = [f"canvas={vpath}"] + opts
                payload["options"] = vopts
                if mask_path:
                    payload["mask"] = mask_path
                    if int(mask_invert):
                        payload["mask_invert"] = True
                    if int(mask_grow) > 0:
                        payload["mask_grow"] = int(mask_grow)
                    if int(mask_feather) > 0:
                        payload["mask_feather"] = int(mask_feather)
                if am:
                    payload["audio"] = am
                out_path = os.path.join(work, "out.mp4")
                print(f"[tela] 编辑视频 → /v1/videos canvas={'视频' if vpath else '图'}"
                      f" mask={'有' if mask_path else '无'} "
                      f"denoise={denoise} facefix={facefix} seed={seed} "
                      f"options={vopts}", flush=True)
                final = _v1_video_render(_port(), payload, out_path,
                                         job=job,
                                         timeout=int(render_timeout))
                r_frames, r_w, r_h, wall_s = _job_dims(final)
                _progress(job, 100, 100)
                print(f"[tela] 编辑视频 ok: {r_frames}帧 {r_w}x{r_h} "
                      f"seed={seed} wall={wall_s}s "
                      f"total={time.time()-t0:.1f}s", flush=True)
                return {"video": _out_video_dict(out_path, r_frames),
                        "image": None, "frames": r_frames, "width": r_w,
                        "height": r_h, "seed": seed, "wall_s": wall_s}

            # ---------------- 图片底片 → /v1/images/edits（同步）
            payload = {"_endpoint": "edits", "prompt": str(prompt),
                       "seed": seed, "image": ipath}
            if str(prompt_neg or "").strip():
                payload["prompt_neg"] = str(prompt_neg)
            if sz:
                payload["size"] = sz
            smp = str(sampler or "").strip().lower()
            if smp:
                payload["sampler"] = smp
            if int(steps) > 0:
                payload["steps"] = int(steps)
            if float(cfg) > 0:
                payload["cfg"] = float(cfg)
            if rrefs:
                payload["refs"] = rrefs
            if opts:
                payload["options"] = opts
            if mask_path:
                payload["mask"] = mask_path
                if int(mask_invert):
                    payload["mask_invert"] = True
                if int(mask_grow) > 0:
                    payload["mask_grow"] = int(mask_grow)
                if int(mask_feather) > 0:
                    payload["mask_feather"] = int(mask_feather)
            if am:
                payload["audio"] = am
            out_path = os.path.join(work, "out.png")
            print(f"[tela] 编辑图片 → /v1/images/edits mask="
                  f"{'有' if mask_path else '无'} denoise={denoise} "
                  f"facefix={facefix} seed={seed} options={opts}", flush=True)
            w, h = _v1_image_render(_port(), payload, out_path, job=job,
                                    timeout=int(render_timeout))
            from PIL import Image
            img = Image.open(out_path).convert("RGB")
            if not w or not h:
                w, h = img.size
            _progress(job, 2, 2)
            wall_s = round(time.time() - t0, 1)
            print(f"[tela] 编辑图片 ok: {w}x{h} seed={seed} "
                  f"total={wall_s}s", flush=True)
            return {"video": None, "image": img, "frames": 1,
                    "width": int(w), "height": int(h), "seed": seed,
                    "wall_s": wall_s}
        finally:
            for f in tmp_files:
                try:
                    os.unlink(f)
                except OSError:
                    pass
            _clean_old_tmp()

    # ------------------------------------------------------------ tela.refmod
    @registry.register(
        "tela.refmod",
        inputs={"image": "IMAGE", "image_refs": "STRING",
                "video": "VIDEO", "audio": "AUDIO", "mask_image": "IMAGE",
                "name": "STRING", "concept": "STRING",
                "description": "STRING", "retention": "STRING",
                "dtype": "STRING", "frames": "INT", "max_seconds": "FLOAT",
                "size": "STRING", "ref_mp": "FLOAT"},
        outputs={"refmod": "STRING", "path": "STRING"},
        description="tela refmod 子命令：把参考图/视频/音频经 Video/Audio VAE "
                    "预编码成可复用 latent 模块 $TELA_MODELS/refmods/"
                    "<name>.safetensors（v4 单项 / v5 bundle，兼容 "
                    "ComfyUI-MiniMaxH3Mod），后续 tela-gen 的 refmod 参数按 "
                    "name[:strength[:copies]] 引用，跨 render 0ms VAE ref-编码。"
                    "仅加载 VAE（<4GB 显存，不加载 DiT）；与 serve 同卡运行"
                    "显存紧张时可先 tela-free")
    def _op_refmod(image=None, image_refs="", video=None, audio=None,
                   mask_image=None, name="", concept="", description="",
                   retention="", dtype="bf16", frames=0, max_seconds=30.0,
                   size="", ref_mp=1.0):
        t0 = time.time()
        job = _current_job()
        _progress(job, 0, 2)
        _touch_engine()
        name = str(name or "").strip()
        if not _REFMOD_NAME_RE.match(name) or name in (".", ".."):
            raise ValueError(
                "tela.refmod: name 必须是 [A-Za-z0-9_.-]{1,80} 的纯名字"
                "（写入 $TELA_MODELS/refmods/<name>.safetensors，禁止路径）")
        if not os.path.exists(TELA_BIN):
            raise FileNotFoundError(
                f"tela.refmod: 未找到 tela 二进制 {TELA_BIN}")
        if image is None and not str(image_refs or "").strip() and \
                video is None and audio is None:
            raise ValueError(
                "tela.refmod: 至少需要一个参考（image/image_refs/video/audio）")
        work = _new_work("refmod")
        tmp_files = []
        try:
            cmd = [TELA_BIN, "refmod"]
            imgs = _image_ref_list(image, image_refs)
            for p in _materialize_images(work, imgs, tmp_files,
                                         prefix="ref_img"):
                suf = f":{float(ref_mp)}mp" if float(ref_mp or 0) > 0 else ""
                cmd += ["--ref", f"{p}{suf}"]
            if video is not None:
                vp = _video_path(video)
                suf = f":{float(ref_mp)}mp" if float(ref_mp or 0) > 0 else ""
                cmd += ["--ref", f"{vp}{suf}"]
            if audio is not None:
                wav = _audio_to_wav(audio,
                                    os.path.join(work, "ref_audio.wav"))
                tmp_files.append(wav)
                cmd += ["--ref", wav]
            if mask_image is not None:
                mp = _materialize_images(work, [mask_image], tmp_files,
                                         prefix="mask")[0]
                cmd += ["--mask", mp]
            if str(concept or "").strip():
                cmd += ["--concept", str(concept).strip()]
            if str(description or "").strip():
                cmd += ["--description", str(description).strip()]
            if str(retention or "").strip():
                cmd += ["--retention", str(retention).strip()]
            dt = str(dtype or "").strip().lower()
            if dt:
                cmd += ["--dtype", dt]
            if int(frames) > 0:
                cmd += ["--frames", str(int(frames))]
            if float(max_seconds or 0) > 0:
                cmd += ["--max-seconds", str(float(max_seconds))]
            if str(size or "").strip():
                cmd += ["--size", str(size).strip()]
            cmd += ["-o", name]
            env = dict(os.environ)
            env["TELA_MODELS"] = TELA_MODELS
            print(f"[tela] refmod 构建: {' '.join(cmd)}", flush=True)
            rc, out = _run_cmd_cancellable(cmd, 900, env)
            out = (out or "").strip()
            if out:
                print("[tela.refmod] " + "\n".join(out.splitlines()[-12:]),
                      flush=True)
            if rc != 0:
                raise RuntimeError(
                    f"tela.refmod: 子命令失败 rc={rc}: {out[-600:]}")
            path = os.path.join(TELA_MODELS, "refmods",
                                f"{name}.safetensors")
            m = re.search(r"saved\s+(\S+\.safetensors)", out)
            if m and os.path.isfile(m.group(1)):
                path = m.group(1)
            if not os.path.isfile(path):
                raise RuntimeError(
                    f"tela.refmod: 未找到产物 {path}（输出: {out[-400:]}）")
            _progress(job, 2, 2)
            print(f"[tela] refmod ok: {name} -> {path} "
                  f"({os.path.getsize(path)} bytes) "
                  f"total={time.time()-t0:.1f}s", flush=True)
            return {"refmod": name, "path": path}
        finally:
            for f in tmp_files:
                try:
                    os.unlink(f)
                except OSError:
                    pass

    # ----------------------------------------------------------- tela.upscale
    @registry.register(
        "tela.upscale",
        inputs={"video": "VIDEO", "image": "IMAGE", "upscaler": "STRING",
                "crf": "INT", "extra_options": "STRING",
                "render_timeout": "INT"},
        outputs={"video": "VIDEO", "image": "IMAGE", "frames": "INT",
                 "width": "INT", "height": "INT", "wall_s": "FLOAT"},
        description="tela standalone 超分（CLI 子进程 `tela render -i <in> "
                    "--upscaler <spec> -o <out>`，独立进程不受 serve 的启动 "
                    "LoRA/量化选项污染）：upscaler 规格如 relayvsr[:x2]"
                    "[:detail=0.85][:interval=15] / relayvsr:x4 / seedvr2[:x2] "
                    "/ seedvr2-7b[:x2][:quant=bf16]（需 $TELA_MODELS/"
                    "upscale_models 权重）。video 或 image 二选一；保留原 "
                    "FPS 与音轨（视频）。⚠ 与 H3 sidecar 同卡时先 tela-free "
                    "腾显存（HTTP standalone upscaler 会被 serve 启动 LoRA "
                    "顶出 `--lora is not supported`，故走 CLI）")
    def _op_upscale(video=None, image=None, upscaler="relayvsr:x2",
                    crf=16, extra_options="", render_timeout=1800):
        t0 = time.time()
        job = _current_job()
        _progress(job, 0, 2)
        if video is not None and image is not None:
            raise ValueError("tela.upscale: video 与 image 只能二选一")
        if video is None and image is None:
            raise ValueError("tela.upscale: 必须提供 video 或 image")
        spec = str(upscaler or "").strip()
        if not spec:
            raise ValueError("tela.upscale: upscaler 规格不能为空")
        if not os.path.exists(TELA_BIN):
            raise FileNotFoundError(f"tela.upscale: 未找到 tela 二进制 {TELA_BIN}")
        _touch_engine()
        work = _new_work("upscale")
        tmp_files = []
        try:
            cmd = [TELA_BIN, "render"]
            if video is not None:
                vpath = _video_path(video)
                out_path = os.path.join(work, "out.mp4")
                cmd += ["-i", vpath, "--upscaler", spec, "-o", out_path]
                if 0 <= int(crf) <= 51:
                    cmd += ["--crf", str(int(crf))]
                kind = "video"
            else:
                ipaths = _materialize_images(work, [image], tmp_files,
                                             prefix="in")
                out_path = os.path.join(work, "out.png")
                cmd += ["-i", ipaths[0], "--upscaler", spec, "-o", out_path]
                kind = "image"
            for kv in _split_extra_options(extra_options):
                cmd.append("--" + kv)
            env = dict(os.environ)
            env["TELA_MODELS"] = TELA_MODELS
            _progress(job, 1, 2)
            print(f"[tela] 超分{kind} → CLI: {' '.join(cmd)}", flush=True)
            rc, out = _run_cmd_cancellable(
                cmd, max(30, int(render_timeout)), env)
            out = (out or "").strip()
            if out:
                print("[tela.upscale] " + "\n".join(out.splitlines()[-8:]),
                      flush=True)
            if rc != 0 or not os.path.isfile(out_path):
                raise RuntimeError(
                    f"tela.upscale: 子命令失败 rc={rc}: {out[-600:]}")
            wall_s = round(time.time() - t0, 1)
            _progress(job, 2, 2)
            if kind == "video":
                fps, nframes, w, h = _ffprobe_video_meta(out_path)
                print(f"[tela] 超分视频 ok: {nframes}帧 {w}x{h} fps={fps} "
                      f"total={wall_s}s", flush=True)
                return {"video": {"path": out_path, "fps": fps,
                                  "num_frames": nframes,
                                  "_delete_source": True},
                        "image": None, "frames": nframes, "width": w,
                        "height": h, "wall_s": wall_s}
            from PIL import Image
            img = Image.open(out_path).convert("RGB")
            w, h = img.size
            print(f"[tela] 超分图片 ok: {w}x{h} total={wall_s}s",
                  flush=True)
            return {"video": None, "image": img, "frames": 1,
                    "width": int(w), "height": int(h), "wall_s": wall_s}
        finally:
            for f in tmp_files:
                try:
                    os.unlink(f)
                except OSError:
                    pass
            _clean_old_tmp()

    # ------------------------------------------------------------- tela.free
    @registry.register(
        "tela.free",
        inputs={"port": "INT"},
        outputs={"freed": "STRING"},
        description="tela serve POST /free：回收 DiT/codec 显存"
                    "（~12.7GiB，/health 可查；下次 render 自动恢复 ~473ms）"
                    "——流水线里 H3/Wan 组件与 tela 切换时插此节点")
    def _op_free(port=0):
        # port=0（默认）= 释放全部已知实例（通常只有一个）；指定端口只释放该实例
        req_port = int(port or 0)
        ports = _all_state_ports() if req_port == 0 else [req_port]
        if not ports:
            ports = [_DEFAULT_PORT]
        results = []
        ok_all = True
        for p in ports:
            st = _read_state(p)
            pp = int(st.get("port") or p)
            resp = _http_json(f"http://127.0.0.1:{pp}/free", {}, timeout=120)
            ok = bool(resp and resp.get("ok"))
            if not ok:
                ok_all = False
            else:
                _register_ext_engine(pp, vram_mb=0)
            results.append({"port": pp, "ok": ok, "response": resp})
            print(f"[tela] free port={pp}: {resp}", flush=True)
        if len(results) == 1:
            r0 = results[0]
            if not r0["ok"]:
                raise RuntimeError(
                    f"tela.free: /free 失败（port={r0['port']}）: "
                    f"{r0['response']}")
            return {"freed": json.dumps(r0["response"], ensure_ascii=False)}
        if not ok_all:
            bad = [r["port"] for r in results if not r["ok"]]
            raise RuntimeError(
                f"tela.free: 部分实例 /free 失败 ports={bad}: {results}")
        return {"freed": json.dumps({"ok": True, "results": results},
                                    ensure_ascii=False)}

    # ------------------------------------------------------------- tela.stop
    @registry.register(
        "tela.stop",
        inputs={"port": "INT"},
        outputs={"stopped": "STRING"},
        description="停止 tela serve sidecar 进程并清理状态/外部引擎登记"
                    "（port=0 默认停全部已知实例；与 /free 不同：/free 只回收"
                    "显存但保留进程，stop 直接 SIGTERM→SIGKILL 退出并清 state，"
                    "用于模型切换/清理孤儿/释放系统内存）")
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
            print(f"[tela] stop port={p} pid={pid} killed={killed}",
                  flush=True)
        return {"stopped": json.dumps({"stopped": stopped},
                                      ensure_ascii=False)}


# 当前 serve 端口（state 文件缺失时回落默认端口；多实例取 last_port）
def _port(port=None):
    if port:
        return int(port)
    st = _read_state()
    return int(st.get("port") or _DEFAULT_PORT)

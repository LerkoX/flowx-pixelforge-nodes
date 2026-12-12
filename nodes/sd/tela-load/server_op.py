"""tela 族：sfumato-ai/tela（裸金属 C++20/CUDA H3 推理引擎）sidecar 集成。

算子：
- tela.load(checkpoint, quant, vram_budget, lora, spark, extra_flags, port,
  load_timeout) → server（STRING）：幂等 spawn/复用 `tela serve` 常驻子进程
- tela.gen(image, guide, audio, prompt, ... 采样/尺寸/窗口参数)
  → video（VIDEO）/ image（IMAGE）+ frames/width/height/seed/wall_s
- tela.free() → freed（STRING）：POST /free 释放 DiT/codec 显存

背景（2026-12-05 调研，源码 ~/.flowx-probe/tela-src，v0.4.11；
2026-12-12 服务端二进制升级 v0.5.19，spawn 带 --allow-legacy-render）：
tela 是零 Python 单二进制引擎，`tela serve` 常驻 HTTP/JSON（127.0.0.1:8765），
权重 + Qwen3-VL KV 前缀缓存跨请求常驻，POST /free 秒级回收 ~12.7GiB。
相对我们 diffusers 栈：INT4/W4A8 预校准权重 11.8GB（HF sfumato-ai/MiniMax-H3-INT4，
sm_86+ 通用）、加载 ~1.4s、4090 上比 ComfyUI 快 2.4~3.2×、6GB 档显存可跑。
License：Sfumato Source-Available Community License（个人/非商业/营收
<$1M 免费； Redistribution 须保留 LICENSE）。

架构（sidecar）：算子跑在推理服务进程内，tela serve 是**独立子进程**
（start_new_session，不随 uvicorn 重启而死）：
  状态文件 {TELA_STATE_DIR}/tela-serve.json 记 {pid,port,fingerprint}；
  复用条件 = pid 存活 + GET /health ready + 配置指纹一致；否则杀旧起新。

服务契约（native/apps/h3/serve.h 实证）：
- GET  /health → {ok,ready,abi_version,gpu,vram_free_mb,vram_total_mb}
- POST /render → 请求 {refs:[path[:WxH|:Xmp]], prompt*, prompt_neg, out*,
  cfg, sampler(lcm|euler|piflow), steps, seed(-1=随机), size, width, height,
  frames, audio(forced|generate|none|路径), crf, pix_fmt, window_frames,
  window_overlap, window_blend, options:["key=value",...]（CLI 透传，如
  shift=12/3）} → 响应 {ok,out,wall_ms,dit_ms,frames,width,height,seed,
  audio_samples,audio_rate,...}（**同步**，长渲染靠 socket 超时兜底）
- POST /free → {ok,vram_free_mb,vram_total_mb}

权重布局（--models 目录，与 ComfyUI 同构）：
  diffusion_models/  INT4 DiT（自包含：minimax-h3-ref2va|fl2va|image-int4.safetensors）
  text_encoders/     qwen3vl_32b_minimax_h3_int8_convrot.safetensors（与现栈同源）
  vae/               minimax_h3_video_vae_int8_convrot + audio_vae_fp32
  loras/             turbo/DMD 等

对象桥接：tela 只认本地文件路径——IMAGE 对象（PIL）物化为临时 png；
VIDEO 对象用落盘 path 直通；AUDIO 对象（tensor (2,N) f32）写 PCM16 wav
（复刻 app/main.py GET /audios 的手工 RIFF 封装）。产出 mp4 走对象仓库
「预编码直通」（{"path",...} → _adopt_video_file 拷贝入库，不重编码）。
"""
import json
import os
import shlex
import subprocess
import time
import urllib.request

# --- F1 族版本化（dev-plan §47）：算子身份 = 实现内容 ------------------------
OP_VERSION = "a87442929c10"
OP_FAMILY = "tela"  # 必须等于本文件 stem（gate J 校验）

class _VersionedRegistry:
    def __init__(self, inner, version):
        self._inner = inner
        self._version = version

    def register(self, name, inputs, outputs, description=""):
        return self._inner.register(f"{name}@{self._version}", inputs, outputs,
                                    description)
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


# ---------------------------------------------------------------- 状态与进程
def _read_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _write_state(st):
    os.makedirs(os.path.dirname(STATE_FILE) or ".", exist_ok=True)
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f)
    os.replace(tmp, STATE_FILE)


def _pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (TypeError, ValueError, OSError):
        return False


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


def _health(port):
    return _http_json(f"http://127.0.0.1:{port}/health", timeout=10)


def _fingerprint(checkpoint, quant, vram_budget, lora, spark, extra_flags,
                 port):
    raw = json.dumps([checkpoint, quant, vram_budget, lora, spark,
                      extra_flags, port], sort_keys=True)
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


def _serve_cmd(checkpoint, quant, vram_budget, lora, spark, extra_flags,
               port):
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
    for spec in [s.strip() for s in str(lora or "").split(",") if s.strip()]:
        cmd += ["--lora", spec]
    vb = str(vram_budget or "auto").strip()
    if vb and vb != "auto":
        cmd += ["--vram-budget", vb]
    cmd += ["--spark", "on" if int(spark) else "off"]
    # tela ≥0.5.x 默认禁用 legacy POST /render（推 OpenAI 风 /v1/videos 异步
    # API）；本族节点仍走 legacy 契约，spawn 时必须显式开回（0.4.x 不认识
    # 该旗标，但服务端二进制已统一升到 0.5.19，见族头注释）。
    cmd += ["--allow-legacy-render"]
    if str(extra_flags or "").strip():
        cmd += shlex.split(str(extra_flags))
    return cmd


def _ensure_server(checkpoint, quant, vram_budget, lora, spark, extra_flags,
                   port, load_timeout):
    """幂等：健康且指纹一致 → 复用；否则杀旧 + spawn + 轮询 ready。"""
    fp = _fingerprint(checkpoint, quant, vram_budget, lora, spark,
                      extra_flags, port)
    st = _read_state()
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
        # 的 /render 请求当成自己的。明确报错让用户换 port/清理。
        raise RuntimeError(
            f"tela.load: 端口 {port} 已被其它进程占用（state pid="
            f"{st.get('pid')} 已死但 /health 有 ready 响应）——"
            "换 port 参数或清理占用进程")
    os.makedirs(os.path.dirname(LOG_FILE) or ".", exist_ok=True)
    log = open(LOG_FILE, "ab", buffering=0)
    log.write(f"\n===== tela serve spawn {time.strftime('%F %T')} "
              f"fp={fp} =====\n".encode())
    cmd = _serve_cmd(checkpoint, quant, vram_budget, lora, spark,
                     extra_flags, port)
    env = dict(os.environ)
    env["TELA_MODELS"] = TELA_MODELS
    env.setdefault("TELA_OUTPUT_DIR", TMP_ROOT)
    proc = subprocess.Popen(
        cmd, stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True, cwd=os.path.dirname(TELA_BIN) or None,
        env=env)
    st = {"pid": proc.pid, "port": int(port), "fingerprint": fp,
          "started": time.time(), "checkpoint": str(checkpoint or "")}
    _write_state(st)
    h = _await_ready(int(port), int(load_timeout), proc=proc)
    if h is None:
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
            # 竞态（exit-7 毫秒级退出窗口 vs 首次 poll，单测实证）。窗口
            # 极小，二次 poll 关闭它。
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


def _pil_to_file(pil, path):
    pil.save(path)
    return path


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


def _clean_old_tmp(max_age=7200):
    """清理 2 小时前的旧 gen 工作目录（out 文件入库是拷贝语义，可删）。"""
    try:
        now = time.time()
        for name in os.listdir(TMP_ROOT):
            p = os.path.join(TMP_ROOT, name)
            if os.path.isdir(p) and now - os.path.getmtime(p) > max_age:
                import shutil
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


# --------------------------------------------------------------------- 算子
def register(registry):
    registry = _VersionedRegistry(registry, OP_VERSION)

    # ------------------------------------------------------------- tela.load
    @registry.register(
        "tela.load",
        inputs={"checkpoint": "STRING", "quant": "STRING",
                "vram_budget": "STRING", "lora": "STRING", "spark": "INT",
                "extra_flags": "STRING", "port": "INT",
                "load_timeout": "INT"},
        outputs={"server": "STRING"},
        description="启动/复用 tela serve sidecar（sfumato-ai/tela 裸金属 "
                    "C++/CUDA H3 推理引擎）。幂等：pid 存活 + /health ready + "
                    "配置指纹一致 → 复用；否则杀旧起新。checkpoint 是 "
                    "diffusion_models/ 下的文件名（如 minimax-h3-ref2va-int4"
                    ".safetensors，INT4 自包含 11.8GB，sm_86+）或绝对路径；"
                    "quant 逗号分隔（dit=w4a8,vae-video-dec=int8,...）；"
                    "lora 逗号分隔 file:strength[:fold|branch|ref]；"
                    "vram_budget auto|6gb|8gb|12gb|16gb")
    def _op_load(checkpoint="minimax-h3-ref2va-int4.safetensors",
                 quant="dit=w4a8", vram_budget="auto", lora="", spark=1,
                 extra_flags="", port=_DEFAULT_PORT, load_timeout=600):
        t0 = time.time()
        st, reused, h = _ensure_server(
            checkpoint, quant, vram_budget, lora, spark, extra_flags,
            int(port), int(load_timeout))
        info = {"port": st["port"], "reused": reused,
                "gpu": h.get("gpu", "?"),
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
                "render_timeout": "INT"},
        outputs={"video": "VIDEO", "image": "IMAGE", "frames": "INT",
                 "width": "INT", "height": "INT", "seed": "INT",
                 "wall_s": "FLOAT"},
        description="tela render：refs（image 接线在前 + image_refs 对象 id "
                    "逗号补充，顺序即 <Picture 1..N>；guide=<Video 1> 驱动视频；"
                    "audio=<Audio 1>）→ POST /render → mp4/png 入库。"
                    "frames=0 自动（图像→1 帧静图 / guide→跟随长度）；"
                    "seed=-1 随机；sampler 空=lcm 默认；shift 经 options "
                    "透传（如 12/3）；window_* 长视频窗口化；audio_mode "
                    "forced|generate|none（空=跟随 guide）")
    def _op_gen(image=None, image_refs="", guide=None, audio=None,
                prompt="", prompt_neg="", size="0.92mp", frames=0,
                seed=-1, sampler="", steps=0, cfg=1.0, shift="",
                audio_mode="", ref_mp=0.92, crf=16, window_frames=0,
                window_overlap=0, window_blend="", extra_options="",
                render_timeout=3600):
        t0 = time.time()
        job = None
        try:
            from app import execution
            job = execution.current()
        except Exception:
            job = None
        if job is not None:
            job.set_progress(0, 3)

        st = _read_state()
        port = int(st.get("port") or _DEFAULT_PORT)
        h = _health(port)
        if not (h and h.get("ok") and h.get("ready")):
            raise RuntimeError(
                "tela.gen: serve 未就绪——先在流水线里跑 tela.load"
                f"（/health={h}）")
        if not str(prompt or "").strip():
            raise ValueError("tela.gen: prompt 不能为空")

        _clean_old_tmp()
        os.makedirs(TMP_ROOT, exist_ok=True)
        work = os.path.join(TMP_ROOT, f"gen_{int(time.time()*1000)}")
        os.makedirs(work, exist_ok=True)

        # ---- refs 物化（顺序即语义：<Picture 1..N> → <Video 1> → <Audio 1>）
        refs = []
        tmp_files = []  # 用完即删的物化件（out 除外——入库是拷贝语义）
        imgs = []
        if image is not None:
            imgs.append(image if not isinstance(image, list) else image[0])
        for i, rid in enumerate(
                [s.strip() for s in str(image_refs or "").split(",")
                 if s.strip()]):
            data = _store().get(rid, "IMAGE")["data"]
            imgs.append(data if not isinstance(data, list) else data[0])
        for i, pil in enumerate(imgs):
            p = _pil_to_file(pil.convert("RGB"),
                             os.path.join(work, f"ref_img{i}.png"))
            tmp_files.append(p)
            refs.append(f"{p}:{float(ref_mp)}mp" if float(ref_mp) > 0
                        else p)
        if guide is not None:
            g = guide if not isinstance(guide, dict) else guide
            gpath = (g.get("path") if isinstance(g, dict) else None)
            if not gpath or not os.path.isfile(gpath):
                raise ValueError(
                    "tela.gen: guide 视频对象无落盘 path——"
                    "上游须经 load-video/save-video 落盘形态")
            refs.append(str(gpath))
        wav = None
        if audio is not None:
            wav = _audio_to_wav(audio, os.path.join(work, "ref_audio.wav"))
            tmp_files.append(wav)
            refs.append(wav)
        if not refs:
            # 纯 T2V 是 tela 原生支持路径（无 refs 时用 size/frames 显式给
            # 画布，缺省走 preset 默认）；合法性由 tela /render 自校验。
            print("[tela] 纯 T2V（无参考输入）", flush=True)

        # ---- 请求构造（契约：serve.h parse_render_json）
        out_ext = ".png" if int(frames) == 1 else ".mp4"
        out_path = os.path.join(work, f"out{out_ext}")
        payload = {"refs": refs, "prompt": str(prompt), "out": out_path,
                   "seed": int(seed)}
        if str(prompt_neg or "").strip():
            payload["prompt_neg"] = str(prompt_neg)
        if float(cfg) > 0:
            payload["cfg"] = float(cfg)
        sz = str(size or "").strip()
        if sz:
            payload["size"] = sz
        if int(frames) > 0:
            payload["frames"] = int(frames)
        smp = str(sampler or "").strip().lower()
        if smp:
            payload["sampler"] = smp
        if int(steps) > 0:
            payload["steps"] = int(steps)
        am = str(audio_mode or "").strip()
        if not am:
            # 对齐 tela CLI 语义「forced with guide, else generate」：
            # 有音频参考 → forced（用输入音轨）；无参考 → generate（H3 联合
            # 生成 32kHz 音轨，T2V 静片问题 2026-12-09 首跑实证）
            am = "forced" if audio is not None else "generate"
        if am == "generate" and audio is None and guide is None:
            # ⚠ 2026-12-12 实证矩阵（2355 噪音事件）：tela 的**无条件**音频
            # 生成全坏——0.4.11/0.5.19 × int4/int8 × lcm/euler 6~28 步 ×
            # spark 开关 × ref2va/fl2va 全部产出 4kHz+ 高频嘶声（平坦度
            # ~0.65，正常 ~0.25），官方 showcase 的无参考音频同样近静音
            # （rms 0.0027）= 上游从未真正支持。有参考音轨（guide 带声音或
            # 显式 audio 参考）时条件生成正常（平坦度 ~0.30）。需要真生成
            # 音频的纯生成场景请走 diffusers H3 栈（minimax-h3-* 节点，无条
            # 件音频已验证正常）。
            print("[tela] ⚠ audio=generate 且无任何音频参考：tela 无条件"
                  "音频生成会产出嘶声噪声（上游引擎限制，0.4.11~0.5.19 全复"
                  "现）。建议：audio_mode=forced 给音频参考 / audio_mode=none"
                  " 后期配音 / 改用 minimax-h3 节点栈", flush=True)
        if am:
            payload["audio"] = am
        if 0 <= int(crf) <= 51:
            payload["crf"] = int(crf)
        if int(window_frames) > 0:
            payload["window_frames"] = int(window_frames)
        if int(window_overlap) > 0:
            payload["window_overlap"] = int(window_overlap)
        wb = str(window_blend or "").strip().lower()
        if wb:
            payload["window_blend"] = wb
        options = []
        if str(shift or "").strip():
            options.append(f"shift={str(shift).strip()}")
        for kv in [s.strip() for s in str(extra_options or "").split(",")
                   if "=" in s]:
            options.append(kv)
        if options:
            payload["options"] = options
        print(f"[tela] render → :{port} refs={len(refs)} frames={frames} "
              f"size={sz} seed={seed} sampler={smp or 'lcm'} "
              f"cfg={cfg} shift={shift or '默认'}", flush=True)
        if job is not None:
            job.set_progress(1, 3)
        resp = _http_json(f"http://127.0.0.1:{port}/render", payload,
                          timeout=int(render_timeout))
        if not resp or not resp.get("ok"):
            raise RuntimeError(
                "tela.gen: /render 失败: "
                f"{json.dumps(resp, ensure_ascii=False)[:400]}\n"
                f"{_log_tail(20)}")

        # ---- 产物入库（out 是拷贝语义入库，随后可清 tmp）
        r_frames = int(resp.get("frames") or 1)
        r_w = int(resp.get("width") or 0)
        r_h = int(resp.get("height") or 0)
        r_seed = int(resp.get("seed") if resp.get("seed") is not None
                     else seed)
        wall_s = round(float(resp.get("wall_ms") or 0) / 1000.0, 1)
        # outputs 契约：算子必须返回全部声明的 output（缺了服务端 raise）；
        # video/image 按产物类型二选一，另一方 None（对齐 minimax.h3.encode）。
        outs = {"video": None, "image": None}
        if out_ext == ".png":
            from PIL import Image
            outs["image"] = Image.open(out_path).convert("RGB")
        else:
            fps = _ffprobe_fps(out_path)
            outs["video"] = {"path": out_path, "fps": fps,
                             "num_frames": r_frames}
        outs.update({"frames": r_frames, "width": r_w, "height": r_h,
                     "seed": r_seed, "wall_s": wall_s})
        # refs 物化件立即可删（tela 已读完）；out 留给引擎 put（拷贝）后由
        # 下次 gen 的 _clean_old_tmp 兜底回收
        for f in tmp_files:
            try:
                os.unlink(f)
            except OSError:
                pass
        print(f"[tela] render ok: {r_frames}帧 {r_w}x{r_h} seed={r_seed} "
              f"wall={wall_s}s dit={round(float(resp.get('dit_ms') or 0)/1000,1)}s "
              f"total={time.time()-t0:.1f}s", flush=True)
        if job is not None:
            job.set_progress(2, 3)
        return outs

    # ------------------------------------------------------------- tela.free
    @registry.register(
        "tela.free",
        inputs={"port": "INT"},
        outputs={"freed": "STRING"},
        description="tela serve POST /free：回收 DiT/codec 显存"
                    "（~12.7GiB，/health 可查；下次 render 自动恢复 ~473ms）"
                    "——流水线里 H3/Wan 组件与 tela 切换时插此节点")
    def _op_free(port=_DEFAULT_PORT):
        st = _read_state()
        p = int(port) if int(port) != _DEFAULT_PORT else int(
            st.get("port") or _DEFAULT_PORT)
        resp = _http_json(f"http://127.0.0.1:{p}/free", {}, timeout=120)
        if not resp or not resp.get("ok"):
            raise RuntimeError(
                f"tela.free: /free 失败（port={p}）: {resp}")
        print(f"[tela] free: {resp}", flush=True)
        return {"freed": json.dumps(resp, ensure_ascii=False)}

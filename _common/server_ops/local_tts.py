"""Local TTS 算子族：CosyVoice3 文本转语音（全本地，零云 API）。

随节点包自注册（与 tela / h3img / wan 同款模式）。

依赖（全部在推理服务本机，无需外网）：
- 代码：COSYVOICE_REPO（默认 /opt/cosyvoice；sys.path 加 repo 根与
  third_party/Matcha-TTS；仓库本身需已 git clone --recursive）
- 权重：LOCAL_TTS_MODEL_DIR（默认 /models/cosyvoice3；结构同官方
  Fun-CosyVoice3-0.5B：cosyvoice3.yaml / llm.pt / flow.pt / hift.pt /
  campplus.onnx / speech_tokenizer_v3.onnx / CosyVoice-BlankEN）
- 参考音色：reference_audio 本地路径（wav/mp3），空则用内置
  <model_dir>/asset/zero_shot_prompt.wav
- Python 侧需已装 cosyvoice 运行依赖（modelscope/hyperpyyaml/inflect/
  pyworld/regex/openai-whisper/conformer/hydra-core/lightning/gdown/wget/
  x-transformers/torchaudio/torchcodec 等；3080Ti 已装过一轮）

算子：
- tts.synthesize(text, prompt_text, reference_audio, mode, speed,
  sample_rate, out_dir, filename_prefix, seed) → AUDIO + file_path +
  seconds + sample_rate
  mode: zero_shot（默认，用参考音色+prompt_text）/ cross_lingual /
        instruct2（用 instruct 文本而非参考 prompt_text）
  speed: 语速系数（官方 speed 参数，1.0 默认；>1 更快）
  seed: 随机种子（<0 随机；需要可复现时固定）
"""

import os
import time

OP_VERSION = "aa57cd339f75"
OP_FAMILY = "local_tts"

MODEL_DIR = os.environ.get("LOCAL_TTS_MODEL_DIR", "/models/cosyvoice3")
REPO = os.environ.get("COSYVOICE_REPO", "/opt/cosyvoice")

_MODEL = None
_MODEL_KEY = None


class _VersionedRegistry:
    def __init__(self, inner, version):
        self._inner = inner
        self._version = version

    def register(self, name, inputs, outputs, description=""):
        return self._inner.register(f"{name}@{self._version}", inputs,
                                    outputs, description)


def _ensure_imports():
    import sys
    repo = REPO.rstrip("/")
    matcha = os.path.join(repo, "third_party", "Matcha-TTS")
    for p in (repo, matcha):
        if p not in sys.path:
            sys.path.insert(0, p)


def _require_file(path, what):
    if not os.path.exists(path):
        raise ValueError(f"local_tts: 缺 {what}（{path}）")
    return path


def _load_model():
    global _MODEL, _MODEL_KEY
    if _MODEL is not None and _MODEL_KEY == (MODEL_DIR, REPO):
        return _MODEL
    _ensure_imports()
    _require_file(os.path.join(MODEL_DIR, "cosyvoice3.yaml"),
                  "CosyVoice3 配置")
    _require_file(os.path.join(MODEL_DIR, "llm.pt"), "CosyVoice3 LLM 权重")
    _require_file(os.path.join(MODEL_DIR, "flow.pt"), "CosyVoice3 flow 权重")
    _require_file(os.path.join(MODEL_DIR, "hift.pt"), "CosyVoice3 hift 权重")
    _require_file(os.path.join(MODEL_DIR, "CosyVoice-BlankEN"),
                  "CosyVoice-BlankEN 文本模型目录")
    from cosyvoice.cli.cosyvoice import AutoModel  # noqa: E501
    t0 = time.time()
    _MODEL = AutoModel(model_dir=MODEL_DIR, fp16=True)
    _MODEL_KEY = (MODEL_DIR, REPO)
    print(f"[local_tts] model ready {time.time()-t0:.1f}s "
          f"(sample_rate={_MODEL.sample_rate})", flush=True)
    return _MODEL


def _default_prompt_wav():
    cand = os.path.join(MODEL_DIR, "asset", "zero_shot_prompt.wav")
    if os.path.isfile(cand):
        return cand
    cand = os.path.join(REPO, "asset", "zero_shot_prompt.wav")
    return _require_file(cand, "内置参考音色 zero_shot_prompt.wav")


def _register(key, obj, est_bytes, arch, vram_bytes=None):
    from app.main import models
    reg = getattr(models, "register_external", None)
    if reg is not None:
        return reg(key, obj, weights_bytes=est_bytes, arch=arch,
                   vram_bytes=vram_bytes)
    with models._lock:
        models._evict_if_needed(est_bytes)
        models._pipes[key] = obj
        models._archs[key] = arch
        models._sizes[key] = est_bytes
        models._last_used[key] = time.time()
    return obj


def _audio_obj(wav, sample_rate):
    """wav bytes 转对象仓库 AUDIO 对象（32kHz 双声道 f32，与 load-audio 同口径）。"""
    import subprocess
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(wav)
        src = f.name
    try:
        r = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", src,
             "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2",
             "-ar", "32000", "-"],
            capture_output=True, timeout=300)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg decode failed: {r.stderr[-300:]}")
        import numpy as np
        pcm = np.frombuffer(r.stdout, dtype=np.float32).copy()
        from app.main import store
        # 时长（双声道交错样本）
        seconds = float(len(pcm) / 2 / 32000) if len(pcm) else 0.0
        return store.put({"audio": pcm, "sample_rate": 32000}, "AUDIO"), seconds
    finally:
        try:
            os.unlink(src)
        except OSError:
            pass


def _save_outputs(outputs, out_dir, prefix, sample_rate):
    import io
    import torchaudio  # noqa: E501

    os.makedirs(out_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    paths = []
    for i, j in enumerate(outputs):
        t = j["tts_speech"]
        buf = io.BytesIO()
        torchaudio.save(buf, t, int(sample_rate), format="wav")
        wav_bytes = buf.getvalue()
        suffix = f"_{i}" if len(outputs) > 1 else ""
        path = os.path.join(out_dir, f"{prefix}{ts}{suffix}.wav")
        with open(path, "wb") as f:
            f.write(wav_bytes)
        paths.append((path, wav_bytes))
    return paths


def register(registry):
    registry = _VersionedRegistry(registry, OP_VERSION)

    @registry.register(
        "tts.synthesize",
        inputs={"text": "STRING", "prompt_text": "STRING",
                "reference_audio": "STRING", "mode": "STRING",
                "speed": "FLOAT", "sample_rate": "INT",
                "out_dir": "STRING", "filename_prefix": "STRING",
                "seed": "INT"},
        outputs={"audio": "AUDIO", "file_path": "STRING",
                 "seconds": "FLOAT", "sample_rate": "INT"},
        description="CosyVoice3 本地 TTS（零云 API）：text→语音，"
                    "zero_shot 用参考音色/prompt_text；输出 wav 落盘 + "
                    "AUDIO 对象（32kHz 双声道，可直接接 H3/视频后期混音）")
    def _op_synthesize(text="", prompt_text="", reference_audio="",
                       mode="zero_shot", speed=1.0, sample_rate=24000,
                       out_dir="/var/lib/flowx-inference/output/tts",
                       filename_prefix="tts_", seed=-1, job_timeout=1800,
                       poll_interval=5):
        import torch

        text = (text or "").strip()
        if not text:
            raise ValueError("tts.synthesize: text 必填")
        mode = (mode or "zero_shot").strip().lower()
        if mode not in ("zero_shot", "cross_lingual", "instruct2"):
            raise ValueError(f"tts.synthesize: mode 只支持 "
                             f"zero_shot|cross_lingual|instruct2，收到 {mode!r}")
        speed = float(speed or 1.0)
        if not (0.5 <= speed <= 2.0):
            raise ValueError(f"tts.synthesize: speed 应在 0.5~2.0，收到 {speed}")
        out_dir = os.path.expanduser(out_dir or "/var/lib/flowx-inference/output/tts")
        if int(seed) >= 0:
            torch.manual_seed(int(seed))

        model = _load_model()
        sr = int(sample_rate or getattr(model, "sample_rate", 24000))
        ref = (reference_audio or "").strip() or _default_prompt_wav()
        _require_file(ref, "参考音色音频")
        ptext = (prompt_text or "").strip() or \
            "You are a helpful assistant.<|endofprompt|>希望你的声音自然清晰。"

        t0 = time.time()
        if mode == "zero_shot":
            outs = model.inference_zero_shot(text, ptext, ref, stream=False)
        elif mode == "cross_lingual":
            outs = model.inference_cross_lingual(text, ref, stream=False)
        else:
            outs = model.inference_instruct2(text, ptext, ref, stream=False)

        wav_paths = _save_outputs(outs, out_dir, filename_prefix, sr)
        file_path, wav_bytes = wav_paths[0]
        duration = float(j_get_duration_seconds(file_path))
        obj, seconds = _audio_obj(wav_bytes, 32000)
        dur = seconds if seconds else duration
        print(f"[local_tts] synth mode={mode} len={dur:.2f}s "
              f"{time.time()-t0:.1f}s -> {file_path}", flush=True)
        return {"audio": obj, "file_path": file_path,
                "seconds": dur, "sample_rate": 32000}


def j_get_duration_seconds(path):
    import subprocess
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", path], capture_output=True, text=True, timeout=60)
        return float((r.stdout or "").strip() or 0)
    except Exception:
        return 0.0

"""Local TTS 算子族：CosyVoice3 文本转语音（全本地，零云 API）。

隔离运行设计（2026-12-18 复盘）：
CosyVoice3 的 LLM/flow 依赖 transformers==4.51.3 + diffusers 0.29 +
huggingface_hub<1，而主推理环境是 transformers 5.22 + diffusers 0.43
（H3-Image/Qwen3VL 需要）——同环境混用会让 CosyVoice 产出全是爆破音/静音。
因此本算子通过子进程调用独立 venv：
  LOCAL_TTS_PYTHON（默认 /opt/cosyvoice-venv/bin/python，--system-site-packages
  复用主环境 torch/torchaudio 等，仅覆写 transformers/diffusers/hub）
  COSYVOICE_REPO（默认 /opt/cosyvoice）
  LOCAL_TTS_MODEL_DIR（默认 /models/cosyvoice3）
子进程脚本由本算子运行时写入临时文件（节点/插件自包含，无需 ssh 上传脚本），
加载 AutoModel(fp16=False) 后把 llm/flow/hift 全部 .float()（bf16 权重 +
float 输入会 dtype 冲突；fp16 autocast 会产出低幅爆破音），再跑官方推理。

算子 tts.synthesize(text, prompt_text, reference_audio, mode, speed,
sample_rate, out_dir, filename_prefix, seed, job_timeout, poll_interval)
→ AUDIO + file_path + seconds + sample_rate。
"""

import json
import os
import subprocess
import sys
import tempfile
import time

OP_VERSION = "e444193a50b9"
OP_FAMILY = "local_tts"

MODEL_DIR = os.environ.get("LOCAL_TTS_MODEL_DIR", "/models/cosyvoice3")
REPO = os.environ.get("COSYVOICE_REPO", "/opt/cosyvoice")
TTS_PYTHON = os.environ.get("LOCAL_TTS_PYTHON", "/opt/cosyvoice-venv/bin/python")

# 独立 venv 子进程执行脚本（运行时写临时文件，避免依赖磁盘上的额外脚本）
_CLI_SCRIPT = r'''
import json, os, sys
cfg = json.loads(open(sys.argv[1], encoding="utf-8").read())
repo = cfg["repo"].rstrip("/")
for p in (repo, os.path.join(repo, "third_party", "Matcha-TTS")):
    if p not in sys.path:
        sys.path.insert(0, p)
import torch
from cosyvoice.cli.cosyvoice import AutoModel
m = AutoModel(model_dir=cfg["model_dir"], fp16=False)
# bf16 checkpoint + float input -> dtype mismatch；统一 float32 推理（~2GB 显存）
m.model.llm.float()
m.model.flow.float()
m.model.hift.float()
seed = int(cfg.get("seed", -1))
if seed >= 0:
    torch.manual_seed(seed)
mode = cfg.get("mode", "zero_shot")
text = cfg["text"]
pt = cfg["prompt_text"]
ref = cfg["reference_audio"]
speed = float(cfg.get("speed", 1.0))
if mode == "zero_shot":
    outs = list(m.inference_zero_shot(text, pt, ref, stream=False, speed=speed))
elif mode == "cross_lingual":
    outs = list(m.inference_cross_lingual(text, ref, stream=False, speed=speed))
else:
    outs = list(m.inference_instruct2(text, pt, ref, stream=False, speed=speed))
if not outs:
    raise RuntimeError("no output from cosyvoice")
import torch as _t
wav = _t.cat([j["tts_speech"] for j in outs], dim=1).detach().cpu().float()
wav_np = wav.numpy()
if wav_np.ndim > 1:
    wav_np = wav_np.T
import soundfile as sf
sf.write(cfg["out_path"], wav_np, int(m.sample_rate), format="WAV", subtype="PCM_16")
print("FLOWX_TTS_RESULT " + json.dumps({
    "ok": True, "out_path": cfg["out_path"],
    "sample_rate": int(m.sample_rate),
    "seconds": float(wav.shape[1] / m.sample_rate),
}), flush=True)
'''


class _VersionedRegistry:
    def __init__(self, inner, version):
        self._inner = inner
        self._version = version

    def register(self, name, inputs, outputs, description=""):
        return self._inner.register(f"{name}@{self._version}", inputs,
                                    outputs, description)


def _require_file(path, what):
    if not os.path.exists(path):
        raise ValueError(f"local_tts: 缺 {what}（{path}）")
    return path


def _default_prompt_wav():
    for cand in (os.path.join(MODEL_DIR, "asset", "zero_shot_prompt.wav"),
                 os.path.join(REPO, "asset", "zero_shot_prompt.wav")):
        if os.path.isfile(cand):
            return cand
    raise ValueError(f"local_tts: 缺内置参考音色 zero_shot_prompt.wav（{MODEL_DIR}/asset）")


def _run_cosyvoice_cli(cfg, timeout=1800):
    """写临时脚本 + 临时配置，用独立 venv 执行 CosyVoice3 推理。"""
    _require_file(TTS_PYTHON, "CosyVoice 独立 venv python（LOCAL_TTS_PYTHON）")
    _require_file(os.path.join(MODEL_DIR, "cosyvoice3.yaml"), "CosyVoice3 配置")
    _require_file(os.path.join(MODEL_DIR, "llm.pt"), "CosyVoice3 LLM 权重")
    _require_file(os.path.join(MODEL_DIR, "flow.pt"), "CosyVoice3 flow 权重")
    _require_file(os.path.join(MODEL_DIR, "hift.pt"), "CosyVoice3 hift 权重")
    script = None
    cfg_file = None
    try:
        with tempfile.NamedTemporaryFile(
                "w", suffix=".py", delete=False, encoding="utf-8") as f:
            f.write(_CLI_SCRIPT)
            script = f.name
        with tempfile.NamedTemporaryFile(
                "w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False)
            cfg_file = f.name
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONPATH"] = (REPO + os.pathsep +
                             os.path.join(REPO, "third_party", "Matcha-TTS") +
                             (os.pathsep + env["PYTHONPATH"]
                              if env.get("PYTHONPATH") else ""))
        r = subprocess.run([TTS_PYTHON, script, cfg_file],
                           capture_output=True, text=True, timeout=timeout,
                           env=env)
        tail = ((r.stdout or "") + "\n" + (r.stderr or ""))[-1200:]
        if r.returncode != 0:
            raise RuntimeError(f"CosyVoice CLI failed rc={r.returncode}: {tail}")
        result = None
        for line in (r.stdout or "").splitlines():
            if line.startswith("FLOWX_TTS_RESULT "):
                result = json.loads(line[len("FLOWX_TTS_RESULT "):])
        if not result or not os.path.isfile(result.get("out_path", "")):
            raise RuntimeError(f"CosyVoice CLI 无结果标记: {tail}")
        print(f"[local_tts] cli done {result['seconds']:.2f}s "
              f"@{result['sample_rate']}Hz -> {result['out_path']}", flush=True)
        return result
    finally:
        for p in (script, cfg_file):
            if p:
                try:
                    os.unlink(p)
                except OSError:
                    pass


def _audio_data(wav_bytes):
    """wav bytes → AUDIO 对象内容（32kHz 双声道 f32 tensor (2, N)）。"""
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(wav_bytes)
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
        import torch
        pcm = np.frombuffer(r.stdout, dtype=np.float32).copy()
        arr = pcm.reshape(-1, 2).T.copy()
        t = torch.from_numpy(arr).contiguous()
        seconds = float(t.shape[1] / 32000) if t.numel() else 0.0
        # 由 registry.outputs_to_store 统一 store.put("AUDIO", data)——
        # 算子直接返回对象数据本体（返回 id 会被再包一层，/audios 500）
        return {"audio": t, "sample_rate": 32000}, seconds
    finally:
        try:
            os.unlink(src)
        except OSError:
            pass

def register(registry):
    registry = _VersionedRegistry(registry, OP_VERSION)

    @registry.register(
        "tts.synthesize",
        inputs={"text": "STRING", "prompt_text": "STRING",
                "reference_audio": "STRING", "mode": "STRING",
                "speed": "FLOAT", "sample_rate": "INT",
                "out_dir": "STRING", "filename_prefix": "STRING",
                "seed": "INT", "job_timeout": "INT",
                "poll_interval": "INT"},
        outputs={"audio": "AUDIO", "file_path": "STRING",
                 "seconds": "FLOAT", "sample_rate": "INT"},
        description="CosyVoice3 本地 TTS（零云 API，独立 venv 子进程）："
                    "text→语音，zero_shot 用参考音色/prompt_text；"
                    "输出 wav 落盘 + AUDIO 对象（32kHz 双声道）")
    def _op_synthesize(text="", prompt_text="", reference_audio="",
                       mode="zero_shot", speed=1.0, sample_rate=24000,
                       out_dir="/var/lib/flowx-inference/output/tts",
                       filename_prefix="tts_", seed=-1, job_timeout=1800,
                       poll_interval=5):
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
        out_dir = os.path.expanduser(
            out_dir or "/var/lib/flowx-inference/output/tts")
        os.makedirs(out_dir, exist_ok=True)
        ref = (reference_audio or "").strip() or _default_prompt_wav()
        _require_file(ref, "参考音色音频")
        ptext = (prompt_text or "").strip() or (
            "You are a helpful assistant.<|endofprompt|>"
            "希望你以后能够做的比我还好呦。")
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(out_dir, f"{filename_prefix}{ts}.wav")
        cfg = {
            "model_dir": MODEL_DIR, "repo": REPO, "text": text,
            "prompt_text": ptext, "reference_audio": ref,
            "mode": mode, "speed": speed, "seed": int(seed),
            "sample_rate": int(sample_rate), "out_path": out_path,
        }
        t0 = time.time()
        res = _run_cosyvoice_cli(cfg, timeout=max(300, int(job_timeout or 1800)))
        with open(res["out_path"], "rb") as f:
            wav_bytes = f.read()
        audio_data, seconds = _audio_data(wav_bytes)
        dur = seconds or float(res.get("seconds") or 0.0)
        print(f"[local_tts] synth mode={mode} len={dur:.2f}s "
              f"{time.time()-t0:.1f}s -> {res['out_path']}", flush=True)
        return {"audio": audio_data, "file_path": res["out_path"],
                "seconds": dur, "sample_rate": 32000}

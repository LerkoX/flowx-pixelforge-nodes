"""local-tts：CosyVoice3 本地文本转语音（零云 API）。"""
from executor_base import run_op
from flowx_client import param


def main():
    run_op("tts.synthesize", {
        "text": param("text"),
        "prompt_text": param("prompt_text", ""),
        "reference_audio": param("reference_audio", ""),
        "mode": param("mode", "zero_shot"),
        "speed": param("speed", 1.0, float),
        "sample_rate": 24000,
        "out_dir": param("output_dir", "/var/lib/flowx-inference/output/tts"),
        "filename_prefix": param("filename_prefix", "tts_"),
        "seed": param("seed", -1, int),
        "job_timeout": param("job_timeout", 1800, int),
        "poll_interval": param("poll_interval", 5, int),
    }, emit_keys=["audio", "file_path", "seconds", "sample_rate"])


if __name__ == "__main__":
    main()

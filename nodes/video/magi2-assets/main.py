"""magi2-assets：MAGI-2 模型资产路径编排（纯本地，无推理服务调用）。"""
from flowx_client import emit, param


def resolve_assets(models_dir="", model="qtip_2bit_sharded",
                   text_encoder="qwen3.5_27b_w4a8_int.safetensors",
                   video_decoder="turbo_vae", audio_decoder="ear_vae",
                   vae="Wan2.2_VAE.pth", tokenizer="Qwen3.5-27B"):
    out = {
        "models_dir": str(models_dir or "").strip(),
        "model": str(model or "qtip_2bit_sharded").strip(),
        "text_encoder": str(text_encoder or "").strip(),
        "video_decoder": str(video_decoder or "").strip(),
        "audio_decoder": str(audio_decoder or "").strip(),
        "vae": str(vae or "").strip(),
        "tokenizer": str(tokenizer or "").strip(),
    }
    if not out["model"] or not out["text_encoder"]:
        raise ValueError("magi2-assets: model/text_encoder 不能为空")
    out["summary"] = (f"model={out['model']} · te={out['text_encoder']} · "
                      f"vae={out['video_decoder']}/{out['audio_decoder']} · "
                      f"base={out['models_dir'] or '/opt/magi2/models'}")
    return out


def main():
    out = resolve_assets(param("models_dir", ""), param("model", "qtip_2bit_sharded"),
                         param("text_encoder", "qwen3.5_27b_w4a8_int.safetensors"),
                         param("video_decoder", "turbo_vae"),
                         param("audio_decoder", "ear_vae"),
                         param("vae", "Wan2.2_VAE.pth"),
                         param("tokenizer", "Qwen3.5-27B"))
    print(f"[magi2-assets] {out['summary']}", flush=True)
    emit(**out)


if __name__ == "__main__":
    main()

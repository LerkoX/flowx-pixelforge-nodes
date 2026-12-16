"""local-tts mock：不加载模型，验证参数注入与输出形态。"""
import json

from flowx_client import param

print("[local-tts][mock] text=%s mode=%s speed=%s seed=%s ref=%s" % (
    param("text"), param("mode", "zero_shot"), param("speed", 1.0, float),
    param("seed", -1, int), param("reference_audio", "")))
print("```flowx-yaml")
print('audio: "mock-audio-id"')
print('file_path: "/tmp/mock-tts.wav"')
print('seconds: "1.0"')
print('sample_rate: "32000"')
print("```")

"""audio-replace mock：不执行 ffmpeg，验证参数注入与输出形态。"""
import json
from flowx_client import param

print("[audio-replace][mock] video=%s path=%s audio_files=%s delays=%s volumes=%s keep_original=%s" % (
    param("video"), param("path"), param("audio_files"), param("delays"),
    param("volumes", ""), param("keep_original", 0, int)))
print("```flowx-yaml")
print('file_path: "/tmp/mock-video_mixed.mp4"')
print("```")

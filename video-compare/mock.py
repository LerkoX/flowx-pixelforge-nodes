"""video-compare mock：不访问服务，透传伪对象 id，验证参数注入与输出提取。"""
import json

from flowx_client import emit, param

_a = param("video_a", "mock-video-a")
_b = param("video_b", "mock-video-b")
print(f"[video-compare][mock] a={_a} b={_b}")
emit(video_a=_a, video_b=_b,
     __inputs_resolved=json.dumps({"video_a": _a, "video_b": _b},
                                  ensure_ascii=False))

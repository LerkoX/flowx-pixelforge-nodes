"""moss-image-gen mock：不真跑 GPU，输出伪 image id（对齐真实输出形态）。"""
import time

from flowx_client import emit, param

w = param("width", 0, int) or 1024
h = param("height", 0, int) or 1024
print(f"[moss-image-gen][mock] {w}x{h} mode={param('mode','auto')} steps={param('steps',0)}", flush=True)
time.sleep(0.2)
print("[moss-image-gen][mock] generation skipped", flush=True)
emit(image="mock-moss-image", seed=42)

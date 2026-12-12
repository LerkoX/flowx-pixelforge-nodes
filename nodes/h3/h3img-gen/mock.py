"""h3img-gen mock：输出伪引用。"""
from flowx_client import emit
print("[h3img-gen][mock]", flush=True)
emit(image="mock-h3img-image", seed=42)

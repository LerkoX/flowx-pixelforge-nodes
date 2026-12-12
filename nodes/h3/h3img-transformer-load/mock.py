"""h3img-transformer-load mock：输出伪引用。"""
from flowx_client import emit
print("[h3img-transformer-load][mock]", flush=True)
emit(transformer="mock-h3img-transformer")

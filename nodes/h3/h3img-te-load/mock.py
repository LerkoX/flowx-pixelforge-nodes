"""h3img-te-load mock：输出伪引用。"""
from flowx_client import emit
print("[h3img-te-load][mock]", flush=True)
emit(text_encoder="mock-h3img-te")

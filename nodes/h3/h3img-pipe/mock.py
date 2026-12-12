"""h3img-pipe mock：输出伪引用。"""
from flowx_client import emit
print("[h3img-pipe][mock]", flush=True)
emit(model="mock-h3img-pipe")

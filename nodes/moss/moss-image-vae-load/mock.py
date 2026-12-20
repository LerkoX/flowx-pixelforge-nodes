"""moss-image-vae-load mock：输出伪 vae id。"""
from flowx_client import emit, param
print(f"[moss-image-vae-load][mock] model={param('model','MOSS-Image-SFT')}", flush=True)
emit(vae="mock-moss-vae")

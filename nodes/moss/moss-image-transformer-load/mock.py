"""moss-image-transformer-load mock：输出伪 transformer id。"""
from flowx_client import emit, param
print(f"[moss-image-transformer-load][mock] model={param('model','MOSS-Image-SFT')}", flush=True)
emit(transformer="mock-moss-transformer")

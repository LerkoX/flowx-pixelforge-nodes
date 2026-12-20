"""moss-image-te-load mock：输出伪 text_encoder id。"""
from flowx_client import emit, param
print(f"[moss-image-te-load][mock] model={param('model','MOSS-Image-SFT')}", flush=True)
emit(text_encoder="mock-moss-text-encoder")

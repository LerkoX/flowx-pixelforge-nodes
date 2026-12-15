"""tela-lora Mock。"""
from flowx_client import emit


def main():
    emit(lora="turbo8.safetensors:1.0:fold,style.safetensors:0.8:fold",
         count=2)


if __name__ == "__main__":
    main()

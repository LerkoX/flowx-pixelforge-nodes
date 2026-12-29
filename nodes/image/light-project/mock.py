"""light-project mock：不访问服务，验证参数注入与输出提取。"""
from flowx_client import emit, param

_image = param("image", "mock-image")
print("[light-project][mock] image=%s region=%s grid=%s color=%s opacity=%s"
      % (_image, param("region", "mock-region"), param("grid", "none"),
         param("color", "warm"), param("opacity", "0.75")))
emit(image="mock-light-" + str(_image), width=1152, height=648)

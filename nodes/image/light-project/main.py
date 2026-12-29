"""light-project：光斑投影（gobo）—— 服务端插件 light_project.py。

底图 + 受光区蒙版 + 图案（上传图或程序生成菱形网格）→ 叠加光斑。
用途：补 SD/FLUX 系画不出的高频局部光影（如斗笠网眼投下的菱形网格光斑）。
"""
from executor_base import run_op
from flowx_client import param, ref


def main():
    inputs = {
        "image": ref(param("image")),
        "region": ref(param("region")),
        "grid": param("grid", "none"),
        "grid_period": float(param("grid_period", "46")),
        "grid_gap": float(param("grid_gap", "0.45")),
        "grid_angle": float(param("grid_angle", "45")),
        "color": param("color", "warm"),
        "opacity": float(param("opacity", "0.6")),
        "blur": float(param("blur", "2.5")),
        "angle": float(param("angle", "0")),
        "scale": float(param("scale", "1")),
        "offset_x": float(param("offset_x", "0")),
        "offset_y": float(param("offset_y", "0")),
        "perspective": float(param("perspective", "0.45")),
        "falloff": float(param("falloff", "0.5")),
        "mode": param("mode", "screen"),
        "invert_region": int(float(param("invert_region", "0"))),
        "region_blur": float(param("region_blur", "8")),
        "luminance_weight": float(param("luminance_weight", "0.5")),
    }
    # pattern 可空：留空则不下发该键（服务端走 grid 分支）
    pat = str(param("pattern", "")).strip()
    if pat:
        inputs["pattern"] = ref(pat)

    run_op("image.light_project", inputs,
           emit_keys=["image", "width", "height"], input_media=("image",))


if __name__ == "__main__":
    main()

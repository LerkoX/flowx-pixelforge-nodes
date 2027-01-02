"""seedance / wan-animate2 拆分编排节点纯函数单测（不发网络请求）。

运行：python3 nodes/ark-api/tests/test_seedance_wan_split.py
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))  # 仓库根
NODES = os.path.join(ROOT, "nodes")

PASS, FAIL = [], []


def load(rel):
    d = os.path.join(NODES, rel)
    sys.path.insert(0, d)
    try:
        spec = importlib.util.spec_from_file_location(
            rel.replace("/", "_").replace("-", "_"), os.path.join(d, "main.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    finally:
        sys.path.remove(d)


def check(name, fn):
    try:
        fn()
        PASS.append(name)
    except Exception as e:  # noqa: BLE001
        FAIL.append("%s: %s: %s" % (name, type(e).__name__, e))


def expect_error(fn, frag):
    try:
        fn()
    except (ValueError, SystemExit) as e:
        assert frag in str(e), "错误信息不含 %r：%s" % (frag, e)
        return
    raise AssertionError("应当报错（期望含 %r）" % frag)


def main():
    # ===== seedance =====
    sp = load("ark-api/seedance-prompt")
    check("seedance-prompt 整理",
          lambda: (lambda r: (_ for _ in ()).throw(AssertionError(r)) if r["prompt"] != "A b" else None)(
              sp.build_prompt("  A   b  ")))

    ss = load("ark-api/seedance-size")

    def t_size():
        r = ss.resolve_size("doubao-seedance-2-6-261215", "16:9", 10, "1080p", "reference")
        assert r["duration"] == 10 and r["task_type"] == "reference", r
    check("seedance-size 正常", t_size)
    check("seedance-size 2.0 时长越界",
          lambda: expect_error(lambda: ss.resolve_size("doubao-seedance-2-0-260128", "16:9", 20, "720p", ""),
                               "duration"))
    check("seedance-size flash 无 4k",
          lambda: expect_error(lambda: ss.resolve_size("doubao-seedance-2-5-flash-261115", "16:9", 5, "4k", ""),
                               "resolution"))
    check("seedance-size 2.0 不支持 task_type",
          lambda: expect_error(lambda: ss.resolve_size("doubao-seedance-2-0-260128", "16:9", 5, "720p", "auto"),
                               "task_type"))
    check("seedance-size 未知模型",
          lambda: expect_error(lambda: ss.resolve_size("doubao-x", "16:9", 5, "720p", ""), "无法识别"))

    sr = load("ark-api/seedance-refs")

    def t_refs():
        r = sr.resolve_refs("doubao-seedance-2-6-261215", "", "", "a.png,b.png", "", "")
        assert r["n_images"] == 2 and r["ref_images"] == "a.png,b.png", r
    check("seedance-refs 正常", t_refs)
    check("seedance-refs 帧与参考互斥",
          lambda: expect_error(lambda: sr.resolve_refs("doubao-seedance-2-6-261215", "f.png", "", "a.png"),
                               "互斥"))
    check("seedance-refs 2.0 数量上限",
          lambda: expect_error(lambda: sr.resolve_refs("doubao-seedance-2-0-260128", "", "",
                                                      ",".join(["a"] * 10)), "参考图最多"))
    check("seedance-refs 2.0 音频不可单独",
          lambda: expect_error(lambda: sr.resolve_refs("doubao-seedance-2-0-260128", "", "", "", "", "a.mp3"),
                               "不可单独输入音频"))

    sa = load("ark-api/seedance-auth")
    check("seedance-auth 未知模型",
          lambda: expect_error(lambda: sa.build_auth("k", "", "bad-model"), "未知 Seedance 模型"))
    check("seedance-auth wait_mode",
          lambda: expect_error(lambda: sa.build_auth("k", "", "doubao-seedance-2-6-261215", "wait"),
                               "wait_mode"))

    sv = load("ark-api/seedance-advanced")

    def t_adv():
        r = sv.resolve_advanced("doubao-seedance-2-6-261215", 1, "", 1, 0, 1, "mp4")
        assert r["draft"] == 1 and r["output_format"] == "mp4", r
    check("seedance-advanced 正常", t_adv)
    check("seedance-advanced 2.0 不支持 draft",
          lambda: expect_error(lambda: sv.resolve_advanced("doubao-seedance-2-0-260128", 1),
                               "仅 2.5/2.6"))

    # ===== wan-animate2 =====
    wm = load("wan/wan-animate2-mode")
    check("wan-mode 非法",
          lambda: expect_error(lambda: wm.resolve_mode("swap"), "mode"))

    wp = load("wan/wan-animate2-prompt")
    check("wan-prompt 空被拒",
          lambda: expect_error(lambda: wp.build_prompt("  "), "不能为空"))

    wpose = load("wan/wan-animate2-pose")

    def t_pose():
        r = wpose.resolve_pose(1.0, 1.0, 0.0, 0.7, 81)
        assert r["pose_end_percent"] == 0.7 and "窗口终点" in r["warnings"], r
    check("wan-pose 正常", t_pose)
    check("wan-pose 窗口倒挂",
          lambda: expect_error(lambda: wpose.resolve_pose(1.0, 1.0, 0.8, 0.2, 81), "必须大于"))
    check("wan-pose 分段帧契约",
          lambda: expect_error(lambda: wpose.resolve_pose(1.0, 1.0, 0.0, 1.0, 80), "4k+1"))

    wi = load("wan/wan-animate2-inpaint")

    def t_inp():
        r = wi.resolve_inpaint("black", 0, 6, 5, 10, 0, 0, 0.38, 0, 5.0)
        assert r["inpaint_expand"] == 6, r
    check("wan-inpaint 正常", t_inp)
    check("wan-inpaint erode 警告",
          lambda: (lambda r: (_ for _ in ()).throw(AssertionError(r)) if "失效" not in r["warnings"] else None)(
              wi.resolve_inpaint("black", 10)))
    check("wan-inpaint blur 警告",
          lambda: (lambda r: (_ for _ in ()).throw(AssertionError(r)) if "幽灵化" not in r["warnings"] else None)(
              wi.resolve_inpaint("blur")))

    wc = load("wan/wan-animate2-composite")

    def t_comp():
        r = wc.resolve_composite(1, 6, 20)
        assert r["composite"] == 1 and "原始背景" in r["warnings"], r
    check("wan-composite 正常", t_comp)
    check("wan-composite 关闭但给参数",
          lambda: (lambda r: (_ for _ in ()).throw(AssertionError(r)) if "不生效" not in r["warnings"] else None)(
              wc.resolve_composite(0, 6, 20)))

    ws = load("wan/wan-animate2-sampling")

    def t_samp():
        r = ws.resolve_sampling(1280, 720, 24, 20, 1.0, 42, "", 5.0)
        assert r["width"] == 1280 and r["flow_shift"] == 5.0, r
    check("wan-sampling 正常", t_samp)
    check("wan-sampling 非 16 倍数",
          lambda: expect_error(lambda: ws.resolve_sampling(1282, 720), "16 的倍数"))

    wl = load("wan/wan-animate2-lora")

    def t_lora():
        r = wl.resolve_lora("a.safetensors@1.0", "relight.safetensors", 0.8)
        assert r["relight_scale"] == 0.8 and "图层感" in r["warnings"], r
    check("wan-lora 正常", t_lora)

    print("PASS %d / FAIL %d" % (len(PASS), len(FAIL)))
    for f in FAIL:
        print("  ✗", f)
    return 1 if FAIL else 0


def test_seedance_wan_split():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())

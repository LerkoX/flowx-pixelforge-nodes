"""tela 拆分编排节点纯函数单测（不发网络请求、不起 sidecar）。

运行：python3 nodes/sd/tests/test_tela_split.py
覆盖：tela-prompt / tela-size / tela-sampling / tela-refs / tela-longvideo /
      tela-control / tela-upscale / tela-edit-mask / tela-edit-refs
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NODES = os.path.dirname(HERE)


def load(node):
    d = os.path.join(NODES, node)
    sys.path.insert(0, d)
    try:
        spec = importlib.util.spec_from_file_location(
            node.replace("-", "_"), os.path.join(d, "main.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    finally:
        sys.path.remove(d)


PASS, FAIL = [], []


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
    # ---- tela-prompt ----
    tp = load("tela-prompt")

    def t_prompt():
        r = tp.build_prompt("  A  woman \n\n walks  ", " blurry ")
        assert r["prompt"] == "A woman\n\nwalks", repr(r["prompt"])
        assert r["prompt_neg"] == "blurry"
        assert "prompt_neg" in r["warnings"]
    check("prompt 整理+负向提示", t_prompt)
    check("prompt 空被拒", lambda: expect_error(lambda: tp.build_prompt("  "), "不能为空"))

    # ---- tela-size ----
    ts = load("tela-size")

    def t_size():
        r = ts.resolve_size("1280x704", 362)
        assert r["size"] == "1280x704" and r["frames"] == 362
        assert "362" in r["summary"]
    check("size 正常", t_size)
    check("size 非 32 倍数被拒",
          lambda: expect_error(lambda: ts.resolve_size("704x400", 124), "32 的倍数"))
    check("size 帧数契约被拒",
          lambda: expect_error(lambda: ts.resolve_size("640x352", 100), "17n+5"))
    for bad_f in (5, 22, 39, 56):
        check("size 小于 73 帧被拒(%d)" % bad_f,
              lambda f=bad_f: expect_error(lambda: ts.resolve_size("640x352", f), "17n+5"))
    check("size 73 帧边界合法", lambda: ts.resolve_size("640x352", 73)["frames"] == 73)
    check("size 非法格式被拒",
          lambda: expect_error(lambda: ts.resolve_size("abc", 124), "WxH"))
    check("size 0mp 被拒",
          lambda: expect_error(lambda: ts.resolve_size("0mp", 124), "大于 0"))

    def t_size_auto():
        r = ts.resolve_size("0.92mp", 0)
        assert r["frames"] == 0 and "自动" in r["summary"]
    check("size frames=0 自动", t_size_auto)

    # ---- tela-sampling ----
    sm = load("tela-sampling")

    def t_sampling():
        r = sm.resolve_sampling("euler", 9, 1.0, "12/3", 42, "generate", 16)
        assert (r["sampler"], r["steps"], r["seed"]) == ("euler", 9, 42)
        assert "嘶声" in r["warnings"]
    check("sampling 正常", t_sampling)
    check("sampling 非法 sampler",
          lambda: expect_error(lambda: sm.resolve_sampling("ddim", 9, 1.0, "", 1, "", 16), "sampler"))
    check("sampling cfg<1 被拒",
          lambda: expect_error(lambda: sm.resolve_sampling("lcm", 6, 0.5, "", 1, "", 16), "cfg"))
    check("sampling shift 格式",
          lambda: expect_error(lambda: sm.resolve_sampling("lcm", 6, 1.0, "12", 1, "", 16), "shift"))
    check("sampling crf 越界",
          lambda: expect_error(lambda: sm.resolve_sampling("lcm", 6, 1.0, "", 1, "", 99), "crf"))

    def t_sampling_placeholder():
        r = sm.resolve_sampling("lcm", 6, 1.0, "", 1, "(跟随 guide)", 16)
        assert r["audio_mode"] == ""
    check("sampling 占位符清理", t_sampling_placeholder)

    # ---- tela-refs ----
    rf = load("tela-refs")

    def t_refs():
        r = rf.resolve_refs(0.92, "", "0,2", 0, "0.28mp", "", "hero:1.0:1")
        assert r["ref_window"] == "0,2" and r["refmod"] == "hero:1.0:1"
        assert "窗口作用域" in r["warnings"]
    check("refs 正常", t_refs)
    check("refs 窗口格式",
          lambda: expect_error(lambda: rf.resolve_refs(0.9, "", "x", 0, "", "", ""), "ref_window"))
    check("refs refmod 格式",
          lambda: expect_error(lambda: rf.resolve_refs(0.9, "", "", 0, "", "", "a b"), "refmod"))

    # ---- tela-longvideo ----
    lv = load("tela-longvideo")

    def t_long():
        r = lv.resolve_longvideo(141, 39, "auto")
        assert r["window_frames"] == 141 and r["window_overlap"] == 39
    check("longvideo 窗口", t_long)
    check("longvideo 窗口帧数契约",
          lambda: expect_error(lambda: lv.resolve_longvideo(100, 0, ""), "17n+5"))
    for bad_f in (5, 22, 39, 56):
        check("longvideo 小于 73 帧被拒(%d)" % bad_f,
              lambda f=bad_f: expect_error(lambda: lv.resolve_longvideo(f, 0, ""), "17n+5"))
    check("longvideo 73 帧边界合法", lambda: lv.resolve_longvideo(73, 0, ""))
    check("longvideo 重叠>=窗口",
          lambda: expect_error(lambda: lv.resolve_longvideo(124, 124, ""), "必须小于"))
    check("longvideo 互斥",
          lambda: expect_error(lambda: lv.resolve_longvideo(141, 39, "", "obj-1"), "互斥"))
    check("longvideo overlap 无窗口",
          lambda: expect_error(lambda: lv.resolve_longvideo(0, 39, ""), "必须给 window_frames"))

    # ---- tela-control ----
    ct = load("tela-control")

    def t_control():
        r = ct.resolve_control("vid-1", "", "cn.safetensors:1.0")
        assert r["controlnet"].startswith("cn")
    check("control 正常", t_control)
    check("control 二选一",
          lambda: expect_error(lambda: ct.resolve_control("v", "i", "cn"), "二选一"))
    check("control 缺媒体",
          lambda: expect_error(lambda: ct.resolve_control("", "", "cn"), "必须给 control_video"))
    check("control 缺规格",
          lambda: expect_error(lambda: ct.resolve_control("v", "", ""), "必须给 controlnet"))

    # ---- tela-upscale ----
    up = load("tela-upscale")

    def t_upscale():
        r = up.resolve_upscale("relayvsr:x2", "")
        assert r["upscaler"] == "relayvsr:x2"
    check("upscale 正常", t_upscale)
    check("upscale 互斥",
          lambda: expect_error(lambda: up.resolve_upscale("relayvsr:x2", "f:6+2"), "互斥"))
    check("upscale 格式",
          lambda: expect_error(lambda: up.resolve_upscale("foo:x2", ""), "upscaler"))

    # ---- tela-edit-mask ----
    em = load("tela-edit-mask")

    def t_mask():
        r = em.resolve_mask(0.6, 0, 6, 8, 0.0, 1)
        assert r["denoise"] == 0.6 and r["mask_grow"] == 6 and r["facefix"] == 1
    check("edit-mask 正常", t_mask)
    check("edit-mask denoise 越界",
          lambda: expect_error(lambda: em.resolve_mask(1.5, 0, 0, 0, 0, 0), "denoise"))
    check("edit-mask invert 越界",
          lambda: expect_error(lambda: em.resolve_mask(1.0, 2, 0, 0, 0, 0), "mask_invert"))

    # ---- tela-edit-refs ----
    er = load("tela-edit-refs")

    def t_edit_refs():
        r = er.resolve_edit_refs("baby2460:1.0", 0.92)
        assert r["refmod"] == "baby2460:1.0"
    check("edit-refs 正常", t_edit_refs)
    check("edit-refs refmod 格式",
          lambda: expect_error(lambda: er.resolve_edit_refs("a b", 0.9), "refmod"))

    print("PASS %d / FAIL %d" % (len(PASS), len(FAIL)))
    for f in FAIL:
        print("  ✗", f)
    return 1 if FAIL else 0


def test_tela_split():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())

"""mm-api 拆分节点纯函数单测（不发任何网络请求）。

运行：python3 nodes/mm-api/tests/test_mm_split.py
覆盖：mm-image-load / mm-video-prompt / mm-video-size / mm-video-refs /
      mm-video-frames / mm-api-auth 的校验与编排逻辑 + mm-video-generate 的必填守卫。
"""
import importlib.util
import os
import struct
import sys
import tempfile
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
NODES = os.path.dirname(HERE)


def load(node, modname=None):
    d = os.path.join(NODES, node)
    sys.path.insert(0, d)
    try:
        spec = importlib.util.spec_from_file_location(
            modname or node.replace("-", "_"), os.path.join(d, "main.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    finally:
        sys.path.remove(d)


def make_png(path, w, h):
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\x80\x80\x80" * w for _ in range(h))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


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
    tmp = tempfile.mkdtemp(prefix="mmsplit-")
    good = os.path.join(tmp, "a.png")
    make_png(good, 1024, 576)
    small = os.path.join(tmp, "small.png")
    make_png(small, 128, 128)
    weird = os.path.join(tmp, "weird.png")
    make_png(weird, 4000, 800)          # 比例 5.0 > 2.5
    bad_ext = os.path.join(tmp, "a.bmp")
    open(bad_ext, "wb").write(b"BM")

    # ---- mm-image-load / mm_image_probe ----
    mil = load("mm-image-load")

    def t_image_ok():
        r = mil.inspect_image(good)
        assert r["width"] == 1024 and r["height"] == 576, r
        assert r["mime"] == "image/png", r
        assert r["path"] == os.path.abspath(good), r
    check("image-load 正常图片", t_image_ok)

    check("image-load 边长过小被拒",
          lambda: expect_error(lambda: mil.inspect_image(small), "边长小于"))
    check("image-load 宽高比超限被拒",
          lambda: expect_error(lambda: mil.inspect_image(weird), "宽高比"))
    check("image-load 格式不支持被拒",
          lambda: expect_error(lambda: mil.inspect_image(bad_ext), "不支持的图片格式"))
    check("image-load 文件不存在被拒",
          lambda: expect_error(lambda: mil.inspect_image("/nope.png"), "不存在"))

    # ---- mm-video-prompt ----
    mp = load("mm-video-prompt")

    def t_prompt_ok():
        r = mp.build_prompt("  A   woman  walks \n\n to the car  ")
        assert r["prompt"] == "A woman walks\n\nto the car", repr(r["prompt"])
        assert r["length"] == len(r["prompt"])
    check("prompt 空白整理", t_prompt_ok)

    check("prompt 空被拒", lambda: expect_error(lambda: mp.build_prompt("  "), "不能为空"))
    check("prompt 超长被拒",
          lambda: expect_error(lambda: mp.build_prompt("x" * 7001), "超过 H3 上限"))

    def t_prompt_warn():
        r = mp.build_prompt("A woman walks to a car.")
        assert "未出现" in r["warnings"] and "未描述声音" in r["warnings"], r
        r2 = mp.build_prompt("<Picture 1> woman, wind sound")
        assert r2["warnings"] == "", r2
    check("prompt 提示规则", t_prompt_warn)

    # ---- mm-video-size ----
    ms = load("mm-video-size")

    def t_size_ok():
        r = ms.resolve_size("MiniMax-H3", "768P", "16:9", 10)
        assert (r["resolution"], r["ratio"], r["duration"]) == ("768P", "16:9", 10), r
        assert "MiniMax-H3" in r["summary"]
    check("size H3 正常", t_size_ok)

    check("size H3 分辨率非法",
          lambda: expect_error(lambda: ms.resolve_size("MiniMax-H3", "4K", "16:9", 10), "resolution"))
    check("size H3 时长越界",
          lambda: expect_error(lambda: ms.resolve_size("MiniMax-H3", "768P", "16:9", 16), "duration"))
    check("size H3 比例非法",
          lambda: expect_error(lambda: ms.resolve_size("MiniMax-H3", "768P", "2:1", 10), "ratio"))
    check("size Hailuo-02 时长非法",
          lambda: expect_error(lambda: ms.resolve_size("MiniMax-Hailuo-02", "768P", "16:9", 5), "duration"))
    check("size T2V-01 时长非法",
          lambda: expect_error(lambda: ms.resolve_size("T2V-01", "768P", "16:9", 8), "固定 5 秒"))

    def t_size_adaptive_warn():
        r = ms.resolve_size("MiniMax-H3", "768P", "adaptive", 5)
        assert "adaptive" in r["warnings"], r
    check("size adaptive 警告", t_size_adaptive_warn)

    # ---- mm-video-refs ----
    mr = load("mm-video-refs")

    def t_refs_ok():
        r = mr.build_refs([good, "", good], [], [])
        assert r["n_images"] == 2 and r["n_videos"] == 0, r
        assert r["ref_images"].startswith("["), r["ref_images"]
    check("refs 图片计数", t_refs_ok)

    check("refs 图片超 9 张被拒",
          lambda: expect_error(lambda: mr.build_refs([good] * 10, [], []), "参考图最多"))
    check("refs 音频需搭配图/视频",
          lambda: expect_error(lambda: mr.build_refs([], [], ["https://x/a.mp3"]), "必须搭配"))
    check("refs 视频文件不存在",
          lambda: expect_error(lambda: mr.build_refs([], ["/nope.mp4"], []), "不存在"))

    def t_refs_empty_warn():
        r = mr.build_refs([], [], [])
        assert "纯文生视频" in r["warnings"], r
        assert r["n_images"] == 0
    check("refs 空参考警告", t_refs_empty_warn)

    def t_refs_total():
        # 9 图 + 3 视频（URL，不校验文件）+ 1 音频（URL）= 13 > 12
        expect_error(lambda: mr.build_refs([good] * 9,
                                           ["https://x/1.mp4"] * 3,
                                           ["https://x/1.mp3"]), "混合总数")
    check("refs 混合总数超限", t_refs_total)

    # ---- mm-video-frames ----
    mf = load("mm-video-frames")

    def t_frames_ok():
        r = mf.build_frames(good, "")
        assert r["first_frame"] == os.path.abspath(good) and r["last_frame"] == "", r
        assert "互斥" in r["warnings"], r
    check("frames 单首帧", t_frames_ok)
    check("frames 全空被拒",
          lambda: expect_error(lambda: mf.build_frames("", ""), "至少给一个"))

    # ---- mm-api-auth ----
    ma = load("mm-api-auth")

    def t_auth_ok():
        r = ma.build_auth("sk-test", "cn", "MiniMax-H3", "submit_wait", 15,
                          "brandfilm", os.path.join(tmp, "out"))
        assert r["poll_interval"] == 15 and r["region"] == "cn", r
        assert r["output_dir"] == os.path.join(tmp, "out"), r
    check("auth 正常", t_auth_ok)

    def t_auth_poll_floor():
        r = ma.build_auth("sk-test", "cn", "MiniMax-H3", "submit_wait", 3, "p", tmp)
        assert r["poll_interval"] == 10 and "10s" in r["warnings"], r
    check("auth 轮询下限", t_auth_poll_floor)

    check("auth region 非法",
          lambda: expect_error(lambda: ma.build_auth("sk-t", "us", "MiniMax-H3",
                                                     "submit_wait", 10, "p", tmp), "region"))
    check("auth wait_mode 非法",
          lambda: expect_error(lambda: ma.build_auth("sk-t", "cn", "MiniMax-H3",
                                                     "wait", 10, "p", tmp), "wait_mode"))

    def t_auth_no_key():
        r = ma.build_auth("", "cn", "MiniMax-H3", "submit_wait", 10, "p", tmp)
        assert "MINIMAX_API_KEY" in r["warnings"], r
    check("auth 空 key 回退提示", t_auth_no_key)

    # ---- mm-video-generate 必填守卫 ----
    mg = load("mm-video-generate")

    def t_require():
        assert mg._require("prompt", " x ", "mm-video-prompt") == "x"
        expect_error(lambda: mg._require("duration", "", "mm-video-size"), "mm-video-size")
    check("generate 必填守卫", t_require)

    def t_split_list():
        assert mg.split_list('["a","b"]') == ["a", "b"]
        assert mg.split_list("a, b\nc") == ["a", "b", "c"]
        assert mg.split_list("") == []
    check("generate split_list", t_split_list)

    print("PASS %d / FAIL %d" % (len(PASS), len(FAIL)))
    for f in FAIL:
        print("  ✗", f)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())

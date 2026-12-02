#!/usr/bin/env python3
"""test-video-trim.py：video.trim 纯函数单测（零第三方依赖，标准库 unittest）。

为什么单独抽出来：`video_trim.py` 里真正容易出错的不是 ffmpeg 调用，而是三条
规格函数的**边界**——帧数契约 17n+5 的下取、宽高比 cover 裁框、fps 整数步长
映射。这三件事写错了不会报错，只会「生成的视频人物被拉伸 / 少了 17 帧 / 时长
不够被模型拒」，只能在真机上看出来。纯函数离线可测 ⇒ 先在本机锁死。

约定（重要，读断言前先看）：
帧数契约序列 = 17k+5 = {5, 22, 39, 56, 73, 90, 107, 124, 141, ..., 345, 362, 379}
  · **125 不是序列成员** → align_17n5(125) 向下取 = 124（不是 125）；
  · **349 不是序列成员** → align_17n5(366) 向下取 = 362（不是 349）；
  · min_frames 也按同一序列**下取**（min_frames=125 ⇒ 有效下限 124）——
    这是「时长≥5s」与「帧数必须 17k+5」唯一能共存的口径：124 帧是满足 5s 的
    首个合法值，所以 124 通过、107 被拒（报「时长不足 5s」）。
  · max_frames（默认 0=不限）是**显存安全阀**：17n+5 对齐之后再压一道，
    141→124 正是 24GB 卡 H3 Gen OOM（exec 2183）的解法；与下限冲突则报错。

用法：python3 _tools/test-video-trim.py [-v]
退出码：0 全绿 / 1 有失败。
"""
import importlib.util
import inspect
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
FAMILY = ROOT / "_common" / "server_ops" / "video_trim.py"


def _load_family():
    spec = importlib.util.spec_from_file_location("video_trim_under_test", FAMILY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # 顶层只 import 标准库 ⇒ 无 PIL/numpy/torch/app 也能跑
    return mod


VT = _load_family()


class TestFrameContract(unittest.TestCase):
    """align_17n5：H3/Viggle 的 17n+5 向下取 + 5s 下限。"""

    def test_legal_values_untouched(self):
        for n in (5, 22, 90, 107, 124, 141, 345, 362):
            self.assertEqual(VT.align_17n5(n, 0), n, f"{n} 本身合法，不应改动")

    def test_min_frames_floor_follows_sequence(self):
        # min_frames=125 的有效下限是 124（125 不在序列）
        self.assertEqual(VT.align_17n5(124, 125), 124)
        self.assertEqual(VT.align_17n5(124, 0), 124)
        self.assertIsNone(VT.align_17n5(107, 125))   # 低于有效下限 ⇒ 拒
        self.assertEqual(VT.align_17n5(107, 0), 107)  # 不设下限时保留

    def test_not_in_sequence_rounds_down(self):
        # 125 / 126 … 140 全部向下取到 124（绝不向上补帧：补帧在 H3 末段出网格噪声）
        for n in range(125, 141):
            self.assertEqual(VT.align_17n5(n, 0), 124, f"{n} 应下取到 124")
        # 366 下取到 362（349 不是 17k+5 成员）
        self.assertEqual(VT.align_17n5(366, 0), 362)
        self.assertEqual(VT.align_17n5(366, 125), 362)
        self.assertEqual(VT.align_17n5(379, 0), 379)

    def test_too_short(self):
        for n in (0, 1, 4, -3):
            self.assertIsNone(VT.align_17n5(n, 0), f"{n} 连基线 5 帧都不够")

    def test_invariants_sweep(self):
        for n in range(1, 500):
            a = VT.align_17n5(n, 0)
            if a is None:
                self.assertLess(n, 5)
                continue
            self.assertLessEqual(a, n, "只准向下取")
            self.assertEqual((a - 5) % 17, 0, f"{a} 不是 17k+5")
            self.assertLess(n - a, 17, "必须是最大的 17k+5")

    def test_hint_mentions_5s(self):
        hint = VT.align_hint(107, 125)
        self.assertIn("5s", hint)
        self.assertIn("124", hint)


class TestMaxFramesValve(unittest.TestCase):
    """max_frames 显存安全阀：17n+5 对齐之后再向下取 ≤ max_frames。

    触发场景（真机 exec 2183）：124 帧@20fps 源按 fps=24 升采样复制帧 → 141 帧，
    480×832 在 24GB 卡上 H3 Gen 直接 OOM（同尺寸 124 帧可跑）。
    """

    def test_caps_to_largest_17n5_below_max(self):
        self.assertEqual(VT.align_17n5(141, 125, 124), 124)   # 主场景
        self.assertEqual(VT.align_17n5(148, 125, 124), 124)
        self.assertEqual(VT.align_17n5(124, 125, 124), 124)   # 恰好卡在阀上：不动
        self.assertEqual(VT.align_17n5(365, 125, 124), 124)   # 15s 上限也能压回来
        self.assertEqual(VT.align_17n5(200, 0, 107), 107)     # 阀按同一序列下取

    def test_cap_above_n_is_noop(self):
        self.assertEqual(VT.align_17n5(124, 125, 141), 124)
        self.assertEqual(VT.align_17n5(124, 125, 0), 124)
        self.assertEqual(VT.align_17n5(107, 0, 200), 107)

    def test_conflict_with_min_frames(self):
        # max_frames=107 下取后只剩 107，低于 min_frames=125 的有效下限 124 ⇒ 冲突
        self.assertIsNone(VT.align_17n5(141, 125, 107))
        self.assertTrue(VT.align_conflict(125, 107))
        self.assertFalse(VT.align_conflict(125, 124))
        hint = VT.align_conflict_hint(125, 107)
        self.assertIn("max_frames 与 min_frames 冲突", hint)
        self.assertIn("107", hint)
        self.assertIn("124", hint)

    def test_conflict_only_when_cap_given(self):
        self.assertFalse(VT.align_conflict(125, 0))
        self.assertFalse(VT.align_conflict(0, 124))
        self.assertFalse(VT.align_conflict(0, 0))
        # 阀小于 5 帧基线 ⇒ 无任何合法帧数可给 ⇒ 算冲突
        self.assertTrue(VT.align_conflict(0, 3))

    def test_cap_helper(self):
        self.assertEqual(VT.align_cap(0), 0)
        self.assertEqual(VT.align_cap(124), 124)
        self.assertEqual(VT.align_cap(130), 124)
        self.assertEqual(VT.align_cap(107), 107)
        self.assertEqual(VT.align_cap(3), 0)      # 低于基线 ⇒ 视作不可用
        self.assertEqual(VT.align_floor(125), 124)
        self.assertEqual(VT.align_floor(0), 0)

    def test_zero_max_frames_keeps_old_behavior(self):
        for n in (0, 107, 124, 125, 141, 148, 366, 379):
            for mf in (0, 125):
                self.assertEqual(VT.align_17n5(n, mf, 0), VT.align_17n5(n, mf),
                                 f"max_frames=0 必须与旧行为逐位一致（n={n}/{mf}）")

    def test_invariants_sweep_with_cap(self):
        for n in range(1, 500):
            for cap in (0, 107, 124, 141):
                a = VT.align_17n5(n, 0, cap)
                if a is None:
                    # 只能是「连基线都不够」或「阀 < 基线」（cap=107 时 n≥107 仍合法）
                    self.assertTrue(n < 5 or (cap and cap < 5), f"n={n} cap={cap}")
                    continue
                self.assertLessEqual(a, n, "只准向下取")
                self.assertEqual((a - 5) % 17, 0, f"{a} 不是 17k+5")
                if cap:
                    self.assertLessEqual(a, cap, f"{a} 超了安全阀 {cap}")
                self.assertLess(min(n, cap or n) - a, 17, "必须是最大合法值")


class TestFitCrop(unittest.TestCase):
    """fit_crop / fit_inner：cover 中心裁 / contain 等比 / stretch 恒等。"""

    def test_cover_landscape_to_portrait(self):
        # 16:9 → 9:16（1920×1080 → 480×832）：等比铺满后取中间竖条
        x, y, cw, ch = VT.fit_crop(1920, 1080, 480, 832, "cover")
        self.assertEqual((x, y), (648, 0))
        self.assertEqual((cw, ch), (623, 1080))
        self.assertLessEqual(cw, 1920)
        self.assertLessEqual(ch, 1080)
        self.assertAlmostEqual(cw / ch, 480 / 832, places=2)  # 目标宽高比（±半像素）

    def test_cover_centered(self):
        # 中心对齐：左右留白相等（±1px）
        x, y, cw, ch = VT.fit_crop(1000, 1000, 480, 832, "cover")
        self.assertLessEqual(abs((1000 - cw) // 2 - x), 1)
        self.assertLessEqual(abs((1000 - ch) // 2 - y), 1)

    def test_cover_identity_when_aspect_matches(self):
        self.assertEqual(VT.fit_crop(480, 832, 480, 832, "cover"),
                         (0, 0, 480, 832))
        # 同比例的大图：整帧都要（不留边不裁）
        self.assertEqual(VT.fit_crop(960, 1664, 480, 832, "cover"),
                         (0, 0, 960, 1664))

    def test_cover_portrait_to_landscape(self):
        # 9:16 → 16:9（480×832 → 832×480）：横向铺满后取中间横条
        x, y, cw, ch = VT.fit_crop(480, 832, 832, 480, "cover")
        self.assertEqual((x, y, cw, ch), (0, 277, 480, 277))
        self.assertAlmostEqual(cw / ch, 832 / 480, places=2)

    def test_contain_keeps_full_frame(self):
        self.assertEqual(VT.fit_crop(1920, 1080, 480, 832, "contain"),
                         (0, 0, 1920, 1080))
        # contain 的内层尺寸：等比装进画布（1920×1080 → 480×270，上下补黑边）
        self.assertEqual(VT.fit_inner(1920, 1080, 480, 832), (480, 270))
        self.assertEqual(VT.fit_inner(480, 832, 480, 832), (480, 832))

    def test_stretch_is_identity_box(self):
        self.assertEqual(VT.fit_crop(1920, 1080, 480, 832, "stretch"),
                         (0, 0, 1920, 1080))

    def test_no_target_size(self):
        self.assertEqual(VT.fit_crop(640, 360, 0, 0, "cover"), (0, 0, 640, 360))
        self.assertEqual(VT.fit_crop(640, 360, 480, 0, "cover"), (0, 0, 640, 360))
        self.assertEqual(VT.fit_inner(640, 360, 0, 0), (640, 360))

    def test_even_size(self):
        self.assertEqual(VT.even_size(481, 833), (480, 832))
        self.assertEqual(VT.even_size(480, 832), (480, 832))
        self.assertEqual(VT.even_size(0, 0), (0, 0))
        self.assertEqual(VT.even_size(1, 3), (2, 2))


class TestPlanFrames(unittest.TestCase):
    """plan_frames：fps 归一（整数步长丢帧 / 复制帧 / 同 fps 恒等）。"""

    def test_same_fps_identity(self):
        idx, fps = VT.plan_frames(24, 24, 124)
        self.assertEqual(idx, list(range(124)))
        self.assertEqual(fps, 24.0)

    def test_zero_dst_keeps_source(self):
        idx, fps = VT.plan_frames(30, 0, 90)
        self.assertEqual(idx, list(range(90)))
        self.assertEqual(fps, 30.0)

    def test_integer_step_down(self):
        # 30 → 15：整数步长 2（真正丢帧），输出 fps 恰好 15
        idx, fps = VT.plan_frames(30, 15, 90)
        self.assertEqual(idx, list(range(0, 90, 2)))
        self.assertEqual(fps, 15.0)
        # 48 → 24（H3 常见的 48fps 素材）
        idx, fps = VT.plan_frames(48, 24, 100)
        self.assertEqual(idx, list(range(0, 100, 2)))
        self.assertEqual(fps, 24.0)

    def test_non_integer_ratio_30_to_24(self):
        # 30 → 24 不是整数倍：按时间轴取整映射，每 5 帧丢 1 帧，输出 fps = 24
        idx, fps = VT.plan_frames(30, 24, 300)
        self.assertEqual(fps, 24.0)
        self.assertEqual(len(idx), 240)
        self.assertEqual(idx[0], 0)
        self.assertEqual(idx[-1], 299)          # 末帧保留（不丢尾）
        self.assertEqual(idx, sorted(idx))       # 单调不减
        self.assertEqual(len(set(idx)), len(idx))  # 降帧不应有重复
        gaps = [b - a for a, b in zip(idx, idx[1:])]
        self.assertLessEqual(max(gaps), 2)       # 只丢 1 帧/次
        self.assertGreaterEqual(min(gaps), 1)

    def test_30_to_24_at_contract_length(self):
        # 124 帧 30fps → 24fps：99 帧左右（后续 align_17n5 会再下取到 90）
        idx, fps = VT.plan_frames(30, 24, 124)
        self.assertEqual(fps, 24.0)
        self.assertEqual(len(idx), round(124 * 24 / 30))
        self.assertEqual(VT.align_17n5(len(idx), 0), 90)

    def test_upsample_duplicates_frames(self):
        idx, fps = VT.plan_frames(24, 30, 100)
        self.assertEqual(fps, 30.0)
        self.assertEqual(len(idx), 125)
        self.assertEqual(idx, sorted(idx))
        self.assertLess(len(set(idx)), len(idx))  # 复制帧而非插值
        self.assertEqual(idx[-1], 99)

    def test_empty(self):
        self.assertEqual(VT.plan_frames(24, 24, 0)[0], [])


class TestAudioSpan(unittest.TestCase):
    """audio_slice_span：音轨按保留帧窗截取（与视频严格等长）。"""

    def test_length_matches_video(self):
        off, cnt = VT.audio_slice_span(124, 24, 0, 24)
        self.assertEqual(off, 0)
        self.assertEqual(cnt, round(124 / 24 * 32000))
        # 与视频时长一致（±1 采样）
        self.assertLessEqual(abs(cnt / 32000 - 124 / 24), 1e-4)

    def test_start_offset(self):
        off, cnt = VT.audio_slice_span(124, 24, 24, 24)
        self.assertEqual(off, 32000)             # start=24 帧 @24fps = 1s
        self.assertEqual(cnt, round(124 / 24 * 32000))

    def test_unknown_src_fps_no_offset(self):
        off, _ = VT.audio_slice_span(124, 24, 24, 0)
        self.assertEqual(off, 0)


class TestOperatorValve(unittest.TestCase):
    """算子级穿透：max_frames 真的进到算子、截断后帧窗/音轨同步收缩。

    用假帧（只需 `.size`）+ width=height=0 + strip_audio=1 ⇒ 不碰 PIL/numpy/ffmpeg，
    仍能锁住「主算子传参 → 对齐 → ValueError 提示」这条链。
    """

    class _Frame:
        def __init__(self, size=(480, 832)):
            self.size = size

    def _run(self, n, **kw):
        args = dict(video={"frames": [self._Frame() for _ in range(n)],
                           "fps": 24},
                    start=0, end=0, fps=24, width=0, height=0, fit="cover",
                    align_frames="17n+5", min_frames=125, max_frames=0,
                    max_duration=0, strip_audio=1)
        args.update(kw)
        return VT._op_video_trim(**args)

    def test_valve_truncates_frames(self):
        self.assertEqual(self._run(141, max_frames=124)["num_frames"], 124)
        self.assertEqual(self._run(148, max_frames=124)["num_frames"], 124)
        self.assertEqual(self._run(124, max_frames=124)["num_frames"], 124)
        # 帧窗（audio_slice_span / video 对象帧数）随截断一起收缩
        out = self._run(141, max_frames=124)
        self.assertEqual(len(out["video"]["frames"]), 124)

    def test_no_valve_by_default(self):
        self.assertEqual(self._run(141)["num_frames"], 141)
        self.assertEqual(self._run(141, max_frames=0)["num_frames"], 141)
        self.assertEqual(self._run(148)["num_frames"], 141)  # 旧行为：对齐到 141

    def test_conflict_raises_with_hint(self):
        with self.assertRaises(ValueError) as ctx:
            self._run(141, min_frames=125, max_frames=107)
        self.assertIn("max_frames 与 min_frames 冲突", str(ctx.exception))

    def test_align_none_still_caps(self):
        self.assertEqual(self._run(141, align_frames="none", max_frames=124)
                         ["num_frames"], 124)
        self.assertEqual(self._run(120, align_frames="none", max_frames=124)
                         ["num_frames"], 120)

    def test_declared_and_signature(self):
        """声明端口 ↔ 函数签名必须同时有 max_frames（否则引擎会静默丢参）。"""
        self.assertIn('"max_frames": "INT"', FAMILY.read_text())
        param = inspect.signature(VT._op_video_trim).parameters.get("max_frames")
        self.assertIsNotNone(param, "_op_video_trim 必须有 max_frames 形参")
        self.assertEqual(param.default, 0)


class TestImportDiscipline(unittest.TestCase):
    """模块级只准标准库：PIL/numpy/torch/app 必须函数内延迟 import。"""

    def test_no_heavy_modules_at_import_time(self):
        for mod in ("app", "torch", "PIL", "numpy", "imageio"):
            self.assertNotIn(mod, sys.modules,
                             f"{mod} 被 video_trim 顶层 import 了——"
                             f"非服务端环境（单测/CI）会直接炸")

    def test_no_app_import_in_source(self):
        src = FAMILY.read_text()
        for line in src.splitlines():
            if line[:1] in (" ", "\t"):
                continue  # 缩进行 = 函数内（延迟 import 的正确位置）
            if line.startswith(("from app", "import app")):
                self.fail(f"顶层出现 app import：{line!r}（必须放到函数内）")
        self.assertIn('OP_FAMILY = "video_trim"', src)
        self.assertIn("_VersionedRegistry(registry, OP_VERSION)", src)


class TestSharpAndColor(unittest.TestCase):
    """多轮接力三件套：清晰度选点 / 色彩迁移 / 参数互斥。PIL/numpy 可用才跑。"""

    def setUp(self):
        try:
            import numpy  # noqa: F401
            from PIL import Image  # noqa: F401
        except ImportError:
            self.skipTest("PIL/numpy 不可用（零依赖环境）")

    @staticmethod
    def _frame(color, noise=0):
        import numpy as np
        from PIL import Image

        arr = np.full((64, 64, 3), color, dtype=np.uint8)
        if noise:
            rng = np.random.default_rng(7)
            arr = arr + rng.integers(-noise, noise + 1, arr.shape).astype(np.uint8)
        return Image.fromarray(arr, "RGB")

    def test_sharpness_prefers_texture_over_flat(self):
        """带纹理/噪声的帧 Laplacian 方差显著高于平色帧，模糊帧显著偏低。"""
        flat = VT.sharpness_score(self._frame(128))
        textured = VT.sharpness_score(self._frame(128, noise=40))
        self.assertGreater(textured, flat * 10,
                           "纹理帧清晰度应远高于平色帧")

    def test_pick_sharp_index_returns_tail_window_member(self):
        frames = [self._frame(100), self._frame(128, noise=30),
                  self._frame(128), self._frame(128)]
        idx = VT.pick_sharp_index(frames, 3)   # 窗口=末尾 3 帧，第 2 帧最清晰
        self.assertEqual(idx, 1)
        self.assertEqual(VT.pick_sharp_index(frames, 99), 1)
        self.assertEqual(VT.pick_sharp_index(frames, 1), 3)  # 窗口 1 = 末帧自身

    def test_color_match_lowfreq_aligns_tone_keeps_detail(self):
        """输出取 ref 的低频基调 + src 的细节：整体均值靠近 ref，方差保留。"""
        import numpy as np

        src = self._frame(200, noise=25)   # 亮色细节帧
        ref = self._frame(80)              # 暗基准帧
        out = np.asarray(VT.color_match_lowfreq(src, ref), dtype=np.float32)
        self.assertAlmostEqual(float(out.mean()), 80.0, delta=15.0,
                               msg="输出基调应靠近 ref（暗）")
        arr_src = np.asarray(src, dtype=np.float32)
        self.assertGreater(float(out.std()), float(arr_src.std()) * 0.5,
                           msg="输出应保留 src 的细节方差")

    def test_color_match_size_mismatch_resizes_ref(self):
        from PIL import Image

        src = self._frame(120)
        ref = self._frame(60).resize((32, 16), Image.NEAREST)
        out = VT.color_match_lowfreq(src, ref)
        self.assertEqual(out.size, src.size)

    def test_tail_param_mutual_exclusion(self):
        """tail_seconds 与 tail_frames 同时给必须报错（防歧义）。"""
        with self.assertRaises(ValueError):
            VT._op_video_trim(video=None, path="", tail_seconds=3.0, tail_frames=10)

    def test_tail_explicit_end_conflict(self):
        with self.assertRaises(ValueError):
            VT._op_video_trim(video=None, path="", tail_seconds=3.0, end=50)

    def test_declared_ports_match_signature(self):
        """声明端口 ↔ 函数签名必须同时有新参数（否则服务端静默丢参）。"""
        src = FAMILY.read_text()
        for port, sig in (("tail_seconds", "tail_seconds"),
                          ("tail_frames", "tail_frames"),
                          ("sharp_search", "sharp_search"),
                          ("cut_mode", "cut_mode"),
                          ("color_ref", "color_ref")):
            self.assertIn(f'"{port}"', src)
            self.assertIsNotNone(
                inspect.signature(VT._op_video_trim).parameters.get(sig),
                f"_op_video_trim 必须有 {sig} 形参")
        self.assertIn('"last_frame": "IMAGE"', src)
        self.assertIn('"cut_index": "INT"', src)


if __name__ == "__main__":
    print(f"测试对象：{FAMILY}  (OP_VERSION={VT.OP_VERSION})")
    unittest.main(verbosity=2, argv=[sys.argv[0]] + sys.argv[1:])

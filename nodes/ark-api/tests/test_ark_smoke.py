"""方舟 SDK 冒烟测试：不发真实请求，验证请求构造、本地预校验与错误映射。

运行：python3 nodes/ark-api/tests/test_ark_smoke.py   （在仓库根目录）
"""
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "seedance-video-generate"))

import ark_api as ark  # noqa: E402


class FakeResp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status = status
        self.headers = {"Content-Type": "application/json"}

    def read(self):
        return json.dumps(self._payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def client():
    return ark.ArkClient("test-key")


class TestSeries(unittest.TestCase):
    def test_seedance_series(self):
        self.assertEqual(ark.seedance_series("doubao-seedance-2-6-261215"), "2.6")
        self.assertEqual(ark.seedance_series("doubao-seedance-2-6-flash-261215"), "2.6-flash")
        self.assertEqual(ark.seedance_series("doubao-seedance-2-5-flash-261115"), "2.5-flash")
        self.assertEqual(ark.seedance_series("doubao-seedance-2-0-fast-260128"), "2.0-fast")
        self.assertEqual(ark.seedance_series("doubao-seedance-2-0-260128"), "2.0")
        self.assertEqual(ark.seedance_series("doubao-seedance-1-0-pro-fast-251015"), "1.0")
        self.assertIsNone(ark.seedance_series("doubao-seedream-5-5-261028"))

    def test_seedream_series(self):
        self.assertEqual(ark.seedream_series("doubao-seedream-5-5-261028"), "5.5")
        self.assertEqual(ark.seedream_series("doubao-seedream-5-0-pro-260628"), "5.0-pro")
        self.assertEqual(ark.seedream_series("doubao-seedream-5-0-flash-260915"), "5.0-flash")
        self.assertEqual(ark.seedream_series("doubao-seedream-4-0-20260415"), "4.0")


class TestMedia(unittest.TestCase):
    def test_url_passthrough(self):
        cli = client()
        for s in ("https://x/y.png", "http://x/y.mp4", "asset://abc", "data:image/png;base64,AA"):
            self.assertEqual(cli.media_url(s, "image"), s)

    def test_local_image_to_data_uri(self):
        cli = client()
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(b"\x89PNG\r\n")
            p = f.name
        try:
            out = cli.media_url(p, "image")
            self.assertTrue(out.startswith("data:image/png;base64,"))
        finally:
            os.unlink(p)

    def test_local_video_rejected(self):
        cli = client()
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(b"\x00")
            p = f.name
        try:
            with self.assertRaises(ark.ArkError) as cm:
                cli.media_url(p, "video")
            self.assertIn("不支持本地文件", str(cm.exception))
        finally:
            os.unlink(p)

    def test_missing_file(self):
        with self.assertRaises(ark.ArkError):
            client().media_url("/nonexistent/xx.png", "image")


class TestVideoPayload(unittest.TestCase):
    def setUp(self):
        self.cli = client()
        self.model = "doubao-seedance-2-6-261215"

    def test_t2v_minimal(self):
        p = ark.build_video_payload(self.cli, self.model, "一只猫")
        self.assertEqual(p["model"], self.model)
        self.assertEqual(p["content"], [{"type": "text", "text": "一只猫"}])
        self.assertNotIn("ratio", p)

    def test_frames_and_refs_are_exclusive(self):
        with self.assertRaises(ark.ArkError) as cm:
            ark.build_video_payload(self.cli, self.model, "x",
                                    first_frame="https://a.png",
                                    ref_images=["https://b.png"])
        self.assertIn("互斥", str(cm.exception))

    def test_frame_roles(self):
        p = ark.build_video_payload(self.cli, self.model, "x",
                                    first_frame="https://a.png",
                                    last_frame="https://b.png")
        roles = [c.get("role") for c in p["content"] if c["type"] == "image_url"]
        self.assertEqual(roles, ["first_frame", "last_frame"])

    def test_ref_roles(self):
        p = ark.build_video_payload(self.cli, self.model, "x",
                                    ref_images=["https://a.png"],
                                    ref_videos=["https://v.mp4"],
                                    ref_audios=["https://a.wav"])
        roles = {c["type"]: c.get("role") for c in p["content"] if c["type"] != "text"}
        self.assertEqual(roles["image_url"], "reference_image")
        self.assertEqual(roles["video_url"], "reference_video")
        self.assertEqual(roles["audio_url"], "reference_audio")

    def test_ref_count_limits(self):
        with self.assertRaises(ark.ArkError):
            ark.build_video_payload(self.cli, "doubao-seedance-2-0-260128", "x",
                                    ref_images=["https://a.png"] * 10)
        # 2.6 允许 30 张
        p = ark.build_video_payload(self.cli, self.model, "x",
                                    ref_images=["https://a.png"] * 30)
        self.assertEqual(len(p["content"]), 31)

    def test_audio_alone_rules(self):
        with self.assertRaises(ark.ArkError) as cm:
            ark.build_video_payload(self.cli, "doubao-seedance-2-0-260128", "x",
                                    ref_audios=["https://a.wav"])
        self.assertIn("不可单独输入音频", str(cm.exception))
        # 2.6 允许
        ark.build_video_payload(self.cli, self.model, "x", ref_audios=["https://a.wav"])

    def test_duration_and_resolution(self):
        p = ark.build_video_payload(self.cli, self.model, "x", duration="10",
                                    resolution="1080p")
        self.assertEqual(p["duration"], 10)
        self.assertEqual(p["resolution"], "1080p")
        with self.assertRaises(ark.ArkError):
            ark.build_video_payload(self.cli, self.model, "x", duration="99")
        with self.assertRaises(ark.ArkError):
            ark.build_video_payload(self.cli, self.model, "x", duration="abc")
        with self.assertRaises(ark.ArkError):
            ark.build_video_payload(self.cli, "doubao-seedance-2-6-flash-261215", "x",
                                    resolution="4k")
        # -1 智能时长
        self.assertEqual(ark.build_video_payload(self.cli, self.model, "x",
                                                 duration="-1")["duration"], -1)

    def test_ratio_validation(self):
        with self.assertRaises(ark.ArkError):
            ark.build_video_payload(self.cli, self.model, "x", ratio="5:4")

    def test_new_api_params_rejected_on_2_0(self):
        for kw in ({"task_type": "reference"}, {"output_format": "mov"},
                   {"return_last_frame": True}):
            with self.assertRaises(ark.ArkError):
                ark.build_video_payload(self.cli, "doubao-seedance-2-0-260128", "x", **kw)

    def test_task_type_constraints(self):
        # edit 必须有参考视频
        with self.assertRaises(ark.ArkError):
            ark.build_video_payload(self.cli, self.model, "x", task_type="edit")
        # edit 要求 ratio=adaptive + duration=-1
        with self.assertRaises(ark.ArkError):
            ark.build_video_payload(self.cli, self.model, "x", task_type="edit",
                                    ref_videos=["https://v.mp4"], ratio="16:9")
        with self.assertRaises(ark.ArkError):
            ark.build_video_payload(self.cli, self.model, "x", task_type="edit",
                                    ref_videos=["https://v.mp4"], duration="10")
        p = ark.build_video_payload(self.cli, self.model, "x", task_type="edit",
                                    ref_videos=["https://v.mp4"], ratio="adaptive",
                                    duration="-1")
        self.assertEqual(p["omni_reference_task_type"], "edit")

    def test_draft_rules(self):
        with self.assertRaises(ark.ArkError):
            ark.build_video_payload(self.cli, self.model, "x", draft=True)  # 仅 2.5
        p = ark.build_video_payload(self.cli, "doubao-seedance-2-5-260628", "x", draft=True)
        self.assertTrue(p["draft"])
        self.assertEqual(p["resolution"], "480p")
        with self.assertRaises(ark.ArkError):
            ark.build_video_payload(self.cli, "doubao-seedance-2-5-260628", "x",
                                    draft=True, resolution="1080p")

    def test_priority_and_expires(self):
        p = ark.build_video_payload(self.cli, self.model, "x", priority="5",
                                    execution_expires_after="7200")
        self.assertEqual(p["priority"], 5)
        self.assertEqual(p["execution_expires_after"], 7200)
        with self.assertRaises(ark.ArkError):
            ark.build_video_payload(self.cli, self.model, "x", priority="99")
        with self.assertRaises(ark.ArkError):
            ark.build_video_payload(self.cli, self.model, "x",
                                    execution_expires_after="10")

    def test_unknown_model(self):
        with self.assertRaises(ark.ArkError):
            ark.build_video_payload(self.cli, "doubao-seedream-5-5-261028", "x")

    def test_empty_prompt_rejected(self):
        with self.assertRaises(ark.ArkError):
            ark.build_video_payload(self.cli, self.model, "   ")


class TestImagePayload(unittest.TestCase):
    def setUp(self):
        self.cli = client()
        self.m55 = "doubao-seedream-5-5-261028"
        self.m40 = "doubao-seedream-4-0-20260415"

    def test_t2i_minimal(self):
        p = ark.build_image_payload(self.cli, self.m55, "一只猫")
        self.assertEqual(p, {"model": self.m55, "prompt": "一只猫"})

    def test_ref_image_limit(self):
        with self.assertRaises(ark.ArkError):
            ark.build_image_payload(self.cli, self.m55, "x",
                                    images=["https://a.png"] * 11)
        p = ark.build_image_payload(self.cli, self.m40, "x",
                                    images=["https://a.png"] * 14)
        self.assertEqual(len(p["image"]), 14)

    def test_size_validation(self):
        self.assertEqual(ark.build_image_payload(self.cli, self.m55, "x", size="2K")["size"], "2K")
        self.assertEqual(ark.build_image_payload(self.cli, self.m55, "x",
                                                 size="2880x1440")["size"], "2880x1440")
        with self.assertRaises(ark.ArkError):   # 像素太小
            ark.build_image_payload(self.cli, self.m55, "x", size="512x512")
        with self.assertRaises(ark.ArkError):   # 5.0 上限更小
            ark.build_image_payload(self.cli, "doubao-seedream-5-0-pro-260628", "x",
                                    size="2880x2880")
        with self.assertRaises(ark.ArkError):   # 非法格式
            ark.build_image_payload(self.cli, self.m55, "x", size="big")

    def test_background_and_format(self):
        p = ark.build_image_payload(self.cli, self.m55, "x", background="transparent",
                                    output_format="png")
        self.assertEqual(p["background"], "transparent")
        with self.assertRaises(ark.ArkError):   # jpeg 无透明通道
            ark.build_image_payload(self.cli, self.m55, "x", background="transparent",
                                    output_format="jpeg")
        with self.assertRaises(ark.ArkError):   # 4.0 不支持
            ark.build_image_payload(self.cli, self.m40, "x", background="transparent")

    def test_sequential_only_4_0(self):
        with self.assertRaises(ark.ArkError):
            ark.build_image_payload(self.cli, self.m55, "x", sequential=True)
        p = ark.build_image_payload(self.cli, self.m40, "x", sequential=True, max_images="5")
        self.assertEqual(p["sequential_image_generation"], "auto")
        self.assertEqual(p["sequential_image_generation_options"]["max_images"], 5)
        with self.assertRaises(ark.ArkError):   # 参考图 + 组图 ≤ 15
            ark.build_image_payload(self.cli, self.m40, "x", sequential=True,
                                    images=["https://a.png"] * 10, max_images="10")

    def test_layer_decomposition(self):
        p = ark.build_image_payload(self.cli, self.m55, "", images=["https://a.png"],
                                    layer_decomposition=True, layer_max_images="40",
                                    text_recognition=True)
        self.assertTrue(p["layer_decomposition"])
        self.assertEqual(p["layer_decomposition_options"],
                         {"max_images": 40, "text_recognition": True})
        with self.assertRaises(ark.ArkError):   # 必须恰好 1 张
            ark.build_image_payload(self.cli, self.m55, "", images=["https://a.png"] * 2,
                                    layer_decomposition=True)
        with self.assertRaises(ark.ArkError):   # 4.0 不支持
            ark.build_image_payload(self.cli, self.m40, "", images=["https://a.png"],
                                    layer_decomposition=True)
        with self.assertRaises(ark.ArkError):   # 5.0 不支持 OCR
            ark.build_image_payload(self.cli, "doubao-seedream-5-0-pro-260628", "",
                                    images=["https://a.png"], layer_decomposition=True,
                                    text_recognition=True)
        with self.assertRaises(ark.ArkError):   # 图层场景不支持 background
            ark.build_image_payload(self.cli, self.m55, "", images=["https://a.png"],
                                    layer_decomposition=True, background="transparent")

    def test_layer_size_tiers_only(self):
        with self.assertRaises(ark.ArkError):
            ark.build_image_payload(self.cli, self.m55, "", images=["https://a.png"],
                                    layer_decomposition=True, size="2880x1440")
        self.assertEqual(ark.build_image_payload(self.cli, self.m55, "",
                                                 images=["https://a.png"],
                                                 layer_decomposition=True,
                                                 size="auto")["size"], "auto")


class TestAudioPayload(unittest.TestCase):
    def test_minimal(self):
        p = ark.build_audio_payload(client(), "doubao-seed-audio-1-5-261128", "你好")
        self.assertEqual(p, {"model": "doubao-seed-audio-1-5-261128",
                             "content": [{"type": "text", "text": "你好"}]})

    def test_only_confirmed_params(self):
        p = ark.build_audio_payload(client(), "doubao-seed-audio-1-5-261128", "你好",
                                    duration="5", watermark=False, output_format="wav")
        self.assertEqual(set(p) - {"model", "content"},
                         {"duration", "watermark", "output_format"})
        self.assertEqual(p["duration"], 5)
        self.assertIs(p["watermark"], False)

    def test_wrong_model(self):
        with self.assertRaises(ark.ArkError):
            ark.build_audio_payload(client(), "doubao-seedance-2-6-261215", "x")

    def test_empty_everything(self):
        with self.assertRaises(ark.ArkError):
            ark.build_audio_payload(client(), "doubao-seed-audio-1-5-261128", "")


class TestExtract(unittest.TestCase):
    def test_task_outputs(self):
        t = {"content": {"video_url": "https://v.mp4", "last_frame_url": "https://l.jpg"}}
        o = ark.extract_task_outputs(t)
        self.assertEqual(o["video_url"], "https://v.mp4")
        self.assertEqual(o["last_frame_url"], "https://l.jpg")

    def test_task_outputs_audio_array(self):
        t = {"content": {"audios": [{"url": "https://a.wav"}]}}
        self.assertEqual(ark.extract_task_outputs(t)["audio_url"], "https://a.wav")

    def test_image_outputs(self):
        resp = {"data": [{"url": "https://i.png", "size": "2048x2048", "z_index": 0}]}
        items = ark.extract_image_outputs(resp)
        self.assertEqual(items[0]["url"], "https://i.png")
        self.assertEqual(items[0]["z_index"], 0)


class TestErrors(unittest.TestCase):
    def test_error_mapping(self):
        payload = {"error": {"code": "ModelNotOpen", "message": "not activated. Request id: abc123",
                             "param": "", "type": "Not Found"}}
        with self.assertRaises(ark.ArkError) as cm:
            ark.ArkClient._raise(payload, 404)
        e = cm.exception
        self.assertTrue(e.is_model_not_open)
        self.assertEqual(e.request_id, "abc123")
        self.assertIn("未开通", str(e))

    def test_ok_payload(self):
        self.assertEqual(ark.ArkClient._raise({"id": "x"}, 200), {"id": "x"})

    def test_missing_key(self):
        with self.assertRaises(ark.ArkError):
            ark.ArkClient("")


class TestTaskFlow(unittest.TestCase):
    def test_create_and_wait(self):
        cli = client()
        seq = [{"id": "cgt-1"}, {"id": "cgt-1", "status": "running"},
               {"id": "cgt-1", "status": "succeeded",
                "content": {"video_url": "https://v.mp4"}}]
        with mock.patch.object(ark.urllib.request, "urlopen",
                               side_effect=[FakeResp(seq[0]), FakeResp(seq[1]),
                                            FakeResp(seq[2])]):
            tid = cli.task_create({"model": "m", "content": []})
            self.assertEqual(tid, "cgt-1")
            task = cli.task_wait(tid, poll_interval=1, timeout=30)
        self.assertEqual(task["status"], "succeeded")

    def test_wait_failed(self):
        cli = client()
        with mock.patch.object(ark.urllib.request, "urlopen",
                               return_value=FakeResp({"status": "failed",
                                                      "error": {"code": "X", "message": "boom"}})):
            with self.assertRaises(ark.ArkError) as cm:
                cli.task_wait("cgt-1", poll_interval=1, timeout=30)
        self.assertIn("boom", str(cm.exception))

    def test_wait_interrupted(self):
        cli = client()
        with mock.patch.object(ark.urllib.request, "urlopen",
                               return_value=FakeResp({"status": "queued"})):
            with self.assertRaises(ark.ArkTaskInterrupted) as cm:
                cli.task_wait("cgt-1", poll_interval=1, timeout=30,
                              stop_check=lambda: True)
        self.assertEqual(cm.exception.task_id, "cgt-1")

    def test_wait_timeout(self):
        cli = client()
        with mock.patch.object(ark.urllib.request, "urlopen",
                               return_value=FakeResp({"status": "running"})):
            with self.assertRaises(ark.ArkTaskTimeout):
                cli.task_wait("cgt-1", poll_interval=1, timeout=0)

    def test_cancel_only_queued_semantics(self):
        cli = client()
        with mock.patch.object(ark.urllib.request, "urlopen",
                               return_value=FakeResp({})) as m:
            cli.task_cancel("cgt-1")
        req = m.call_args[0][0]
        self.assertEqual(req.get_method(), "DELETE")
        self.assertIn("/contents/generations/tasks/cgt-1", req.full_url)

    def test_http_error_body(self):
        cli = client()
        err = urllib.error.HTTPError(
            "https://x", 404, "Not Found", {},
            __import__("io").BytesIO(json.dumps(
                {"error": {"code": "ModelNotOpen", "message": "nope"}}).encode()))
        with mock.patch.object(ark.urllib.request, "urlopen", side_effect=err):
            with self.assertRaises(ark.ArkError) as cm:
                cli.task_get("cgt-1")
        self.assertTrue(cm.exception.is_model_not_open)


class TestMisc(unittest.TestCase):
    def test_split_list(self):
        self.assertEqual(ark.split_list(""), [])
        self.assertEqual(ark.split_list("a, b\nc;d"), ["a", "b", "c", "d"])
        self.assertEqual(ark.split_list('["x","y"]'), ["x", "y"])

    def test_append_task_log(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "sub", ".ark_tasks.jsonl")
            ark.append_task_log(p, {"task_id": "cgt-1", "event": "submitted"})
            ark.append_task_log(p, {"task_id": "cgt-2", "event": "submitted"})
            lines = open(p, encoding="utf-8").read().strip().split("\n")
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0])["task_id"], "cgt-1")

    def test_request_body_limit(self):
        cli = client()
        big = {"model": "m", "content": [{"type": "text", "text": "x" * (65 * 1024 * 1024)}]}
        with self.assertRaises(ark.ArkError) as cm:
            cli.task_create(big)
        self.assertIn("64MB", str(cm.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)

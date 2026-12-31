"""SDK 冒烟测试：不发真实请求，验证请求构造与官方校验规则（cli/src/video/v2.ts 对齐）。

运行：python3 tests/test_sdk_smoke.py   （在仓库根目录）
"""
import json
import os
import sys
import tempfile
import urllib.error
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "mm-video-generate"))

import minimax_api as mm  # noqa: E402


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
    return mm.MinimaxClient("sk-test", region="cn")


def captured_post(cli, payload):
    """monkeypatch urlopen，捕获提交 payload 并返回假 task_id 响应。"""
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        seen["body"] = json.loads(req.data.decode("utf-8")) if req.data else None
        return FakeResp({"task_id": "t1"})

    with mock.patch("urllib.request.urlopen", fake_urlopen):
        task_id = cli.video_generate_v2(**payload)
    return task_id, seen


def expect_err(fn, frag):
    try:
        fn()
    except mm.MinimaxError as e:
        assert frag in str(e), "期望错误含 %r，实际: %s" % (frag, e)
        return
    raise AssertionError("期望抛出含 %r 的 MinimaxError" % frag)


def test_text_only_defaults():
    tid, seen = captured_post(client(), {"prompt": "一只橘猫"})
    assert tid == "t1"
    body = seen["body"]
    assert seen["url"].endswith("/v2/video_generation")
    assert body["model"] == "MiniMax-H3"
    assert body["ratio"] == "16:9"          # 纯文本默认具体比例
    assert body["resolution"] == "768P"
    assert body["duration"] == 5
    assert body["content"][0] == {"type": "text", "text": "一只橘猫"}


def test_frame_mode_adaptive():
    tid, seen = captured_post(client(), {"prompt": "p", "first_frame": "https://x/a.jpg"})
    assert seen["body"]["ratio"] == "adaptive"
    img = [c for c in seen["body"]["content"] if c["type"] == "image_url"][0]
    assert img["role"] == "first_frame" and img["image_url"]["url"] == "https://x/a.jpg"


def test_validation_rules():
    cli = client()
    expect_err(lambda: cli.video_generate_v2(""), "prompt 不能为空")
    expect_err(lambda: cli.video_generate_v2("x" * 7001), "7000")
    expect_err(lambda: cli.video_generate_v2("p", duration=3), "4~15")
    expect_err(lambda: cli.video_generate_v2("p", resolution="1080P"), "768P")
    expect_err(lambda: cli.video_generate_v2("p", ratio="18:9"), "ratio 仅支持")
    # 帧与参考互斥
    expect_err(lambda: cli.video_generate_v2("p", first_frame="https://x/a.jpg",
                                             reference_images=["https://x/b.jpg"]), "不可混用")
    # 参考音频需搭配
    expect_err(lambda: cli.video_generate_v2("p", reference_audios=["https://x/a.mp3"]), "搭配")
    # 数量上限
    expect_err(lambda: cli.video_generate_v2("p", reference_images=["https://x/%d.jpg" % i for i in range(10)]),
               "最多 9 张")
    expect_err(lambda: cli.video_generate_v2("p", reference_videos=["https://x/%d.mp4" % i for i in range(4)]),
               "最多 3 个")


def test_media_url_mime():
    cli = client()
    with tempfile.TemporaryDirectory() as td:
        gif = os.path.join(td, "x.gif")
        open(gif, "wb").close()
        expect_err(lambda: cli.media_url(gif, "image"), "不支持的 image 格式")
        # 本地文件不存在
        expect_err(lambda: cli.media_url("/nonexistent/a.png", "image"), "不存在")
    # data URI 透传
    assert cli.media_url("data:image/png;base64,AAA", "image").startswith("data:")
    assert cli.media_url("mm_file://f1", "image") == "mm_file://f1"


def test_oversize_auto_upload():
    cli = client()
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "big.png")
        # 临时把上限调小，模拟超 30MB
        old = mm.MEDIA_SIZE_LIMITS["image"]
        mm.MEDIA_SIZE_LIMITS["image"] = 8
        try:
            with open(p, "wb") as f:
                f.write(b"0" * 100)
            def fake_upload(path, purpose="file_input"):
                assert os.path.isfile(path)
                return "fid123"
            with mock.patch.object(cli, "file_upload", fake_upload):
                url = cli.media_url(p, "image")
            assert url == "mm_file://fid123", url
        finally:
            mm.MEDIA_SIZE_LIMITS["image"] = old


def test_v1_flow():
    cli = client()
    def fake_urlopen(req, timeout=None):
        url = req.full_url
        if url.endswith("/v1/video_generation"):
            return FakeResp({"task_id": "tv1"})
        if "/v1/query/video_generation" in url:
            return FakeResp({"status": "Success", "file_id": "f9"})
        if "/v1/files/retrieve" in url:
            return FakeResp({"file": {"download_url": "https://cdn/v.mp4"}})
        raise urllib.error.URLError(url)

    with mock.patch("urllib.request.urlopen", fake_urlopen):
        tid = cli.video_generate_v1("cat", "MiniMax-Hailuo-02", duration=6, resolution="768P")
        resp = cli.video_query_v1(tid)
        url = cli.file_retrieve(resp["file_id"])
    assert url == "https://cdn/v.mp4"


def test_error_hint():
    cli = client()
    def fake_urlopen(req, timeout=None):
        return FakeResp({"base_resp": {"status_code": 2013, "status_msg": "not supported"}}, status=400)
    with mock.patch("urllib.request.urlopen", fake_urlopen):
        expect_err(lambda: cli.video_generate_v2("p"), "参数不合法")


def test_tts_nested_payload():
    """TTS 默认发嵌套 voice_setting/audio_setting（订阅 key 网关只认这种结构）。"""
    cli = client()
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["body"] = json.loads(req.data.decode("utf-8"))
        return FakeResp({"data": {"audio": "494433"}})

    with mock.patch("urllib.request.urlopen", fake_urlopen):
        data = cli.tts("你好", voice_id="female-shaonv", emotion="happy",
                       language_boost="zh")
    assert data == bytes.fromhex("494433")
    b = seen["body"]
    assert b["voice_setting"]["voice_id"] == "female-shaonv"
    assert b["voice_setting"]["emotion"] == "happy"
    assert b["audio_setting"]["format"] == "mp3"
    assert b["audio_setting"]["sample_rate"] == 32000
    assert b["language_boost"] == "zh"
    assert "voice_id" not in b, "嵌套结构顶层不应再带平铺字段"


def test_tts_flat_fallback():
    """嵌套被拒（参数类错误）时回退平铺；只发两次请求。"""
    cli = client()
    calls = []

    def fake_urlopen(req, timeout=None):
        body = json.loads(req.data.decode("utf-8"))
        calls.append(body)
        if "voice_setting" in body:
            return FakeResp({"base_resp": {"status_code": 2013,
                                           "status_msg": "invalid params, empty field"}},
                            status=400)
        return FakeResp({"data": {"audio": "494433"}})

    with mock.patch("urllib.request.urlopen", fake_urlopen):
        data = cli.tts("hi")
    assert len(calls) == 2, calls
    assert "voice_setting" in calls[0] and "voice_id" in calls[1]
    assert data == bytes.fromhex("494433")


def test_tts_no_retry_on_auth():
    """鉴权/计费类错误不回退重试（避免重复请求）。"""
    cli = client()
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append(1)
        return FakeResp({"base_resp": {"status_code": 1004, "status_msg": "auth fail"}},
                        status=401)

    with mock.patch("urllib.request.urlopen", fake_urlopen):
        expect_err(lambda: cli.tts("hi"), "鉴权")
    assert len(calls) == 1, calls


def test_stt_model_fallback():
    """STT 默认 asr-1.0；报 invalid model 时按候选列表回退。"""
    cli = client()
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "a.mp3")
        open(p, "wb").write(b"0")
        seen = []

        def fake_urlopen(req, timeout=None):
            body = req.data.decode("utf-8", "replace")
            seen.append(body)
            if "asr-1.0" in body:
                return FakeResp({"error": {"type": "bad_request_error",
                                           "message": 'invalid params, invalid model "asr-1.0", '
                                                      'must be one of speech-02-stt'}},
                                status=400)
            return FakeResp({"text": "ok"})

        with mock.patch("urllib.request.urlopen", fake_urlopen):
            r = cli.stt(p)
    assert r["text"] == "ok"
    assert len(seen) == 2, seen


def test_upload_purpose_hint():
    """purpose 被拒时给出可选值提示（不自动换 purpose）。"""
    cli = client()
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "a.png")
        open(p, "wb").write(b"0")

        def fake_urlopen(req, timeout=None):
            return FakeResp({"base_resp": {"status_code": 2013,
                                           "status_msg": "invalid params, invalid file purpose"}},
                            status=400)

        with mock.patch("urllib.request.urlopen", fake_urlopen):
            expect_err(lambda: cli.file_upload(p), "retrieval")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS %s" % fn.__name__)
    print("全部通过：%d 个用例" % len(fns))

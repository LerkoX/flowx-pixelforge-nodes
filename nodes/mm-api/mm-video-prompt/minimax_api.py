"""MiniMax 官方开放平台 API 客户端内核（纯 Python 标准库，零第三方依赖）。

事实来源（2026-12 核实，勿凭记忆改动字段名）：
- MiniMax-AI/MiniMax-MCP   minimax_mcp/client.py + server.py（v1 端点/base_resp/错误码）
- MiniMax-AI/cli           src/client/endpoints.ts + src/video/v2.ts + src/types/api.ts
                           + src/utils/media.ts + src/files/upload.ts + src/sdk/speech
- MiniMax-AI/cli           skill/h3-video/references/h3-video.md（H3 媒体规格/轮询纪律）

双区域：cn -> https://api.minimaxi.com / global -> https://api.minimax.io，
api_key 与 host 必须同区域；region="auto" 时鉴权类失败自动换区重试一次。

错误处理：v1 式 base_resp.status_code + v2 式 error{code,message} 统一映射为
MinimaxError（附排查提示），节点层直接展示。
"""

import base64
import json
import mimetypes
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

# ---------------------------------------------------------------- 常量

GLOBAL_HOST = "https://api.minimax.io"
CN_HOST = "https://api.minimaxi.com"

VIDEO_V2_MODEL = "MiniMax-H3"
IMAGE_H3_MODEL = "MiniMax-H3-Image"
IMAGE_V1_MODEL = "image-01"
TTS_DEFAULT_MODEL = "speech-2.8-hd"
# 2026-12-31 真机实测（订阅/TokenPlan key）：STT 只开放 asr-1.0，speech-02-stt 报
# `invalid model ... must be one of asr-1.0`；故默认改 asr-1.0，失败时按 STT_FALLBACK_MODELS 回退。
STT_DEFAULT_MODEL = "asr-1.0"
STT_FALLBACK_MODELS = ("speech-02-stt", "speech-2.8-stt")

# 上传用途：通用 file_input 在部分订阅 key 上不可用（只开放 retrieval/fine-tune/voice_clone
# 且限制扩展名），节点默认仍用 file_input，报错时给出可选值提示。
UPLOAD_DEFAULT_PURPOSE = "file_input"
UPLOAD_KNOWN_PURPOSES = ("file_input", "retrieval", "fine-tune", "voice_clone", "t2a_async")

# v2 (MiniMax-H3) 请求约束 —— cli/src/video/v2.ts
VIDEO_V2_RESOLUTIONS = ("768P", "2K")
VIDEO_V2_RATIOS = ("adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16")
VIDEO_V2_DURATION_RANGE = (4, 15)
VIDEO_V2_TEXT_MAX = 7000
V2_MAX_FIRST_FRAMES = 1
V2_MAX_LAST_FRAMES = 1
V2_MAX_REFERENCE_IMAGES = 9
V2_MAX_REFERENCE_VIDEOS = 3
V2_MAX_REFERENCE_AUDIOS = 3
V2_MAX_TOTAL_REFERENCES = 12  # 图+视频+音频混合总数（官方 skill）

# H3-Image —— cli/src/image/h3.ts + MCP server.py
IMAGE_H3_MAX_REFERENCE_IMAGES = 16
IMAGE_H3_AREAS = ("1K", "2K", "4K")

# 媒体体积上限（data URI 时）—— cli/src/utils/media.ts
MEDIA_SIZE_LIMITS = {
    "image": 30 * 1024 * 1024,
    "video": 50 * 1024 * 1024,
    "audio": 15 * 1024 * 1024,
}
MAX_REQUEST_BODY_BYTES = 64 * 1024 * 1024

# 本地文件 mime 白名单（与官方一致）
MEDIA_MIME = {
    "image": {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"},
    "video": {".mp4": "video/mp4", ".mov": "video/quicktime"},
    "audio": {".mp3": "audio/mp3", ".wav": "audio/wav"},
}

# 轮询纪律（官方 skill：poll no more frequently than once every 10 seconds）
DEFAULT_POLL_INTERVAL = 10
VIDEO_WAIT_TIMEOUT_DEFAULT = 2100  # 官方 CLI 阻塞上限 1800s + 余量

# 错误码提示（官方 skill Failure Handling + MCP client.py）
ERR_HINTS = {
    1000: "服务临时错误，稍后重试",
    1001: "服务临时错误：已有任务时 10s 后重试同一查询，切勿重复提交任务",
    1002: "触发限流(HTTP 429)：等待 60s 后重试",
    1004: "鉴权失败：检查 api_key 与 region 是否匹配（cn→api.minimaxi.com / global→api.minimax.io）",
    1008: "余额不足(HTTP 402)，请充值后重试",
    1026: "prompt 或媒体内容被风控拒绝，请修改内容后重试",
    1027: "prompt 或媒体内容被风控拒绝，请修改内容后重试",
    2013: "参数不合法或当前套餐不支持（invalid params / empty field / unknown model / 套餐不含该模型）。"
          "H3 视频图像在按量 key 与部分订阅 key 上均可用；若报 unknown model 说明该账号未开放此模型，"
          "若报 empty field 多为请求体字段结构不被该网关接受",
    2038: "账号需先完成实名认证（开放平台用户中心）",
    1033: "服务临时错误，稍后重试",
}


class MinimaxError(Exception):
    """统一 API 错误。status_code 为 base_resp 码（v2 时可能为 0/None 而带 raw）。"""

    def __init__(self, status_code, status_msg, trace_id=None, http_status=None, raw=None):
        self.status_code = status_code
        self.status_msg = status_msg or ""
        self.trace_id = trace_id
        self.http_status = http_status
        self.raw = raw or {}
        hint = ERR_HINTS.get(status_code)
        parts = ["MiniMax API 错误 %s: %s" % (status_code, self.status_msg)]
        if hint:
            parts.append("提示: " + hint)
        if trace_id:
            parts.append("Trace-Id: %s" % trace_id)
        super().__init__(" | ".join(parts))

    @property
    def is_auth(self):
        return self.status_code == 1004 or self.http_status in (401, 403)


# ---------------------------------------------------------------- 客户端


class MinimaxClient:
    def __init__(self, api_key, region="cn", timeout=120, source="flowx-mm-nodes"):
        if not api_key:
            raise MinimaxError(1004, "缺少 API key（参数 api_key 或环境变量 MINIMAX_API_KEY）")
        self.api_key = api_key
        self.region = (region or "cn").lower()
        if self.region not in ("cn", "global", "auto"):
            raise MinimaxError(1004, "region 仅支持 cn / global / auto")
        self.timeout = timeout
        self.source = source
        if self.region == "global":
            self.host = GLOBAL_HOST
            self._alt = None
        elif self.region == "cn":
            self.host = CN_HOST
            self._alt = None
        else:  # auto：cn 优先，鉴权类失败换区重试一次
            self.host = CN_HOST
            self._alt = GLOBAL_HOST
        self._switched = False  # 只允许换区一次，防止来回重试

    # ---- 底层请求 ----

    def _request_once(self, method, path, *, json_body=None, data=None, files=None,
                      headers=None, timeout=None, base_url=None):
        url = (base_url or self.host) + path
        hdrs = {
            "Authorization": "Bearer " + self.api_key,
            "MM-API-Source": self.source,
            "Accept": "application/json",
        }
        if headers:
            hdrs.update(headers)
        body = None
        if files is not None:
            boundary = uuid.uuid4().hex
            chunks = []
            for name, value in (data or {}).items():
                chunks.append(
                    ("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n"
                     % (boundary, name, value)).encode("utf-8"))
            for field, (fname, fbytes, fmime) in files.items():
                chunks.append(
                    ("--%s\r\nContent-Disposition: form-data; name=\"%s\"; filename=\"%s\"\r\n"
                     "Content-Type: %s\r\n\r\n" % (boundary, field, fname, fmime)).encode("utf-8"))
                chunks.append(fbytes)
                chunks.append(b"\r\n")
            chunks.append(("--%s--\r\n" % boundary).encode("utf-8"))
            body = b"".join(chunks)
            hdrs["Content-Type"] = "multipart/form-data; boundary=" + boundary
        elif json_body is not None:
            body = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
        elif data is not None:
            body = urllib.parse.urlencode(data).encode("utf-8")
            hdrs["Content-Type"] = "application/x-www-form-urlencoded"

        req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read()
                ctype = (resp.headers.get("Content-Type") or "").lower()
                text = raw.decode("utf-8", "replace")
                if "json" in ctype or (text[:1] in ("{", "[")):
                    try:
                        payload = json.loads(text)
                    except ValueError:
                        payload = text
                else:
                    payload = text
                return payload, resp.status, time.time() - t0
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            try:
                payload = json.loads(detail)
            except ValueError:
                payload = {"raw": detail[:500]}
            return payload, e.code, time.time() - t0

    @staticmethod
    def _raise(payload, http_status):
        """把各类响应形态统一翻译成 MinimaxError。"""
        if isinstance(payload, str):
            return payload  # srt/vtt 等纯文本文档原样返回
        base = payload.get("base_resp") or {}
        code = base.get("status_code")
        if code is not None and code != 0:
            raise MinimaxError(code, base.get("status_msg"),
                               trace_id=payload.get("trace_id") or base.get("trace_id"),
                               http_status=http_status, raw=payload)
        err = payload.get("error")
        if err and isinstance(err, dict):
            raise MinimaxError(err.get("code") or http_status or "error",
                               err.get("message"), http_status=http_status, raw=payload)
        if http_status and http_status >= 400:
            raise MinimaxError(http_status, "HTTP %s: %s" % (http_status, str(payload)[:300]),
                               http_status=http_status, raw=payload)
        return payload

    def request(self, method, path, *, json_body=None, data=None, files=None,
                headers=None, timeout=None):
        """带 auto 换区重试的请求入口。返回 payload（dict 或 str）。"""
        payload, status, _ = self._request_once(method, path, json_body=json_body,
                                                data=data, files=files, headers=headers,
                                                timeout=timeout)
        try:
            return self._raise(payload, status)
        except MinimaxError as e:
            if (self._alt and not self._switched and e.is_auth
                    and not isinstance(payload, str)):
                # 鉴权类失败 + auto 模式：换区域重试一次（提交前失败无副作用，安全）
                self._switched = True
                alt = self._alt
                payload, status, _ = self._request_once(
                    method, path, json_body=json_body, data=data, files=files,
                    headers=headers, timeout=timeout, base_url=alt)
                out = self._raise(payload, status)
                self.host = alt           # 换区成功后记住
                self._alt = None
                return out
            raise

    def get(self, path, **kw):
        return self.request("GET", path, **kw)

    def post(self, path, **kw):
        return self.request("POST", path, **kw)

    # ---- 媒体辅助 ----

    def media_url(self, spec, kind):
        """把媒体引用归一为 API 接受的 url：
        http(s)://、mm_file://、data: 原样透传；本地路径 -> data URI（超限自动上传转 mm_file://）。
        kind: image | video | audio
        """
        if not spec:
            return spec
        s = str(spec)
        if s.startswith(("http://", "https://", "mm_file://")):
            return s
        if s.startswith("data:"):
            return s
        path = os.path.expanduser(s)
        if not os.path.isfile(path):
            raise MinimaxError(0, "本地文件不存在: %s" % s)
        ext = os.path.splitext(path)[1].lower()
        mime = MEDIA_MIME[kind].get(ext)
        if not mime:
            raise MinimaxError(0, "不支持的 %s 格式 \"%s\"，支持: %s"
                               % (kind, ext, ", ".join(sorted(MEDIA_MIME[kind]))))
        size = os.path.getsize(path)
        if size > MEDIA_SIZE_LIMITS[kind]:
            file_id = self.file_upload(path, purpose="file_input")
            return "mm_file://" + str(file_id)
        with open(path, "rb") as f:
            return "data:%s;base64,%s" % (mime, base64.b64encode(f.read()).decode("ascii"))

    def file_upload(self, path, purpose=UPLOAD_DEFAULT_PURPOSE):
        """POST /v1/files/upload（multipart: file + purpose）-> file_id。

        purpose 各账号开放范围不同：通用 `file_input` 在部分订阅 key 上会报
        `invalid file purpose`（只开放 retrieval / fine-tune / voice_clone 且限制扩展名）。
        这里不自动换 purpose（语义不同，retrieval 只收文档类扩展名），仅在报错时给出可选值。
        """
        path = os.path.expanduser(str(path))
        if not os.path.isfile(path):
            raise MinimaxError(0, "上传文件不存在: %s" % path)
        mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
        with open(path, "rb") as f:
            fbytes = f.read()
        try:
            resp = self.post("/v1/files/upload",
                             data={"purpose": purpose},
                             files={"file": (os.path.basename(path), fbytes, mime)})
        except MinimaxError as e:
            msg = (e.status_msg or "").lower()
            if "purpose" in msg or "ext" in msg:
                raise MinimaxError(
                    e.status_code,
                    "%s（purpose=%s）。该账号开放的用途/扩展名有限，常见可选值：%s；"
                    "若全部被拒说明此 key 不支持通用文件上传，"
                    "大媒体请改用 http(s) URL 或压缩到 data URI 上限内"
                    % (e.status_msg, purpose, ", ".join(UPLOAD_KNOWN_PURPOSES)),
                    trace_id=e.trace_id, http_status=e.http_status, raw=e.raw)
            raise
        file_id = (resp.get("file") or {}).get("file_id") if isinstance(resp, dict) else None
        if not file_id:
            raise MinimaxError(0, "上传成功但未返回 file_id: %s" % str(resp)[:200])
        return file_id

    def file_retrieve(self, file_id):
        """GET /v1/files/retrieve?file_id= -> download_url。"""
        resp = self.get("/v1/files/retrieve?" + urllib.parse.urlencode({"file_id": file_id}))
        url = (resp.get("file") or {}).get("download_url") if isinstance(resp, dict) else None
        if not url:
            raise MinimaxError(0, "未取得 download_url (file_id=%s)" % file_id)
        return url

    def download(self, url, out_path):
        """流式下载到本地。"""
        out = os.path.expanduser(out_path)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": self.source})
        tmp = out + ".part"
        with urllib.request.urlopen(req, timeout=self.timeout) as resp, open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        os.replace(tmp, out)
        return out

    # ---- 视频 v2（MiniMax-H3）----

    def video_generate_v2(self, prompt, first_frame=None, last_frame=None,
                          reference_images=(), reference_videos=(), reference_audios=(),
                          resolution=None, duration=None, ratio=None, callback_url=None):
        """提交 MiniMax-H3 视频任务 -> task_id。
        校验规则逐条对齐 cli/src/video/v2.ts validateVideoV2Request。
        """
        prompt = (prompt or "").strip()
        if not prompt:
            raise MinimaxError(0, "prompt 不能为空")
        if len(prompt) > VIDEO_V2_TEXT_MAX:
            raise MinimaxError(0, "prompt 超过 %d 字符（当前 %d）" % (VIDEO_V2_TEXT_MAX, len(prompt)))

        content = [{"type": "text", "text": prompt}]
        n_first = 1 if first_frame else 0
        n_last = 1 if last_frame else 0
        n_img = len(reference_images or ())
        n_vid = len(reference_videos or ())
        n_aud = len(reference_audios or ())
        if n_first > V2_MAX_FIRST_FRAMES or n_last > V2_MAX_LAST_FRAMES:
            raise MinimaxError(0, "首帧/尾帧各最多 1 张")
        if n_img > V2_MAX_REFERENCE_IMAGES:
            raise MinimaxError(0, "参考图最多 %d 张（当前 %d）" % (V2_MAX_REFERENCE_IMAGES, n_img))
        if n_vid > V2_MAX_REFERENCE_VIDEOS:
            raise MinimaxError(0, "参考视频最多 %d 个（当前 %d）" % (V2_MAX_REFERENCE_VIDEOS, n_vid))
        if n_aud > V2_MAX_REFERENCE_AUDIOS:
            raise MinimaxError(0, "参考音频最多 %d 个（当前 %d）" % (V2_MAX_REFERENCE_AUDIOS, n_aud))
        if n_img + n_vid + n_aud > V2_MAX_TOTAL_REFERENCES:
            raise MinimaxError(0, "参考媒体混合总数最多 %d" % V2_MAX_TOTAL_REFERENCES)
        has_frame = bool(n_first or n_last)
        has_ref = bool(n_img or n_vid or n_aud)
        if has_frame and has_ref:
            raise MinimaxError(0, "首/尾帧模式与参考媒体模式不可混用（官方约束）")
        if n_aud and not (n_img or n_vid):
            raise MinimaxError(0, "参考音频必须搭配至少一个参考图或参考视频")

        if first_frame:
            content.append({"type": "image_url", "role": "first_frame",
                            "image_url": {"url": self.media_url(first_frame, "image")}})
        if last_frame:
            content.append({"type": "image_url", "role": "last_frame",
                            "image_url": {"url": self.media_url(last_frame, "image")}})
        for s in (reference_images or ()):
            content.append({"type": "image_url", "role": "reference_image",
                            "image_url": {"url": self.media_url(s, "image")}})
        for s in (reference_videos or ()):
            content.append({"type": "video_url", "role": "reference_video",
                            "video_url": {"url": self.media_url(s, "video")}})
        for s in (reference_audios or ()):
            content.append({"type": "audio_url", "role": "reference_audio",
                            "audio_url": {"url": self.media_url(s, "audio")}})

        req = {"model": VIDEO_V2_MODEL, "content": content,
               "resolution": resolution or "768P",
               "duration": int(duration) if duration else 5}
        if req["resolution"] not in VIDEO_V2_RESOLUTIONS:
            raise MinimaxError(0, "resolution 仅支持 %s" % (VIDEO_V2_RESOLUTIONS,))
        lo, hi = VIDEO_V2_DURATION_RANGE
        if not lo <= req["duration"] <= hi:
            raise MinimaxError(0, "duration 必须为 %d~%d 秒整数" % (lo, hi))
        # ratio：有帧/参考输入 -> adaptive；纯文生视频必须具体比例（adaptive 不支持）
        if has_frame or has_ref:
            req["ratio"] = ratio or "adaptive"
        else:
            req["ratio"] = ratio or "16:9"
            if req["ratio"] == "adaptive":
                raise MinimaxError(0, "纯文生视频必须指定具体比例（adaptive 仅用于帧/参考模式）")
        if req["ratio"] not in VIDEO_V2_RATIOS:
            raise MinimaxError(0, "ratio 仅支持 %s" % (VIDEO_V2_RATIOS,))
        if callback_url:
            req["callback_url"] = callback_url

        body = json.dumps(req, ensure_ascii=False).encode("utf-8")
        if len(body) > MAX_REQUEST_BODY_BYTES:
            raise MinimaxError(0, "请求体 %.1fMB 超过 64MB 上限：请用 URL 或 mm_file:// 引用大文件"
                               % (len(body) / 1048576))
        resp = self.post("/v2/video_generation", json_body=req)
        task_id = resp.get("task_id") or (resp.get("task") or {}).get("id") if isinstance(resp, dict) else None
        if not task_id:
            raise MinimaxError(0, "提交成功但未返回 task_id: %s" % str(resp)[:200])
        return task_id

    def video_query_v2(self, task_id):
        """GET /v2/query/video_generation/{id} -> task dict（id/status/error/content.url）。"""
        resp = self.get("/v2/query/video_generation/%s" % urllib.parse.quote(str(task_id)))
        task = resp.get("task") if isinstance(resp, dict) else None
        if not task:
            task = resp if isinstance(resp, dict) else {}
        return task

    def video_wait_v2(self, task_id, poll_interval=DEFAULT_POLL_INTERVAL,
                      timeout=VIDEO_WAIT_TIMEOUT_DEFAULT, on_poll=None, stop_check=None):
        """轮询至终态。成功 -> task；失败/取消/过期 -> raise。on_poll(task, elapsed)。"""
        return self._wait(lambda: self.video_query_v2(task_id),
                          lambda t: (t.get("status") or "").lower(),
                          {"succeeded"}, {"failed", "cancelled", "expired"},
                          task_id, poll_interval, timeout, on_poll, stop_check,
                          err_of=lambda t: (t.get("error") or {}).get("message")
                          or (t.get("error") or {}).get("code"))

    # ---- 视频 v1（Hailuo 系列）----

    V1_MODELS = ("T2V-01", "T2V-01-Director", "T2V-02", "I2V-01", "I2V-01-Director",
                 "I2V-01-live", "MiniMax-Hailuo-02", "MiniMax-Hailuo-2.3")

    def video_generate_v1(self, prompt, model, first_frame_image=None,
                          duration=None, resolution=None):
        """提交 v1 Hailuo 任务 -> task_id。"""
        if not (prompt or "").strip():
            raise MinimaxError(0, "prompt 不能为空")
        payload = {"model": model, "prompt": prompt}
        if first_frame_image:
            payload["first_frame_image"] = self.media_url(first_frame_image, "image")
        if duration:
            payload["duration"] = int(duration)
        if resolution:
            payload["resolution"] = resolution
        resp = self.post("/v1/video_generation", json_body=payload)
        task_id = resp.get("task_id") if isinstance(resp, dict) else None
        if not task_id:
            raise MinimaxError(0, "提交成功但未返回 task_id: %s" % str(resp)[:200])
        return task_id

    def video_query_v1(self, task_id):
        resp = self.get("/v1/query/video_generation?" + urllib.parse.urlencode({"task_id": task_id}))
        return resp if isinstance(resp, dict) else {}

    def video_wait_v1(self, task_id, poll_interval=DEFAULT_POLL_INTERVAL,
                      timeout=VIDEO_WAIT_TIMEOUT_DEFAULT, on_poll=None, stop_check=None):
        return self._wait(lambda: self.video_query_v1(task_id),
                          lambda r: r.get("status") or "",
                          {"Success"}, {"Fail"},
                          task_id, poll_interval, timeout, on_poll, stop_check)

    # ---- 图像 ----

    def image_generations(self, prompt, model=IMAGE_H3_MODEL, aspect_ratio=None,
                          area=None, size=None, n=1, prompt_optimizer=True, timeout=620):
        """文生图。H3-Image 走 /v1/images/generations（长超时 ~610s）；image-01 走 /v1/image_generation。
        返回 [url, ...]。"""
        if not (prompt or "").strip():
            raise MinimaxError(0, "prompt 不能为空")
        if model == IMAGE_H3_MODEL:
            payload = {"model": model, "prompt": prompt, "n": int(n)}
            if aspect_ratio:
                payload["aspect_ratio"] = aspect_ratio
            if area:
                payload["area"] = area
            if size:
                payload["size"] = size
            if not prompt_optimizer:
                payload["disable_prompt_enhanced"] = True
            resp = self.post("/v1/images/generations", json_body=payload, timeout=timeout)
        else:
            payload = {"model": model, "prompt": prompt, "n": int(n),
                       "prompt_optimizer": bool(prompt_optimizer)}
            if aspect_ratio:
                payload["aspect_ratio"] = aspect_ratio
            resp = self.post("/v1/image_generation", json_body=payload, timeout=timeout)
        return self._collect_image_urls(resp)

    def image_edits(self, prompt, images, model=IMAGE_H3_MODEL, aspect_ratio=None,
                    area=None, size=None, n=1, timeout=620):
        """H3-Image 图像编辑：1~16 参考图，prompt 用 <Picture N> 引用。返回 [url, ...]。"""
        if not (prompt or "").strip():
            raise MinimaxError(0, "prompt 不能为空")
        imgs = list(images or ())
        if not 1 <= len(imgs) <= IMAGE_H3_MAX_REFERENCE_IMAGES:
            raise MinimaxError(0, "参考图需 1~%d 张（当前 %d）"
                               % (IMAGE_H3_MAX_REFERENCE_IMAGES, len(imgs)))
        payload = {"model": model, "prompt": prompt, "n": int(n),
                   "images": [{"image_url": self.media_url(s, "image")} for s in imgs]}
        if aspect_ratio:
            payload["aspect_ratio"] = aspect_ratio
        if area:
            payload["area"] = area
        if size:
            payload["size"] = size
        resp = self.post("/v1/images/edits", json_body=payload, timeout=timeout)
        return self._collect_image_urls(resp)

    @staticmethod
    def _collect_image_urls(resp):
        if isinstance(resp, str):
            raise MinimaxError(0, "图像接口返回异常: %s" % resp[:200])
        data = resp.get("data") or []
        urls = [it.get("url") for it in data if isinstance(it, dict) and it.get("url")]
        if not urls:
            urls = resp.get("image_urls") or []
        if not urls:
            raise MinimaxError(0, "未从响应解析到图片 URL: %s" % str(resp)[:300])
        return urls

    # ---- 语音 ----

    @staticmethod
    def _is_param_error(e):
        """判断错误是否属于「请求体结构/模型名不被接受」——只有这类才值得换格式重试。
        鉴权、余额、限流、风控、实名类错误直接抛出，避免无谓重试与重复计费。"""
        if e.is_auth:
            return False
        if e.status_code in (1001, 1002, 1008, 1026, 1027, 2038):
            return False
        msg = (e.status_msg or "").lower()
        if "invalid" in msg or "unknown model" in msg or "empty field" in msg:
            return True
        return e.status_code in (2013, 400, 0)

    def tts(self, text, voice_id="female-shaonv", model=TTS_DEFAULT_MODEL, speed=1.0,
            vol=1.0, pitch=0, emotion=None, sample_rate=32000, bitrate=128000,
            channel=1, fmt="mp3", language_boost=None):
        """POST /v1/t2a_v2 -> 音频 bytes（响应 data.audio 为 hex）。

        2026-12-31 真机实测：订阅/TokenPlan key 的网关只认**嵌套**结构
        （voice_setting + audio_setting），平铺字段（顶层 voice_id/speed/vol/...）会报
        `2013 invalid params, empty field`。故默认发嵌套；仅当报参数类错误时回退平铺
        （兼容旧网关 / 按量 key），鉴权与计费类错误不重试。
        """
        if not (text or "").strip():
            raise MinimaxError(0, "text 不能为空")
        voice_setting = {"voice_id": voice_id, "speed": float(speed),
                         "vol": float(vol), "pitch": int(pitch)}
        if emotion:
            voice_setting["emotion"] = emotion
        audio_setting = {"sample_rate": int(sample_rate), "bitrate": int(bitrate),
                         "format": fmt, "channel": int(channel)}
        nested = {"model": model, "text": text,
                  "voice_setting": voice_setting, "audio_setting": audio_setting}
        flat = {"model": model, "text": text, "voice_id": voice_id,
                "speed": float(speed), "vol": float(vol), "pitch": int(pitch),
                "sample_rate": int(sample_rate), "bitrate": int(bitrate),
                "channel": int(channel), "format": fmt}
        if emotion:
            flat["emotion"] = emotion
        if language_boost:
            nested["language_boost"] = language_boost
            flat["language_boost"] = language_boost
        try:
            resp = self.post("/v1/t2a_v2", json_body=nested)
        except MinimaxError as e:
            if not self._is_param_error(e):
                raise
            resp = self.post("/v1/t2a_v2", json_body=flat)  # 旧网关回退
        hexaudio = ((resp.get("data") or {}).get("audio")) if isinstance(resp, dict) else None
        if not hexaudio:
            raise MinimaxError(0, "TTS 响应缺少 data.audio: %s" % str(resp)[:200])
        return bytes.fromhex(hexaudio)

    def stt(self, file_path, model=STT_DEFAULT_MODEL, response_format="json",
            timestamp_level=None, language=None):
        """POST /v1/speech_to_text（multipart）。srt/vtt 返回文本文档；json 返回 dict。

        模型名各账号开放范围不同（订阅 key 只认 asr-1.0），报 invalid/unknown model 时
        按 STT_FALLBACK_MODELS 依次回退。
        """
        path = os.path.expanduser(str(file_path))
        if not os.path.isfile(path):
            raise MinimaxError(0, "音频文件不存在: %s" % path)
        mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
        with open(path, "rb") as f:
            fbytes = f.read()
        candidates = [model] + [m for m in STT_FALLBACK_MODELS if m != model]
        last = None
        for name in candidates:
            data = {"model": name, "response_format": response_format}
            if timestamp_level:
                data["timestamp_level"] = timestamp_level
            headers = {"language": language} if language else None
            try:
                return self.post("/v1/speech_to_text", data=data,
                                 files={"file": (os.path.basename(path), fbytes, mime)},
                                 headers=headers)
            except MinimaxError as e:
                last = e
                msg = (e.status_msg or "").lower()
                if not ("model" in msg and ("invalid" in msg or "unknown" in msg)):
                    raise
        raise last

    def voices(self, voice_type="all"):
        resp = self.post("/v1/get_voice", json_body={"voice_type": voice_type})
        return {"system": resp.get("system_voice") or [],
                "cloning": resp.get("voice_cloning") or []}

    # ---- 账户 ----

    def balance(self):
        return self.get("/account/query_balance")

    def quota(self):
        return self.get("/v1/token_plan/remains")

    # ---- 轮询骨架 ----

    @staticmethod
    def _wait(query, status_of, ok_set, bad_set, task_id, poll_interval, timeout,
              on_poll, stop_check, err_of=None):
        t0 = time.time()
        interval = max(5, int(poll_interval or DEFAULT_POLL_INTERVAL))
        while True:
            resp = query()
            status = status_of(resp)
            if status in ok_set:
                if on_poll:
                    on_poll(resp, time.time() - t0)
                return resp
            if status in bad_set:
                msg = err_of(resp) if err_of else None
                raise MinimaxError(0, "任务 %s 终态失败 (status=%s%s)"
                                   % (task_id, status, (": " + str(msg)) if msg else ""))
            elapsed = time.time() - t0
            if on_poll:
                on_poll(resp, elapsed)
            if elapsed > timeout:
                raise MinimaxError(0, "轮询超时（%ds）：任务 %s 仍在 %s，可用 mm-video-query 续查"
                                   % (int(timeout), task_id, status or "?"))
            if stop_check and stop_check():
                raise KeyboardInterrupt("收到终止信号；云端任务 %s 仍在 %s，"
                                        "可用 mm-video-query 取回" % (task_id, status or "处理中"))
            # 分片 sleep：SIGTERM（flowx 宽限期默认 10s）内快速响应终止信号
            for _ in range(max(1, int(interval))):
                if stop_check and stop_check():
                    raise KeyboardInterrupt("收到终止信号；云端任务 %s 仍在 %s，"
                                            "可用 mm-video-query 取回" % (task_id, status or "处理中"))
                time.sleep(1)

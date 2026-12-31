"""火山方舟（Ark）开放平台 API 客户端内核（纯 Python 标准库，零第三方依赖）。

覆盖三条产品线，共用同一套鉴权与错误处理：
- Seedance 视频   POST /contents/generations/tasks（异步）+ GET/DELETE /tasks/{id}
- Seedream 图片   POST /images/generations（**同步**，返回 data[]）
- Seed Audio 音频 POST /contents/generations（**同步**，返回 content.audios[].url）

事实来源（2026-12 抓取官方文档 + 真机零成本探测，勿凭记忆改字段名）：
- 创建视频生成任务 https://www.volcengine.com/docs/82379/1520757
- 查询视频生成任务 https://www.volcengine.com/docs/82379/1521309
- 图片生成 API     https://www.volcengine.com/docs/82379/1541523
- 音频：文档页有风控未能抓取；契约由真机探测确定（见 AUDIO_* 常量注释）

⚠️ 探测纪律：方舟对**未知顶层参数静默忽略并照常执行**（会真实计费），
因此本内核只发送"已确认存在"的参数；新增参数必须先用**类型错误值**
（如 duration:"abc"）确认存在，再上线。
"""

import base64
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

# ---------------------------------------------------------------- 常量

ARK_DEFAULT_BASE = "https://ark.cn-beijing.volces.com/api/v3"

# 模型 ID（带日期后缀，极易记错 → 节点侧用 ark-account 查账号实际可用列表）
SEEDANCE_MODELS = (
    "doubao-seedance-2-6-261215",
    "doubao-seedance-2-6-flash-261215",
    "doubao-seedance-2-5-260628",
    "doubao-seedance-2-5-flash-261115",
    "doubao-seedance-2-0-260128",
    "doubao-seedance-2-0-fast-260128",
    "doubao-seedance-2-0-mini-260615",
)
SEEDREAM_MODELS = (
    "doubao-seedream-5-5-261028",
    "doubao-seedream-5-0-pro-260628",
    "doubao-seedream-5-0-flash-260915",
    "doubao-seedream-4-0-20260415",
)
SEED_AUDIO_MODELS = ("doubao-seed-audio-1-5-261128",)

# ---- Seedance 视频：按模型系列的能力表（文档「不同模型支持的参数与取值不同」）----
# ref_*：全模态参考数量上限；dur：duration 取值范围（-1=智能，2.5/2.6 与 2.0 都支持）；
# res：可选分辨率；audio_alone：是否允许"仅音频"输入（2.0 必须搭配图/视频）；
# new_api：是否支持 2.5/2.6 新参数（task_type / output_format / draft / return_last_frame）。
SEEDANCE_SERIES = {
    "2.6": dict(ref_images=30, ref_videos=10, ref_audios=10, dur=(4, 30),
                res=("720p", "1080p", "4k"), audio_alone=True, new_api=True),
    "2.6-flash": dict(ref_images=10, ref_videos=5, ref_audios=5, dur=(4, 30),
                      res=("480p", "720p", "1080p"), audio_alone=True, new_api=True),
    "2.5": dict(ref_images=30, ref_videos=10, ref_audios=10, dur=(4, 30),
                res=("480p", "720p", "1080p", "4k"), audio_alone=True, new_api=True),
    "2.5-flash": dict(ref_images=10, ref_videos=5, ref_audios=5, dur=(4, 30),
                      res=("480p", "720p"), audio_alone=True, new_api=True),
    "2.0": dict(ref_images=9, ref_videos=3, ref_audios=3, dur=(4, 15),
                res=("480p", "720p", "1080p", "4k"), audio_alone=False, new_api=False),
    "2.0-fast": dict(ref_images=9, ref_videos=3, ref_audios=3, dur=(4, 15),
                     res=("480p", "720p"), audio_alone=False, new_api=False),
    "2.0-mini": dict(ref_images=9, ref_videos=3, ref_audios=3, dur=(4, 15),
                     res=("480p", "720p"), audio_alone=False, new_api=False),
    # 1.0 老系列：仅开放文生视频 / 首帧，其余能力一律拒绝（避免发出未验证参数）
    "1.0": dict(ref_images=0, ref_videos=0, ref_audios=0, dur=(4, 12),
                res=("480p", "720p", "1080p"), audio_alone=False, new_api=False),
}
_SERIES_ORDER = ("2.6-flash", "2.5-flash", "2.6", "2.5", "2.0-fast", "2.0-mini",
                 "2.0", "1.0")

VIDEO_RATIOS = ("16:9", "4:3", "1:1", "3:4", "9:16", "21:9", "adaptive")
VIDEO_TASK_TYPES = ("auto", "reference", "edit", "extend")
VIDEO_OUTPUT_FORMATS = ("mp4", "mov")
VIDEO_TERMINAL_OK = ("succeeded",)
VIDEO_TERMINAL_BAD = ("failed", "cancelled", "expired")

# ---- Seedream 图片 ----
SEEDREAM_SERIES = {
    "5.5": dict(ref_images=10, size_tiers=("1K", "1.5K", "2K"),
                px=(921600, 8294400), layers=99, seq=False,
                bg=("auto", "transparent", "opaque"), fmt=("png", "jpeg"),
                fmt_default="png", optimize=("standard",), ocr=True,
                layer_max_images=(2, 100)),
    "5.0-pro": dict(ref_images=10, size_tiers=("1K", "1.5K", "2K"),
                    px=(921600, 4624220), layers=16, seq=False,
                    bg=("transparent", "opaque"), fmt=("png", "jpeg"),
                    fmt_default="jpeg", optimize=("standard", "fast"), ocr=False,
                    layer_max_images=None),
    "5.0-flash": dict(ref_images=10, size_tiers=("1K", "1.5K", "2K"),
                      px=(921600, 4624220), layers=16, seq=False,
                      bg=("transparent", "opaque"), fmt=("png", "jpeg"),
                      fmt_default="jpeg", optimize=("standard",), ocr=False,
                      layer_max_images=None),
    "4.0": dict(ref_images=14, size_tiers=("1K", "2K", "4K"),
                px=(921600, 16777216), layers=0, seq=True,
                bg=None, fmt=None, fmt_default=None,
                optimize=("standard", "fast"), ocr=False, layer_max_images=None),
}
_SEEDREAM_ORDER = ("5.5", "5.0-pro", "5.0-flash", "4.0")
IMAGE_ASPECT_RANGE = (1 / 16.0, 16.0)

# ---- Seed Audio（同步 /contents/generations）----
# 真机探测确认存在的参数：model / content[] / duration(int) / watermark(bool) /
# output_format(string，合法取值未确认 → 默认不传)。
# 未知参数会被**静默忽略并照常执行**（真实计费）⇒ 严禁"先传了再说"。
AUDIO_CONFIRMED_PARAMS = ("duration", "watermark", "output_format")

# 媒体体积上限（文档：单图 <30MB、单音频 <15MB、单个视频 ≤200MB、请求体 ≤64MB）
MEDIA_SIZE_LIMITS = {
    "image": 30 * 1024 * 1024,
    "audio": 15 * 1024 * 1024,
    "video": 200 * 1024 * 1024,
}
MAX_REQUEST_BODY_BYTES = 64 * 1024 * 1024

MEDIA_MIME = {
    "image": {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
              ".webp": "image/webp", ".bmp": "image/bmp", ".tiff": "image/tiff",
              ".gif": "image/gif"},
    "audio": {".mp3": "audio/mp3", ".wav": "audio/wav"},
    "video": {".mp4": "video/mp4", ".mov": "video/quicktime"},
}

DEFAULT_POLL_INTERVAL = 10          # 官方示例轮询间隔
VIDEO_WAIT_TIMEOUT_DEFAULT = 1800   # 官方示例 30 分钟上限
IMAGE_TIMEOUT_DEFAULT = 900
AUDIO_TIMEOUT_DEFAULT = 900

# 错误码提示（code 为方舟 error.code 字符串）
ERR_HINTS = {
    "AuthenticationError": "API Key 无效或缺失：检查 api_key / 环境变量 ARK_API_KEY",
    "AccessDenied": "无权限：该 key 不支持此 API（如模型未开通 Responses），或账号权限不足",
    "ModelNotOpen": "该模型未开通：到方舟控制台「模型开通」开通后重试"
                    "（开通免费，按量计费）；可用 ark-account 节点查已开通清单",
    "MissingParameter": "缺少必填参数（看 param 字段定位）",
    "InvalidParameter": "参数不合法（看 param 字段）；若为 TaskTypeConstraint/TaskTypeMismatch，"
                        "说明实际任务类型与 omni_reference_task_type 声明不符",
    "RateLimit": "触发限流：降低并发/稍后重试",
    "QuotaExceeded": "配额或余额不足：检查账户余额与模型配额",
    "InsufficientBalance": "账户余额不足",
    "SensitiveContentDetected": "内容风控拦截（提示词或素材）；"
                                "注意 Seedance 2.0+ 不支持直接上传含真人人脸的参考图/视频",
    "InternalServiceError": "服务端内部错误：稍后重试",
    "PathNotFound": "API 路径不存在（端点或区域不对，检查 base_url）",
}


class ArkError(Exception):
    """方舟 API 统一错误。"""

    def __init__(self, code, message, param=None, err_type=None, http_status=None,
                 raw=None, request_id=None):
        self.code = code or "error"
        self.message = message or ""
        self.param = param
        self.err_type = err_type
        self.http_status = http_status
        self.raw = raw or {}
        self.request_id = request_id or _extract_request_id(self.message)
        parts = ["Ark API 错误 %s: %s" % (self.code, self.message)]
        if self.param:
            parts.append("param=%s" % self.param)
        hint = ERR_HINTS.get(self.code)
        if hint:
            parts.append("提示: " + hint)
        if self.request_id:
            parts.append("Request-Id: %s" % self.request_id)
        super().__init__(" | ".join(parts))

    @property
    def is_auth(self):
        return self.code in ("AuthenticationError", "AccessDenied") or \
            self.http_status in (401, 403)

    @property
    def is_model_not_open(self):
        return self.code == "ModelNotOpen"


class ArkTaskInterrupted(ArkError):
    """轮询被外部终止（SIGTERM / stop_check）。携带 task_id 供节点兜底。"""

    def __init__(self, task_id, task=None):
        self.task_id = task_id
        self.task = task or {}
        super().__init__("Interrupted", "任务轮询被终止（task_id=%s）" % task_id)


class ArkTaskTimeout(ArkError):
    """轮询超时。任务仍在云端运行，可用 ark-task-query 续查。"""

    def __init__(self, task_id, task=None, timeout=None):
        self.task_id = task_id
        self.task = task or {}
        super().__init__("Timeout", "等待任务超时 %ss（task_id=%s，仍在云端运行，"
                                   "可用 ark-task-query 续查）" % (timeout, task_id))


def _extract_request_id(msg):
    m = re.search(r"Request id:\s*([0-9a-zA-Z]+)", msg or "")
    return m.group(1) if m else None


def seedance_series(model):
    """由模型 ID 推断系列键（'2.6' / '2.6-flash' / '2.0' / '1.0' ...）。"""
    m = (model or "").lower()
    for key in _SERIES_ORDER:
        if key.replace(".", "-") in m:
            return key
    return None


def seedream_series(model):
    m = (model or "").lower()
    for key in _SEEDREAM_ORDER:
        if key.replace(".", "-") in m:
            return key
    return None


def split_list(s):
    """JSON 数组 / 逗号 / 换行 / 分号分隔 → 字符串列表（去空）。"""
    s = (s or "").strip()
    if not s:
        return []
    if s.startswith("["):
        try:
            v = json.loads(s)
            return [str(x).strip() for x in v if str(x).strip()]
        except ValueError:
            pass
    return [p.strip() for p in re.split(r"[,\n;]", s) if p.strip()]


def append_task_log(path, record):
    """把任务标识追加到 jsonl（防 SIGKILL/断电丢失 task_id）。失败只告警。"""
    try:
        p = os.path.expanduser(path)
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        rec = dict(record)
        rec.setdefault("ts", time.strftime("%Y-%m-%dT%H:%M:%S"))
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return p
    except OSError as e:
        print("[warn] 任务日志写入失败（%s）: %s" % (path, e), flush=True)
        return None


# ---------------------------------------------------------------- 客户端


class ArkClient:
    def __init__(self, api_key, base_url=ARK_DEFAULT_BASE, timeout=120,
                 source="flowx-ark-nodes"):
        if not api_key:
            raise ArkError("AuthenticationError",
                           "缺少 API key（参数 api_key 或环境变量 ARK_API_KEY）")
        self.api_key = api_key
        self.base_url = (base_url or ARK_DEFAULT_BASE).rstrip("/")
        self.timeout = timeout
        self.source = source

    # ---- 底层请求 ----

    def _request_once(self, method, path, *, json_body=None, query=None, timeout=None):
        url = self.base_url + path
        if query:
            url += "?" + urllib.parse.urlencode(
                {k: v for k, v in query.items() if v not in (None, "")})
        hdrs = {
            "Authorization": "Bearer " + self.api_key,
            "Accept": "application/json",
            "User-Agent": self.source,
        }
        body = None
        if json_body is not None:
            body = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read()
                return _decode(raw), resp.status
        except urllib.error.HTTPError as e:
            detail = e.read()
            return _decode(detail), e.code

    def request(self, method, path, *, json_body=None, query=None, timeout=None):
        payload, status = self._request_once(method, path, json_body=json_body,
                                             query=query, timeout=timeout)
        return self._raise(payload, status)

    @staticmethod
    def _raise(payload, http_status):
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict) and err.get("code"):
                raise ArkError(err.get("code"), err.get("message"), param=err.get("param"),
                               err_type=err.get("type"), http_status=http_status,
                               raw=payload)
            if http_status and http_status >= 400:
                raise ArkError(str(http_status), "HTTP %s: %s" % (http_status, str(payload)[:300]),
                               http_status=http_status, raw=payload)
            return payload
        if http_status and http_status >= 400:
            raise ArkError(str(http_status), "HTTP %s: %s" % (http_status, str(payload)[:300]),
                           http_status=http_status)
        return payload

    def get(self, path, **kw):
        return self.request("GET", path, **kw)

    def post(self, path, **kw):
        return self.request("POST", path, **kw)

    def delete(self, path, **kw):
        return self.request("DELETE", path, **kw)

    # ---- 媒体 ----

    def media_url(self, spec, kind):
        """归一为 API 接受的 url。

        - http(s):// / data: / asset://<ID> 原样透传
        - 本地路径：image / audio → base64 data URI（超限报错，提示改用 URL）
        - 本地路径：video → **直接报错**（Seedance 视频参考不支持 base64，
          只接受公网 URL 或 asset:// 素材 ID）
        """
        if not spec:
            return spec
        s = str(spec).strip()
        if s.startswith(("http://", "https://", "data:", "asset://")):
            return s
        path = os.path.expanduser(s)
        if not os.path.isfile(path):
            raise ArkError("InvalidParameter",
                           "媒体不存在且不是 URL/asset:// 引用: %s" % s, param=kind)
        ext = os.path.splitext(path)[1].lower()
        if kind == "video":
            raise ArkError(
                "InvalidParameter",
                "视频参考不支持本地文件（%s）：Seedance 只接受公网 http(s) URL 或 "
                "asset://<素材ID>，请先上传到图床/对象存储后填 URL" % os.path.basename(path),
                param="ref_videos")
        mime = MEDIA_MIME.get(kind, {}).get(ext)
        if not mime:
            raise ArkError("InvalidParameter",
                           "不支持的 %s 格式 \"%s\"，支持: %s"
                           % (kind, ext, ", ".join(sorted(MEDIA_MIME.get(kind, {})))),
                           param=kind)
        size = os.path.getsize(path)
        limit = MEDIA_SIZE_LIMITS[kind]
        if size > limit:
            raise ArkError("InvalidParameter",
                           "%s 体积 %.1fMB 超过上限 %.0fMB：请压缩或改用公网 URL"
                           % (kind, size / 1048576, limit / 1048576), param=kind)
        with open(path, "rb") as f:
            return "data:%s;base64,%s" % (mime, base64.b64encode(f.read()).decode("ascii"))

    def download(self, url, out_path, timeout=None):
        """流式下载到本地（原子替换）。"""
        out = os.path.expanduser(out_path)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": self.source})
        tmp = out + ".part"
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp, \
                open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        os.replace(tmp, out)
        return out

    # ---- 异步任务（Seedance 视频）----

    def task_create(self, payload):
        """POST /contents/generations/tasks → task_id。"""
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if len(body) > MAX_REQUEST_BODY_BYTES:
            raise ArkError("InvalidParameter",
                           "请求体 %.1fMB 超过 64MB 上限：大媒体请改用公网 URL"
                           % (len(body) / 1048576))
        resp = self.post("/contents/generations/tasks", json_body=payload)
        task_id = resp.get("id") if isinstance(resp, dict) else None
        if not task_id:
            raise ArkError("InvalidParameter",
                           "提交成功但未返回任务 id: %s" % str(resp)[:200])
        return task_id

    def task_get(self, task_id):
        """GET /contents/generations/tasks/{id} → task dict。"""
        resp = self.get("/contents/generations/tasks/%s"
                        % urllib.parse.quote(str(task_id)))
        return resp if isinstance(resp, dict) else {}

    def task_list(self, page_num=1, page_size=20, status=None, model=None):
        """GET /contents/generations/tasks（分页）。返回原始响应 dict。"""
        return self.get("/contents/generations/tasks",
                        query={"page_num": int(page_num), "page_size": int(page_size),
                               "status": status or None, "model": model or None})

    def task_cancel(self, task_id):
        """DELETE /contents/generations/tasks/{id}。

        ⚠️ 只支持取消 queued 状态；running 无法取消（服务端会报错，调用方需容忍）。
        """
        return self.delete("/contents/generations/tasks/%s"
                           % urllib.parse.quote(str(task_id)))

    def task_wait(self, task_id, poll_interval=DEFAULT_POLL_INTERVAL,
                  timeout=VIDEO_WAIT_TIMEOUT_DEFAULT, on_poll=None, stop_check=None):
        """轮询至终态。成功 → task dict；失败/取消/过期 → ArkError；
        stop_check() 为真 → ArkTaskInterrupted；超时 → ArkTaskTimeout。"""
        t0 = time.monotonic()
        deadline = t0 + float(timeout)
        interval = max(1.0, float(poll_interval))
        while True:
            task = self.task_get(task_id)
            status = (task.get("status") or "").lower()
            if on_poll:
                try:
                    on_poll(task, time.monotonic() - t0)
                except Exception:  # noqa: BLE001  回调异常不影响轮询
                    pass
            if status in VIDEO_TERMINAL_OK:
                return task
            if status in VIDEO_TERMINAL_BAD:
                err = task.get("error") or {}
                raise ArkError(err.get("code") or status,
                               err.get("message") or ("任务终态 %s" % status),
                               raw=task, http_status=None)
            if stop_check and stop_check():
                raise ArkTaskInterrupted(task_id, task)
            if time.monotonic() > deadline:
                raise ArkTaskTimeout(task_id, task, timeout)
            # 分段 sleep，保证 SIGTERM 后能在宽限期内退出
            slept = 0.0
            while slept < interval:
                if stop_check and stop_check():
                    raise ArkTaskInterrupted(task_id, task)
                time.sleep(0.5)
                slept += 0.5

    # ---- Seedream 图片（同步）----

    def image_generate(self, payload, timeout=IMAGE_TIMEOUT_DEFAULT):
        resp = self.post("/images/generations", json_body=payload, timeout=timeout)
        return resp if isinstance(resp, dict) else {}

    # ---- Seed Audio（同步 /contents/generations）----

    def audio_generate(self, payload, timeout=AUDIO_TIMEOUT_DEFAULT):
        resp = self.post("/contents/generations", json_body=payload, timeout=timeout)
        return resp if isinstance(resp, dict) else {}


def _decode(raw):
    text = (raw or b"").decode("utf-8", "replace")
    if text[:1] in ("{", "["):
        try:
            return json.loads(text)
        except ValueError:
            return text
    return text


# ---------------------------------------------------------------- payload 构造 + 本地预校验


def build_video_payload(cli, model, prompt, *, first_frame=None, last_frame=None,
                        ref_images=(), ref_videos=(), ref_audios=(),
                        ratio=None, duration=None, resolution=None,
                        generate_audio=None, watermark=None, output_format=None,
                        return_last_frame=None, draft=None, task_type=None,
                        draft_task_id=None, priority=None,
                        execution_expires_after=None, callback_url=None,
                        safety_identifier=None):
    """构造 Seedance 创建任务请求体，并在本地做官方约束预校验。

    预校验把「提交后异步才报错」（InvalidParameter.TaskTypeConstraint 等）
    提前到提交前，避免白等几分钟甚至计费。
    """
    series = seedance_series(model)
    if series is None:
        raise ArkError("InvalidParameter",
                       "无法识别 Seedance 模型系列: %s（支持 %s）"
                       % (model, ", ".join(SEEDANCE_MODELS)), param="model")
    spec = SEEDANCE_SERIES[series]
    prompt = (prompt or "").strip()
    if not prompt and not draft_task_id:
        raise ArkError("InvalidParameter", "prompt 不能为空", param="prompt")

    imgs = [s for s in (ref_images or ()) if s]
    vids = [s for s in (ref_videos or ()) if s]
    auds = [s for s in (ref_audios or ()) if s]
    has_frame = bool(first_frame or last_frame)
    has_ref = bool(imgs or vids or auds)

    # 三种场景互斥：首帧 / 首尾帧 / 全模态参考
    if has_frame and has_ref:
        raise ArkError("InvalidParameter",
                       "首帧/首尾帧与全模态参考（参考图/视频/音频）互斥，不可混用",
                       param="content")
    if first_frame and last_frame and first_frame == last_frame:
        pass  # 文档允许首尾帧相同
    if len(imgs) > spec["ref_images"]:
        raise ArkError("InvalidParameter",
                       "%s 参考图最多 %d 张（当前 %d）"
                       % (series, spec["ref_images"], len(imgs)), param="ref_images")
    if len(vids) > spec["ref_videos"]:
        raise ArkError("InvalidParameter",
                       "%s 参考视频最多 %d 个（当前 %d）"
                       % (series, spec["ref_videos"], len(vids)), param="ref_videos")
    if len(auds) > spec["ref_audios"]:
        raise ArkError("InvalidParameter",
                       "%s 参考音频最多 %d 段（当前 %d）"
                       % (series, spec["ref_audios"], len(auds)), param="ref_audio")
    if auds and not (imgs or vids) and not spec["audio_alone"]:
        raise ArkError("InvalidParameter",
                       "%s 系列不可单独输入音频，须至少搭配 1 个参考图或参考视频" % series,
                       param="ref_audio")
    if series == "1.0" and (has_ref or last_frame):
        raise ArkError("InvalidParameter",
                       "Seedance 1.0 系列仅支持文生视频 / 首帧生视频（本内核未验证参考与尾帧）",
                       param="model")

    content = []
    if prompt:
        content.append({"type": "text", "text": prompt})
    if first_frame:
        content.append({"type": "image_url", "role": "first_frame",
                        "image_url": {"url": cli.media_url(first_frame, "image")}})
    if last_frame:
        content.append({"type": "image_url", "role": "last_frame",
                        "image_url": {"url": cli.media_url(last_frame, "image")}})
    for s in imgs:
        content.append({"type": "image_url", "role": "reference_image",
                        "image_url": {"url": cli.media_url(s, "image")}})
    for s in vids:
        content.append({"type": "video_url", "role": "reference_video",
                        "video_url": {"url": cli.media_url(s, "video")}})
    for s in auds:
        content.append({"type": "audio_url", "role": "reference_audio",
                        "audio_url": {"url": cli.media_url(s, "audio")}})
    if draft_task_id:
        content.append({"type": "draft_task", "draft_task": {"id": str(draft_task_id)}})

    payload = {"model": model, "content": content}

    # ratio
    if ratio:
        if ratio not in VIDEO_RATIOS:
            raise ArkError("InvalidParameter",
                           "ratio 仅支持 %s" % (VIDEO_RATIOS,), param="ratio")
        payload["ratio"] = ratio
    # duration
    if duration is not None and str(duration).strip() != "":
        try:
            dur = int(float(duration))
        except (TypeError, ValueError):
            raise ArkError("InvalidParameter", "duration 必须为整数", param="duration")
        lo, hi = spec["dur"]
        if dur != -1 and not lo <= dur <= hi:
            raise ArkError("InvalidParameter",
                           "%s 系列 duration 取值 %d~%d 或 -1（智能）" % (series, lo, hi),
                           param="duration")
        payload["duration"] = dur
    if resolution:
        if resolution not in spec["res"]:
            raise ArkError("InvalidParameter",
                           "%s 系列 resolution 仅支持 %s" % (series, spec["res"]),
                           param="resolution")
        payload["resolution"] = resolution
    if generate_audio is not None:
        payload["generate_audio"] = bool(generate_audio)
    if watermark is not None:
        payload["watermark"] = bool(watermark)

    # ---- 2.5/2.6 新参数（2.0 及更早不支持，传入会被忽略甚至报错 → 本地拒绝）----
    if task_type:
        if not spec["new_api"]:
            raise ArkError("InvalidParameter",
                           "%s 系列不支持 omni_reference_task_type（仅 2.5/2.6）" % series,
                           param="task_type")
        if task_type not in VIDEO_TASK_TYPES:
            raise ArkError("InvalidParameter",
                           "task_type 仅支持 %s" % (VIDEO_TASK_TYPES,), param="task_type")
        if task_type in ("edit", "extend") and not vids:
            raise ArkError("InvalidParameter",
                           "task_type=%s 必须在 content 中至少包含 1 个参考视频" % task_type,
                           param="task_type")
        if task_type == "edit":
            if payload.get("ratio", "adaptive") != "adaptive":
                raise ArkError("InvalidParameter",
                               "视频编辑任务 ratio 必须为 adaptive", param="ratio")
            if payload.get("duration", -1) != -1:
                raise ArkError("InvalidParameter",
                               "视频编辑任务 duration 必须为 -1", param="duration")
        if task_type == "extend" and payload.get("ratio", "adaptive") != "adaptive":
            raise ArkError("InvalidParameter", "视频延长任务 ratio 必须为 adaptive",
                           param="ratio")
        payload["omni_reference_task_type"] = task_type
    if output_format:
        if not spec["new_api"]:
            raise ArkError("InvalidParameter",
                           "%s 系列不支持 output_format（仅 2.5/2.6）" % series,
                           param="output_format")
        if output_format not in VIDEO_OUTPUT_FORMATS:
            raise ArkError("InvalidParameter",
                           "output_format 仅支持 %s" % (VIDEO_OUTPUT_FORMATS,),
                           param="output_format")
        payload["output_format"] = output_format
    if return_last_frame:
        if not spec["new_api"]:
            raise ArkError("InvalidParameter",
                           "%s 系列不支持 return_last_frame（仅 2.5/2.6）" % series,
                           param="return_last_frame")
        payload["return_last_frame"] = True
    if draft:
        if series != "2.5":
            raise ArkError("InvalidParameter", "样片模式（draft）仅 Seedance 2.5 支持",
                           param="draft")
        if resolution and resolution != "480p":
            raise ArkError("InvalidParameter", "样片模式仅支持 480p", param="draft")
        payload["draft"] = True
        payload.setdefault("resolution", "480p")

    if priority is not None and str(priority).strip() != "":
        try:
            pri = int(float(priority))
        except (TypeError, ValueError):
            raise ArkError("InvalidParameter", "priority 必须为整数", param="priority")
        if not 0 <= pri <= 9:
            raise ArkError("InvalidParameter", "priority 取值 0~9", param="priority")
        payload["priority"] = pri
    if execution_expires_after is not None and str(execution_expires_after).strip() != "":
        try:
            exp = int(float(execution_expires_after))
        except (TypeError, ValueError):
            raise ArkError("InvalidParameter", "execution_expires_after 必须为整数",
                           param="execution_expires_after")
        if not 3600 <= exp <= 259200:
            raise ArkError("InvalidParameter",
                           "execution_expires_after 取值 3600~259200 秒",
                           param="execution_expires_after")
        payload["execution_expires_after"] = exp
    if callback_url:
        payload["callback_url"] = callback_url
    if safety_identifier:
        payload["safety_identifier"] = safety_identifier
    return payload


def build_image_payload(cli, model, prompt, *, images=(), size=None,
                        output_format=None, background=None, watermark=None,
                        optimize_mode=None, sequential=None, max_images=None,
                        layer_decomposition=False, layer_max_images=None,
                        text_recognition=None, safety_identifier=None,
                        response_format=None):
    """构造 Seedream 图片生成请求体（同步接口）+ 本地预校验。"""
    series = seedream_series(model)
    if series is None:
        raise ArkError("InvalidParameter",
                       "无法识别 Seedream 模型系列: %s（支持 %s）"
                       % (model, ", ".join(SEEDREAM_MODELS)), param="model")
    spec = SEEDREAM_SERIES[series]
    imgs = [s for s in (images or ()) if s]
    prompt = (prompt or "").strip()

    if layer_decomposition:
        if not spec["layers"]:
            raise ArkError("InvalidParameter", "%s 系列不支持图层拆分" % series,
                           param="layer_decomposition")
        if len(imgs) != 1:
            raise ArkError("InvalidParameter",
                           "图层拆分必须且只能输入 1 张待拆分图（当前 %d）" % len(imgs),
                           param="image")
        if background:
            raise ArkError("InvalidParameter", "图层拆分场景不支持 background",
                           param="background")
    else:
        if not prompt:
            raise ArkError("InvalidParameter", "prompt 不能为空", param="prompt")
        if len(imgs) > spec["ref_images"]:
            raise ArkError("InvalidParameter",
                           "%s 参考图最多 %d 张（当前 %d）"
                           % (series, spec["ref_images"], len(imgs)), param="image")

    payload = {"model": model}
    if prompt:
        payload["prompt"] = prompt
    if imgs:
        payload["image"] = [cli.media_url(s, "image") for s in imgs]

    if size:
        payload["size"] = _check_image_size(size, spec, layer_decomposition)
    if output_format:
        if not spec["fmt"]:
            raise ArkError("InvalidParameter", "%s 系列不支持 output_format" % series,
                           param="output_format")
        if output_format not in spec["fmt"]:
            raise ArkError("InvalidParameter",
                           "%s 系列 output_format 仅支持 %s" % (series, spec["fmt"]),
                           param="output_format")
        payload["output_format"] = output_format
    if background:
        if not spec["bg"]:
            raise ArkError("InvalidParameter", "%s 系列不支持 background（透明通道）" % series,
                           param="background")
        if background not in spec["bg"]:
            raise ArkError("InvalidParameter",
                           "%s 系列 background 仅支持 %s" % (series, spec["bg"]),
                           param="background")
        if background == "transparent" and output_format == "jpeg":
            raise ArkError("InvalidParameter",
                           "output_format=jpeg 与 background=transparent 冲突（jpeg 无透明通道）",
                           param="background")
        payload["background"] = background
    if watermark is not None:
        payload["watermark"] = bool(watermark)
    if optimize_mode:
        if optimize_mode not in spec["optimize"]:
            raise ArkError("InvalidParameter",
                           "%s 系列 optimize_prompt_options.mode 仅支持 %s"
                           % (series, spec["optimize"]), param="optimize_mode")
        payload["optimize_prompt_options"] = {"mode": optimize_mode}
    if response_format:
        if response_format not in ("url", "b64_json"):
            raise ArkError("InvalidParameter", "response_format 仅支持 url / b64_json",
                           param="response_format")
        payload["response_format"] = response_format
    if safety_identifier:
        if series == "4.0":
            raise ArkError("InvalidParameter", "Seedream 4.0 不支持 safety_identifier",
                           param="safety_identifier")
        payload["safety_identifier"] = safety_identifier

    if sequential:
        if not spec["seq"]:
            raise ArkError("InvalidParameter", "%s 系列不支持组图（仅 Seedream 4.0）" % series,
                           param="sequential_image_generation")
        payload["sequential_image_generation"] = "auto"
        if max_images:
            try:
                mi = int(float(max_images))
            except (TypeError, ValueError):
                raise ArkError("InvalidParameter", "max_images 必须为整数",
                               param="max_images")
            if not 1 <= mi <= 15:
                raise ArkError("InvalidParameter", "组图 max_images 取值 1~15",
                               param="max_images")
            if len(imgs) + mi > 15:
                raise ArkError("InvalidParameter",
                               "参考图数量 + 组图数量 ≤ 15（当前 %d + %d）"
                               % (len(imgs), mi), param="max_images")
            payload["sequential_image_generation_options"] = {"max_images": mi}

    if layer_decomposition:
        payload["layer_decomposition"] = True
        opts = {}
        if layer_max_images:
            rng = spec["layer_max_images"]
            if not rng:
                raise ArkError("InvalidParameter",
                               "%s 系列不支持 layer_decomposition_options.max_images" % series,
                               param="layer_max_images")
            try:
                lm = int(float(layer_max_images))
            except (TypeError, ValueError):
                raise ArkError("InvalidParameter", "layer_max_images 必须为整数",
                               param="layer_max_images")
            if not rng[0] <= lm <= rng[1]:
                raise ArkError("InvalidParameter",
                               "layer_max_images 取值 %d~%d" % rng, param="layer_max_images")
            opts["max_images"] = lm
        if text_recognition:
            if not spec["ocr"]:
                raise ArkError("InvalidParameter",
                               "%s 系列不支持富文本 OCR（仅 Seedream 5.5）" % series,
                               param="text_recognition")
            opts["text_recognition"] = True
        if opts:
            payload["layer_decomposition_options"] = opts
    return payload


def _check_image_size(size, spec, layer_mode):
    """size 校验：档位（1K/1.5K/2K/4K/auto）或 <宽>x<高>。"""
    s = str(size).strip()
    if layer_mode:
        allowed = tuple(spec["size_tiers"]) + ("auto",)
        if s not in allowed:
            raise ArkError("InvalidParameter",
                           "图层拆分场景 size 仅支持档位 %s" % (allowed,), param="size")
        return s
    if s in spec["size_tiers"]:
        return s
    m = re.match(r"^(\d{2,5})\s*[xX×*]\s*(\d{2,5})$", s)
    if not m:
        raise ArkError("InvalidParameter",
                       "size 需为分辨率档位 %s 或 <宽>x<高>（当前 %r）"
                       % (spec["size_tiers"], size), param="size")
    w, h = int(m.group(1)), int(m.group(2))
    px = w * h
    lo, hi = spec["px"]
    if not lo <= px <= hi:
        raise ArkError("InvalidParameter",
                       "size 总像素 %dx%d=%d 超出范围 [%d, %d]"
                       % (w, h, px, lo, hi), param="size")
    aspect = w / float(h)
    if not IMAGE_ASPECT_RANGE[0] <= aspect <= IMAGE_ASPECT_RANGE[1]:
        raise ArkError("InvalidParameter",
                       "size 宽高比 %.3f 超出 [1/16, 16]" % aspect, param="size")
    return "%dx%d" % (w, h)


def build_audio_payload(cli, model, prompt, *, images=(), videos=(), audios=(),
                        duration=None, watermark=None, output_format=None):
    """构造 Seed Audio 同步生成请求体。

    ⚠️ 只发送**已确认存在**的参数（model / content / duration / watermark /
    output_format）。方舟对未知参数静默忽略并照常执行（真实计费），
    因此未验证的参数一律不传。
    """
    if model not in SEED_AUDIO_MODELS and "seed-audio" not in (model or "").lower():
        raise ArkError("InvalidParameter",
                       "不是 Seed Audio 模型: %s（支持 %s）"
                       % (model, ", ".join(SEED_AUDIO_MODELS)), param="model")
    prompt = (prompt or "").strip()
    imgs = [s for s in (images or ()) if s]
    vids = [s for s in (videos or ()) if s]
    auds = [s for s in (audios or ()) if s]
    if not prompt and not (imgs or vids or auds):
        raise ArkError("InvalidParameter", "prompt 与媒体输入不能同时为空", param="prompt")

    content = []
    if prompt:
        content.append({"type": "text", "text": prompt})
    for s in imgs:
        content.append({"type": "image_url", "image_url": {"url": cli.media_url(s, "image")}})
    for s in vids:
        content.append({"type": "video_url", "video_url": {"url": cli.media_url(s, "video")}})
    for s in auds:
        content.append({"type": "audio_url", "audio_url": {"url": cli.media_url(s, "audio")}})

    payload = {"model": model, "content": content}
    if duration is not None and str(duration).strip() != "":
        try:
            payload["duration"] = int(float(duration))
        except (TypeError, ValueError):
            raise ArkError("InvalidParameter", "duration 必须为整数", param="duration")
    if watermark is not None:
        payload["watermark"] = bool(watermark)
    if output_format:
        payload["output_format"] = str(output_format)
    return payload


def extract_task_outputs(task):
    """从任务 dict 里取产物 URL（自适应 video/audio/last_frame/file）。"""
    content = (task or {}).get("content") or {}
    out = {
        "video_url": content.get("video_url"),
        "audio_url": content.get("audio_url"),
        "last_frame_url": content.get("last_frame_url"),
        "file_url": content.get("file_url"),
    }
    audios = content.get("audios")
    if isinstance(audios, list) and audios and not out["audio_url"]:
        first = audios[0]
        if isinstance(first, dict):
            out["audio_url"] = first.get("url")
    videos = content.get("videos")
    if isinstance(videos, list) and videos and not out["video_url"]:
        first = videos[0]
        if isinstance(first, dict):
            out["video_url"] = first.get("url")
    return out


def extract_image_outputs(resp):
    """从图片生成响应里取 [(url|b64_json, size, extra), ...]。"""
    data = (resp or {}).get("data")
    out = []
    for item in (data or []):
        if not isinstance(item, dict):
            continue
        out.append({
            "url": item.get("url"),
            "b64_json": item.get("b64_json"),
            "size": item.get("size"),
            "output_format": item.get("output_format"),
            "background": item.get("background"),
            "z_index": item.get("z_index"),
            "name": item.get("name"),
            "description": item.get("description"),
            "bounding_box": item.get("bounding_box"),
            "text_recognition": item.get("text_recognition"),
            "error": item.get("error"),
        })
    return out

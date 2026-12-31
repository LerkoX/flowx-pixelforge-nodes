# flowx-ark-nodes（火山方舟云 API）

火山方舟（Ark）开放平台 API 的 FlowX 节点集。**纯客户端节点**——节点执行机直连方舟云端，
不依赖 flowx 推理服务（无 `server_op.py`、无 `service_url`），产物落盘 `~/flowx-output`。

> 事实来源：官方文档（创建视频任务 1520757 / 查询视频任务 1521309 / 图片生成 1541523）
> + 2026-12-31 真机探测。**探测纪律**：方舟对**未知顶层参数静默忽略并照常执行（真实计费）**，
> 因此节点只发送已确认存在的参数；新增参数必须先用**类型错误值**（如 `duration:"abc"`）
> 确认存在，再上线。

## 节点一览

| 节点 | 端点 | 说明 |
|---|---|---|
| `seedance-video-generate` | `POST /contents/generations/tasks` + 轮询 | Seedance 视频：文生 / 首帧 / 首尾帧 / 全模态参考（图+视频+音频）/ 样片→正式；`submit_wait`·`submit_only` 双模式 |
| `ark-task-query` | `GET /contents/generations/tasks/{id}` | 查/等/下载（自适应 video_url / audio_url / last_frame_url）；取回被终止或超时的任务 |
| `ark-task-cancel` | `DELETE /contents/generations/tasks/{id}` | 取消 queued 任务 / 删除已结束记录 |
| `ark-task-list` | `GET /contents/generations/tasks` | 分页 + 状态过滤，找回丢失的 task_id |
| `ark-account` | `GET /models` + 零成本探测 | 列模型 + **逐模型判断是否已开通**（key 能看到模型 ≠ 已开通） |
| `seedream-image-generate` | `POST /images/generations`（同步） | 文生图 / 单图·多图生图 / RGBA 透明底 / 组图（4.0） |
| `seedream-image-layers` | `POST /images/generations` + `layer_decomposition` | 图层拆分：底图 + 多张 RGBA 图层 + z_index/bounding_box/OCR |
| `seed-audio-generate` | `POST /contents/generations`（**同步**） | Seed Audio 1.5：文生音频 / 多模态生音频 |

## 快速开始

1. **API Key**：[方舟控制台](https://ark.volcengine.com) 创建；填节点 `api_key` 参数，
   或预置执行机环境变量 `ARK_API_KEY`（**推荐**，避免 key 落进执行快照）。
2. **开通模型**：控制台「模型开通」开通所需模型（开通免费，按量计费）。
   **未开通时调用统一报 `ModelNotOpen`**——先用 `ark-account` 节点自检。
3. `flowx-studio node import --type folder --path <节点目录>`（注意用**绝对路径**）
4. 画布接线：媒体用 `load-image`/`load-video` 落盘路径传入；产物路径接 `save-video` 或直接预览

## 关键约束（云端硬性）

### Seedance 视频
- **无 seed 参数**（请求体里根本没有）——可复现性靠 prompt + 首尾帧
- **参考视频不支持 base64**：只接受公网 http(s) URL 或 `asset://<素材ID>`；
  本地视频会直接报错（节点已拦截并提示先上传图床/对象存储）
- **三种场景互斥**：首帧 / 首尾帧 / 全模态参考，不可混用
- **数量上限**（按系列）：参考图 2.6·2.5=30 / flash=10 / 2.0=9；参考视频 10/5/3；参考音频 10/5/3
- **时长**：2.5·2.6 系列 4~30s 或 -1（智能）；2.0 系列 4~15s 或 -1
- **2.0 及更早不支持** `omni_reference_task_type` / `output_format` / `return_last_frame`（节点本地拦截）
- **样片模式（draft）仅 2.5**，且只支持 480p
- **视频编辑任务**：ratio 必须 adaptive、duration 必须 -1、须含参考视频
- ⚠️ **2.0/2.5/2.6 均不支持直接上传含真人人脸的参考图/视频**（平台肖像条款，
  与传输方式无关；合法路径：平台生成的含人脸产物二次创作 / 预置虚拟人像 / 已授权素材）
- 视频 URL **24h 有效**，2.5/2.6 下载次数上限 100 次 → 节点成功后立即落盘
- 任务 ID 有效期 7 天（Draft 14 天）
- 2.5/2.6 的 1080p/4k、2.0 的 4k 为 **10bit H.265**，部分播放器不兼容

### Seedream 图片
- 参考图上限：5.5·5.0 ≤10 张、4.0 ≤14 张；单张 ≤30MB
- `size` 两种方式**不可混用**：档位（5.5·5.0: 1K/1.5K/2K；4.0: 1K/2K/4K）或 `<宽>x<高>`
  （总像素 5.5: 921600~8294400；5.0: 921600~4624220；4.0: 921600~16777216；宽高比 1/16~16）
- 图层拆分：只能 1 张输入；5.5 最多 99 层 + 富文本 OCR，5.0 最多 16 层；任一层失败则整体报错
- 组图（`sequential_image_generation`）**仅 4.0**；参考图数 + 组图数 ≤ 15
- `background=transparent` 不能与 `output_format=jpeg` 同用；4.0 不支持透明通道
- 图片 URL 24h 有效 → 节点立即落盘

### Seed Audio 音频
- **同步接口**：`POST /contents/generations`（不是 `/tasks`；任务版会报
  "does not support content generation"）
- 响应 `{"id":..., "content":{"audios":[{"url":...}]}}`
- ⚠️ **时长由 prompt 自然语言控制**：写「请生成一段 10 秒钟的…」即得 10s
  （2026-12-31 真机：不写时长仅 0.48s；写明 10 秒 → 10.000s）
- ⚠️ `duration` 参数**仅 music 请求支持**，Seed Audio 1.5（task_type: text_to_audio /
  multimodal_to_audio / video_dubbing / audio_separation，无 music）传了会报
  `This parameter is only supported for music requests` → 节点标为实验性，推荐留空
- 已确认存在的参数只有：`model` / `content[]` / `duration` / `watermark` / `output_format`
- 同步接口**无法中途取消**

## 终止兜底（流水线终止执行时）

| 场景 | 行为 |
|---|---|
| 提交成功后 | 立即把 task_id 追加到 `<output_dir>/.ark_tasks.jsonl`（防 SIGKILL/断电丢失） |
| `seedance-video-generate` 收到 SIGTERM | `cancel_on_abort=true`（默认）→ 查一次状态：**queued 则 DELETE 取消**（省钱）；**running 无法取消**（方舟仅支持取消 queued）→ 保留 task_id 打印提示；随后 `emit(status=interrupted)` |
| 轮询超时 | `emit(status=timeout)`，任务仍在云端，可用 `ark-task-query` 续查 |
| 同步接口（图片/音频） | 无法取消（请求已在服务端计算），只会丢弃结果 |
| 兜底找回 | `ark-task-list`（账号级任务列表）+ `.ark_tasks.jsonl` 双保险 |

## 错误速查

| code | 含义 |
|---|---|
| `ModelNotOpen` | 模型未开通 → 控制台开通（`ark-account` 可自检） |
| `AuthenticationError` | key 无效或缺失 |
| `InvalidParameter` | 参数不合法（看 `param` 字段）；`TaskTypeConstraint` / `TaskTypeMismatch` = 实际任务类型与 `omni_reference_task_type` 声明不符 |
| `MissingParameter` | 缺必填参数 |
| `RateLimit` | 限流，稍后重试 |
| `QuotaExceeded` / `InsufficientBalance` | 配额/余额不足 |
| `SensitiveContentDetected` | 内容风控（含真人脸参考素材） |

## 开发

```
_common/ark_api.py                SDK 内核（单文件零依赖；_tools/sync-common.py 分发到各节点目录）
nodes/ark-api/tests/test_ark_smoke.py   冒烟测试（不发真实请求）
```

```bash
python3 _tools/sync-common.py                       # 分发 _common → 各节点目录
python3 nodes/ark-api/tests/test_ark_smoke.py       # 46 项单测
python3 _tools/build-widget.py <节点目录>            # 仅当加了 ui/widget-def.js 时需要
```

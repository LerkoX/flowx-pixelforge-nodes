# flowx-minimax-nodes

MiniMax 官方开放平台 API 的 FlowX 节点集。**纯客户端节点**——节点执行机直连
MiniMax 云端，不依赖 flowx 推理服务（无 server_op.py、无 service_url），产物落盘
`~/flowx-output` 供画布播放。

> API 事实来源：`MiniMax-AI/MiniMax-MCP`、`MiniMax-AI/cli` 官方仓库源码（2026-12 核实）。
> SDK 内核 `lib/minimax_api.py` 为单文件零依赖实现（纯标准库）。

## 节点一览

| 节点 | 云端端点 | 说明 |
|---|---|---|
| `mm-video-generate` | `/v2/video_generation` + 轮询 | **MiniMax-H3 云端版**（首帧/尾帧/参考图≤9/参考视频≤3/参考音频≤3），Hailuo 系列走 v1；submit_wait / submit_only 双模式；本地媒体超限自动上传转 `mm_file://`。**1.1.0 起只做提交+轮询+落盘**，其余全部由下列编排节点绑定 |
| `mm-image-load` | —（纯本地） | 图片加载 + 云端约束预检 + **画布预览**（就地缩略图 / 直读本地 / 执行后结果预览）；输出 path 接 refs/frames |
| `mm-video-prompt` | —（纯本地） | 提示词整理 + 长度校验（H3 ≤7000）+ 参考标签/声音描述提示 |
| `mm-video-size` | —（纯本地） | resolution / ratio / duration 按模型校验（H3 / Hailuo-02 / T2V-01 系） |
| `mm-video-refs` | —（纯本地） | 参考媒体编排：image_1..image_9 接 `mm-image-load.path`，+ 参考视频/音频；校验 ≤9/≤3/≤3、总数 ≤12、音频须搭配图或视频、时长与体积 |
| `mm-video-frames` | —（纯本地） | 首帧/尾帧（各 ≤1，与参考媒体模式互斥） |
| `mm-api-auth` | —（纯本地） | api_key / region / model / wait_mode / 轮询 / 落盘目录，多流水线共用；key 不打印 |
| `mm-video-query` | `/v2/query/video_generation/{id}` | 查询任务状态并可选下载；配合 submit_only / 取回中断遗留任务 |
| `mm-image-generate` | `/v1/images/generations` | MiniMax-H3-Image 文生图（area 1K/2K/4K，n≤10，长轮询 ~610s） |
| `mm-image-edit` | `/v1/images/edits` | H3-Image 编辑：1~16 参考图 + `<Picture N>` 语法（角色卡/换装/多图融合） |
| `mm-tts` | `/v1/t2a_v2` | TTS（speech-2.8-hd，30+ 音色，情感/语速），给视频配对白（H3 prompt 写台词会烧字幕进画面）。请求体走 `voice_setting`+`audio_setting` 嵌套结构（平铺字段在订阅 key 网关报 `2013 empty field`，SDK 已内置嵌套优先 + 平铺回退） |
| `mm-stt` | `/v1/speech_to_text` | 语音识别（json/verbose_json/srt/vtt），srt 直接落盘进字幕流水线。默认模型 `asr-1.0`（订阅 key 只开放这个；报 invalid model 时自动回退 `speech-02-stt`） |
| `mm-file-upload` | `/v1/files/upload` | 上传拿 file_id，媒体处写 `mm_file://<id>` 引用。默认 `purpose=file_input`；部分订阅 key 只开放 retrieval/fine-tune/voice_clone 且限制扩展名（此时大媒体请改用 http(s) URL） |
| `mm-account` | `/account/query_balance` 等 | 余额/配额查询（调试鉴权） |

## 快速开始

1. **API key**：[开放平台](https://platform.minimaxi.com)（国内）/ [platform.minimax.io](https://platform.minimax.io)（国际）创建。
   **key 与区域必须匹配**：国内 key → region `cn`；国际 key → region `global`。
   - key 可填节点 `api_key` 参数，或预置执行机环境变量 `MINIMAX_API_KEY`
   - **订阅（TokenPlan）key 也能跑 H3 视频/图像**（2026-12-31 真机实测，cn 区）；但各账号开放的模型/用途不同，见下节
2. `flowx-studio node import --type folder --path <节点目录>`（或批量导入全部 `mm-*` 目录）
3. 画布接线：媒体文件用 `load-image`/`load-video` 落盘路径传入；产物路径接 `save-video` 类节点或直接在节点 widget 预览播放


## H3 视频拆分编排（1.1.0 起）

`mm-video-generate` 从「16 参数大节点」拆成 **生成 + 6 个纯本地编排节点**（照 magi2 范式），
画布上每个环节可见、可单独调，约束在提交前就拦掉：

```
mm-image-load ×N ──path──> mm-video-refs ──ref_images/ref_videos/ref_audio──┐
                          mm-video-frames ──first_frame/last_frame──────────┤（与 refs 互斥）
mm-video-prompt ──prompt────────────────────────────────────────────────────┤
mm-video-size ──resolution/ratio/duration───────────────────────────────────┤
mm-api-auth ──model/wait_mode/region/api_key/poll_interval/prefix/out_dir───┤
                                                                            ▼
                                                              mm-video-generate ──> file_path
```

- 生成节点**不再内置任何字面默认值**：缺参数会直接点名该接哪个节点（如「缺少 duration —— 请接 mm-video-size」）。
- 图片逐张走 `mm-image-load`（画布每张都看得见，不会路径填错却不知道）；`mm-video-refs` 的编号顺序即 `<Picture N>` 顺序。
- 预览三件套：`kind:'file'` 就地缩略图 + `mediaImageParam` 直读本地 + 执行后 `emit_media(kind="result", path=...)`。
- 单测：`python3 nodes/mm-api/tests/test_mm_split.py`（31 例，不发网络请求）。

## 关键约束（云端硬性）

- H3 视频：prompt ≤7000 字符；duration 4~15s；首/尾帧各 ≤1 与参考媒体**互斥**；
  参考图 ≤9（256~5760px）、参考视频 ≤3（各 2-15s，总 ≤15s）、参考音频 ≤3；混合总数 ≤12
- 媒体体积：image ≤30MB / video ≤50MB / audio ≤15MB（data URI 时）；请求体 ≤64MB（超限本 SDK 自动转上传）
- 轮询纪律：≥10s/次；任务 lifecycle `queued → running → succeeded/failed/cancelled/expired`
- 终止执行不会取消云端任务（无 cancel 端点）：节点保留 task_id，用 `mm-video-query` 取回
- 错误速查：`1004` key/区域不匹配 · `1002` 限流等 60s · `1008` 余额不足 ·
  `1026/1027` 内容风控 · `2013` 参数不合法或套餐不支持（invalid params / empty field / unknown model）· `2038` 需实名

## 账号能力差异（2026-12-31 真机实测，订阅/TokenPlan key，cn 区）

| 能力 | 表现 | 处置 |
|---|---|---|
| H3 视频 `/v2/video_generation` | ✅ 4s/768P 参考图模式 ~2 分钟出片 | 正常用 |
| H3-Image 文生图/编辑 | ✅ 1K 约 11~13s | 正常用；`image-01` 该账号未开放（只有 MiniMax-H3-Image / -Highspeed） |
| TTS `/v1/t2a_v2` | ✅ 但**只认嵌套 `voice_setting`+`audio_setting`**（平铺报 `2013 empty field`） | SDK 已改为嵌套优先 + 平铺回退 |
| STT `/v1/speech_to_text` | ✅ 但只开放 `asr-1.0`（`speech-02-stt` 报 invalid model） | 默认模型已改 `asr-1.0` + 自动回退 |
| 文件上传 `/v1/files/upload` | ⚠️ 通用 `file_input` 被拒，只开放 retrieval/fine-tune/voice_clone 且限制扩展名 | 报错时给出可选 purpose；大媒体改用 http(s) URL |
| 文本模型 | ✅（`/v1/models` 可见 MiniMax-M4/M3 等） | — |

## 开发

```
_common/minimax_api.py     SDK 内核（单文件，全部节点共用；_tools/sync-common.py 分发到各 mm-* 目录）
_common/flowx_client.py    flowx 节点客户端
tests/test_sdk_smoke.py    SDK 冒烟测试（不发真实请求）：python3 nodes/mm-api/tests/test_sdk_smoke.py
```

改共享代码后的部署顺序（缺一不可，否则旧副本继续生效）：

```
python3 _tools/sync-common.py        # 分发 _common/minimax_api.py → nodes/mm-api/mm-*/minimax_api.py
for d in nodes/mm-api/mm-*/; do flowx-studio node import --type folder --path $PWD/$d --overwrite; done
```

## 已知边界

- 纯客户端无实时预览帧（那需要推理服务中转）；执行中看画布日志 `[poll] status=...`，成功后 widget 内嵌播放器可播
- `mm-video-generate` timeout 2400s；H3 云端生成实测 5~15 分钟+/单任务
- region `auto`：鉴权类失败自动换区重试一次（仅提交前失败时，防重复扣费）

# flowx-minimax-nodes

MiniMax 官方开放平台 API 的 FlowX 节点集。**纯客户端节点**——节点执行机直连
MiniMax 云端，不依赖 flowx 推理服务（无 server_op.py、无 service_url），产物落盘
`~/flowx-output` 供画布播放。

> API 事实来源：`MiniMax-AI/MiniMax-MCP`、`MiniMax-AI/cli` 官方仓库源码（2026-12 核实）。
> SDK 内核 `lib/minimax_api.py` 为单文件零依赖实现（纯标准库）。

## 节点一览

| 节点 | 云端端点 | 说明 |
|---|---|---|
| `mm-video-generate` | `/v2/video_generation` + 轮询 | **MiniMax-H3 云端版**（首帧/尾帧/参考图≤9/参考视频≤3/参考音频≤3），Hailuo 系列走 v1；submit_wait / submit_only 双模式；本地媒体超限自动上传转 `mm_file://` |
| `mm-video-query` | `/v2/query/video_generation/{id}` | 查询任务状态并可选下载；配合 submit_only / 取回中断遗留任务 |
| `mm-image-generate` | `/v1/images/generations` | MiniMax-H3-Image 文生图（area 1K/2K/4K，n≤10，长轮询 ~610s） |
| `mm-image-edit` | `/v1/images/edits` | H3-Image 编辑：1~16 参考图 + `<Picture N>` 语法（角色卡/换装/多图融合） |
| `mm-tts` | `/v1/t2a_v2` | TTS（speech-2.8-hd，30+ 音色，情感/语速），给视频配对白（H3 prompt 写台词会烧字幕进画面） |
| `mm-stt` | `/v1/speech_to_text` | 语音识别（json/verbose_json/srt/vtt），srt 直接落盘进字幕流水线 |
| `mm-file-upload` | `/v1/files/upload` | 上传拿 file_id，媒体处写 `mm_file://<id>` 引用 |
| `mm-account` | `/account/query_balance` 等 | 余额/配额查询（调试鉴权） |

## 快速开始

1. **API key**：[开放平台](https://platform.minimaxi.com)（国内）/ [platform.minimax.io](https://platform.minimax.io)（国际）创建。
   **key 与区域必须匹配**：国内 key → region `cn`；国际 key → region `global`。
   - MiniMax-H3 需要 **Pay-as-you-go 按量付费 key**（2013 错误 = OAuth/TokenPlan 不支持）
   - key 可填节点 `api_key` 参数，或预置执行机环境变量 `MINIMAX_API_KEY`
2. `flowx-studio node import --type folder --path <节点目录>`（或批量导入全部 `mm-*` 目录）
3. 画布接线：媒体文件用 `load-image`/`load-video` 落盘路径传入；产物路径接 `save-video` 类节点或直接在节点 widget 预览播放

## 关键约束（云端硬性）

- H3 视频：prompt ≤7000 字符；duration 4~15s；首/尾帧各 ≤1 与参考媒体**互斥**；
  参考图 ≤9（256~5760px）、参考视频 ≤3（各 2-15s，总 ≤15s）、参考音频 ≤3；混合总数 ≤12
- 媒体体积：image ≤30MB / video ≤50MB / audio ≤15MB（data URI 时）；请求体 ≤64MB（超限本 SDK 自动转上传）
- 轮询纪律：≥10s/次；任务 lifecycle `queued → running → succeeded/failed/cancelled/expired`
- 终止执行不会取消云端任务（无 cancel 端点）：节点保留 task_id，用 `mm-video-query` 取回
- 错误速查：`1004` key/区域不匹配 · `1002` 限流等 60s · `1008` 余额不足 ·
  `1026/1027` 内容风控 · `2013` 套餐不支持（H3 需按量 key）· `2038` 需实名

## 开发

```
lib/minimax_api.py     SDK 内核（单文件，全部节点共用）
_common/flowx_client.py  flowx 节点客户端（来自 flowx-pixelforge-nodes）
_common/widget-base.js   widget 通用基座（同上）
_tools/sync-lib.py       共享库分发：改 SDK/flowx_client 后运行，再全量重新 import
_tools/build-widget.py   widget 构建：_common/widget-base.js + <node>/ui/widget-def.js
tests/test_sdk_smoke.py  SDK 冒烟测试（不发真实请求）：python3 tests/test_sdk_smoke.py
```

改共享代码后的部署顺序（缺一不可，否则旧副本继续生效）：

```
python3 _tools/sync-lib.py
for d in mm-*/; do flowx-studio node import --type folder --path $PWD/$d --overwrite; done
```

## 已知边界

- 纯客户端无实时预览帧（那需要推理服务中转）；执行中看画布日志 `[poll] status=...`，成功后 widget 内嵌播放器可播
- `mm-video-generate` timeout 2400s；H3 云端生成实测 5~15 分钟+/单任务
- region `auto`：鉴权类失败自动换区重试一次（仅提交前失败时，防重复扣费）

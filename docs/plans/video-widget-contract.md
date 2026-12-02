# 视频类节点画布控件契约（胶片条 / 视频对比区）

- 定稿：2026-11-27（exec 2182 / WT_A）
- 修订：2026-11-27（exec 2182 / WT_D）——**分层改版**：节点内回退轻预览，
  胶片条/帧号/播放控制/单帧步进全部收进点击弹窗（用户反馈「节点画布 UI 太复杂」）
- 实现位置：`_common/widget-base.js`（`createVideoScrubber` / `attachScrubber` /
  `buildLightboxShell` / `buildVideoLightbox` / `buildCompareVideoLightbox` /
  `videoCompare` 区 / `mediaVideoParam` 区），产物为各节点 `ui/node-widget.js`
- 消费者：`video-compare` 节点包（另一分支交付）；本文档即该分支的实现依据，
  **必须逐条对齐，不得自行改键名/语义**

### 分层总则（改版核心，先读这条）

| 位置 | 形态 | 有什么 |
|---|---|---|
| **节点内**（画布上） | **轻预览** | 视频静音停在首帧（`preload=metadata`，无原生 controls）；对比节点只保留「分割线拖动 + A/B 角标」核心对比形态；进度条/中断按钮照旧 |
| **弹窗**（点击放大） | **全功能** | 弹窗内视频挂 `createVideoScrubber`（16 格胶片条 + 拖动 seek + 帧号 + ▶/⏸/静音控制行）；对比弹窗另有分割线 + 单帧步进 + 同步播放；保留 ✕ / ⛶ 全屏 / Esc / 点遮罩关闭 |
| 执行中（running） | 保持现状 | 过程视频还在写盘：`prevVideo` 保留原生 controls（抽帧只会得到半截/黑帧），点击不弹窗 |

---

## 0. 一页速查

| 项 | 值 |
|---|---|
| 画布侧 spec 键 | `videoCompare: ['<左输入键>', '<右输入键>']`（数组，长度 ≥2） |
| 节点物化 kinds | `input_a`（左/A 侧）、`input_b`（右/B 侧） |
| `props.media` 键 | `media.input_a`、`media.input_b`（值为**同源 URL**） |
| 降级链键 | `outputs.__inputs_resolved` 的 JSON 键 = 与 spec 同名的输入键（如 `video_a`/`video_b`） |
| 结果预览 | `emit_result_preview(url, oid, tok, kind='videos')`（可选；无预览也能显示对比区） |
| 显示判据 | `cur.execution` 存在 且（有 preview 时 `progress>=1`；无 preview 时 `status==='success'`） |
| 主时钟 | 左侧（A）视频；右侧（B）跟随，偏差 >0.05s 校正（**在对比弹窗内**） |
| 帧号 | 对比弹窗控制行「f N / M」；单视频弹窗胶片条内「第 N 帧 / 总帧数 · t 秒」 |
| 节点内 | 轻预览：静音首帧 + 分割线 + A/B 角标；**不出现**控制行/胶片条/帧号 |
| 弹窗 | `buildVideoLightbox`（单视频）/ `buildCompareVideoLightbox`（A/B 对比），共用 `buildLightboxShell` 外壳 |

---

## 1. spec 键名与形态（`<node>/ui/widget-def.js` 里的 `WIDGET_SPEC`）

```js
const WIDGET_SPEC = {
  icon: '🎬',
  title: '视频对比',
  fields: [ /* 参数控件照常 */ ],
  // ① 视频对比区：['左输入键', '右输入键']，顺序即语义（[0]=A 侧/左，[1]=B 侧/右）
  videoCompare: ['video_a', 'video_b'],
  // ② （可选）fps 提示：不给就依次用 outputs.fps → requestVideoFrameCallback
  //     估算 → num_frames/时长 → 24 兜底
  videoFps: 24,
}
```

可选键（三个互不影响，可单独使用）：

| spec 键 | 形态 | 作用 |
|---|---|---|
| `videoCompare` | `[string, string]`（长度 <2 视为未声明） | 节点内 A/B 轻预览对比区（分割线 + 角标）；点击进对比弹窗（双联动播放 + 单帧步进 + 左侧胶片条主时钟） |
| `videoFps` | `number`（0 或缺失 = 不指定） | 胶片条/帧号的 fps 提示，也是 A/B 单帧步进的步长来源 |
| `mediaVideoParam` | `string`（参数键名，如 `'video_path'`） | 参数里的**本地视频路径**内嵌轻预览（Studio 媒体端点，静音首帧）+ 点击/⛶ 进弹窗；绑定态（`{{ }}`）只显示占位提示 |
| `mediaVideoOutput` | `string`（输出键名，如 `'file_path'`） | 落盘结果视频内嵌轻预览 + 点击/⛶ 进弹窗（与 `mediaVideoParam` 只能选其一，同时声明时 `mediaVideoParam` 优先） |

> `load-video` 已声明 `mediaVideoParam: 'video_path'`（并把 `video_path` 的 `kind:'file'`
> 字段标了 `noPreview: true`，避免同一文件出现两个播放器）；`save-video` /
> `video-concat` 用 `mediaVideoOutput: 'file_path'`。
>
> **弹窗是唯一带全功能控件的播放位**（2026-11-27 改版，此前相反）：
> `buildVideoLightbox`（单视频）与 `buildCompareVideoLightbox`（A/B 对比）都用
> `buildLightboxShell` 外壳，弹窗内视频一律挂 `createVideoScrubber`——胶片条 +
> 拖动 seek + 帧号 + ▶/⏸/静音控制行。抽帧能力不可用时不报错，`attachScrubber`
> 把原生 controls 交回该 `<video>`（单视频弹窗），对比弹窗则由下方控制行接管。

### 1.1 同一段视频只放一个播放器（去重规则）

节点上可能出现三个潜在播放位：① `kind:'file'` 字段的内嵌预览；② 媒体区
（`mediaVideoParam`/`mediaVideoOutput`）；③ 上方预览区 `prevVideo`。避免重复：

- 声明了 `mediaVideoParam` 的节点，应给对应 `kind:'file'` 字段加 `noPreview: true`
  （上传/拖入/路径说明保留，只是不再单独贴播放器）；
- `mediaVideoParam` 的媒体区在「预览区正在播视频」时自动隐藏（`prevVideo` 与服务端
  对象是同一份字节），仅保留路径说明行；
- `mediaVideoOutput`（save-*/video-concat）不参与去重：它们的产出就是本地文件，
  通常也没有 video 预览。
- 绑定态细节：`mediaVideoParam` 绑**流水线参数**时按 `paramSources[key].paramValue`
  播（与 `kind:'file'` 控件 `effPath` 同口径）；绑上游节点输出时只能等运行时 ⇒ 显示
  「视频路径由绑定提供，执行后可见」占位。

---

## 2. 数据源优先级（照抄 `compareInput` 链路）

画布取某侧视频的 URL，按顺序尝试，第一条命中即用：

1. **物化产物（首选、持久）**：`props.media[kind]`
   - `videoCompare`：`props.media['input_a']` / `props.media['input_b']`
   - 值形态：Studio 媒体缓存给出的**同源 URL**，形如
     `/api/v1/media/file?path=<urlencode(路径)>&t=<毫秒时间戳>`
   - widget 兼容**本机路径**形态（值不以 `/`、协议或 `blob:`/`data:` 开头时自动经
     `/api/v1/media/file?path=` 包装），但节点包不应依赖这一点
2. **节点级代理实时拉取（降级）**：`props.outputs.__inputs_resolved` 里该侧输入键的
   对象 ID → `GET /api/v1/executions/{execId}/nodes/{nodeId}/service-proxy?path=/videos/{id}&method=GET`
   - `__inputs_resolved` 的值可以是字符串 ID，也可以是 `{"id": "..."}` / `{"$id": "..."}`
3. 两条都拿不到 → 该侧视为「不可用」（见 §5 文案）

**为什么必须先物化**：推理服务的 VIDEO 对象是**内存态**，GC / 服务重启 / 对象 TTL
（1 小时）之后 `/videos/{id}` 必 404。物化产物落在 Studio 媒体缓存（TTL 72h），
刷新页面 / Studio 重启 / 推理服务重启后仍可播。`image-compare` 的「原图缩在左边 /
原图加载失败」历史事故即源于只走降级链。

---

## 3. 节点侧 `main.py` 契约（`video-compare` 分支按此实现）

### 3.1 物化输入视频（必须做）

```python
from flowx_client import emit, emit_media, host_base, param, token

def main():
    base = param("service_url").rstrip("/")
    host = host_base(base)          # Studio 宿主机可达地址（docker 节点必用）
    tok = token()
    va = param("video_a")           # 左/A 侧 VIDEO 对象 ID
    vb = param("video_b")           # 右/B 侧 VIDEO 对象 ID

    for kind, oid in (("input_a", va), ("input_b", vb)):
        if not oid:
            continue
        emit_media(
            kind,                                   # ← kind 必须是 input_a / input_b
            url=f"{host}/videos/{oid}",             # ← 推理服务视频端点（host_base 构造！）
            mode="replace",                         # ← **必须显式给**（缺省非 frame 类按 append！）
            name=f"{kind}.mp4",                     # ← 带 .mp4 扩展名，Studio 按扩展名回 Content-Type
            mime="video/mp4",
            tok=tok, base=host,
        )

    emit(video_a=va, video_b=vb,
         __inputs_resolved=json.dumps({"video_a": va, "video_b": vb}, ensure_ascii=False))
```

要点（每条都对应一个真实坑）：

- **`mode="replace"` 必须显式给**：Studio 的 `media_marker` 缺省推导是
  「`frame`→replace，其它 kind→append」。`append` 会按时间戳生成**新文件**并让
  `media.input_a` 指向最新那份（旧文件堆积），语义上是「序列」而不是「当前 A 侧」。
- **`name` 要带视频扩展名**（`input_a.mp4`）：Studio 物化时按 `Content-Type` 补扩展名
  （`video/mp4` → `.mp4`），但显式给 name 更稳；**扩展名决定
  `GET /api/v1/media/file` 回什么 Content-Type**，`.jpg` 会让 `<video>` 拒播。
- **`url` 必须经 `host_base(base)` 构造**：docker 节点的 `service_url` 是容器内网地址，
  Studio 拉不到（gate I 亦要求声明 `service_url_host` 参数）。
- **`emit_media` 只发 marker 行，不进 outputs/metadata**；媒体字节走 HTTP 通道，
  严禁 base64 塞进 outputs。
- 同一节点重复 `emit_media` 同 kind 是**覆盖式**（只保留最新一份）。

### 3.2 结果预览（可选）

`video-compare` 本身通常没有「结果视频」。若要给画布一个总览预览：

```python
emit_result_preview(host, oid, tok, kind="videos")   # kind='videos' → 画布用 <video> 渲染
```

`kind='videos'` 是 `emit_result_preview` 的既有参数（images/videos 二选一），
它产出的是 `FLOWX_MEDIA{kind:"frame"}` + `/videos/{oid}` 的 URL。**不给也完全正常**：
对比区的显示判据对「无 preview 的节点」退化为 `status === 'success'`（见 §4）。

### 3.3 `__inputs_resolved` 的 JSON 键

键 = **与 `videoCompare` 数组里同名的输入键**，值 = 推理服务对象 ID：

```json
{"video_a": "abc123", "video_b": "def456"}
```

画布按 `resolved[spec.videoCompare[0]]` / `[1]` 取值，因此键名必须与节点输入参数名
一致（`video_a`/`video_b` 只是推荐命名，真正绑定的是 spec 数组里的字符串）。

---

## 4. 显示判据（何时出现对比区）

```
显示的充要条件：
  cur.execution 存在
  且 预览完成：
      有 preview.url  →  typeof progress !== 'number' || progress >= 1
      无 preview.url  →  cur.status === 'success'
  且 A/B 至少一侧拿到 URL（§2 的 1 或 2）
```

- 显示时**自动隐藏上方预览区**（`prevWrap`），与 `compareInput` 行为一致
  （避免同一帧/视频在节点上出现两遍）。
- 执行中（`progress < 1` 且 status=running）不显示：过程视频还在写盘，抽帧/对齐都会
  拿到半截内容。
- 两侧都拿不到 URL 时**整块隐藏**（不留空壳分割线）；只有一侧时退化为单视频铺满 +
  分割线隐藏 + 提示文案（见 §5）。

---

## 5. 降级与失败文案

| 情形 | 画布行为 |
|---|---|
| 某侧 `props.media.*` 缺失、`__inputs_resolved` 也无该键 | 该侧标记「不可用」，提示 `A 侧（video_a）视频不可用：未物化且推理服务对象已驱逐` / B 侧同理；另一侧仍显示 |
| 两侧都不可用 | 整个对比区隐藏 |
| URL 有但加载失败（404/解码失败） | `<video>` 的 error 事件 → 同一提示文案（replace `/videos/` 代理 URL 404 最常见） |
| 无 `requestVideoFrameCallback` / 无 canvas 2d / 抽帧抛错 | **胶片条自我移除**（`createVideoScrubber` 返回 `null`），弹窗不炸：单视频弹窗把该 `<video>` 交回原生 `controls`（仍可播放/拖进度）；对比弹窗的 A 侧不叠原生 controls（由弹窗内控制行接管）。**节点内本来就没有胶片条/控件**，不受影响 |
| 本地媒体区（`mediaVideoParam/Output`）绑定态 `{{ }}` | 绑流水线参数时按 `paramValue` 出轻预览；绑上游节点输出时显示占位提示「视频路径由绑定提供，执行后可见」 |
| 执行中（running）的预览视频 | 保持现状：`prevVideo` 保留原生 `controls`（过程帧还在写盘，抽帧只会得到半截/黑帧），点击不弹窗 |
| 本地源视频 + 预览区已在播同一视频 | 媒体区自动隐藏（只留路径说明行），避免两个播放器 |

`createVideoScrubber` 的全流程包在 `try/catch` 里，**任何异常都不允许冒泡中断整块渲染**
（DOM stub 测试环境即靠这条通过）。

---

## 6. 同步语义（A/B 两侧，**在对比弹窗内**）

> 节点内没有播放/步进入口：对比区只是轻预览（首帧 + 分割线 + 角标），
> 点击后由 `buildCompareVideoLightbox` 提供下列全部同步能力。

- **主时钟 = 左侧（A）**：`onSeek` 把 `B.currentTime` 硬对齐到 `A.currentTime`
  （clamp 到 B 的 `duration - 0.001`）。
- **播放联动**：控制行 `▶ 播放` / `⏸ 暂停` 同时驱动两侧；A 的 `play` 事件会尝试拉起 B。
- **漂移校正**：A 的 `timeupdate` + 播放期 200ms 轮询，若 `|A.t - B.t| > 0.05s` 则把
  B 拉齐（阈值即 `0.05s`，写死在 widget 里）。
- **单帧步进**：`◀ 帧` / `帧 ▶` 暂停两侧后按 `1/fps` 秒步进 A，再硬同步 B；
  `fps` 取值顺序 = 胶片条估得值 → `videoFps`/`outputs.fps` → `num_frames / duration` → 24。
- **帧号**：`f N / M`，`M = round(A.duration × fps)`（`duration` 未知时显示 `f N / ?`）。
- **A 侧胶片条**（`showControls:false` 模式）：16 格缩略图 + 播放头，作为精确定位入口；
  A 是叠加层（clip-path 裁左半），胶片条挂在它下方的独立宿主里；B 侧不挂胶片条
  （避免双份 UI）。
- **关闭即清理**：`overlay.__cleanup` 里停 200ms 轮询、摘 window 拖拽监听、销毁胶片条
  ——宿主 `closeLightbox` 会调它，节点不需要知道细节。

---

## 7. 与 `compareInput`（图像对比）的差异

| 项 | `compareInput` | `videoCompare` |
|---|---|---|
| spec 形态 | 单个键名字符串（`'image'`） | 双键数组（`['video_a','video_b']`） |
| 物化 kind | `input`（`emit_input_media`） | `input_a` / `input_b`（`emit_media` 手工发） |
| 右/结果侧来源 | `preview` 最终帧（图片） | 另一个输入视频（`media.input_b`） |
| 显隐判据 | 必须 `preview.url` 存在且完成 | 无 `preview.url` 时按 `status==='success'` |
| 交互 | 拖分割线 + 点击放大对比窗 | 节点内：拖分割线（轻预览）；点击进对比弹窗：分割线 + 双联动播放 + 单帧步进 + A 侧胶片条 |
| 失败提示 | 「原图加载失败（对象已驱逐且未物化，仅显示结果）」 | 分侧提示（见 §5） |

---

## 8. 自测清单（合并前必跑）

```bash
python3 _tools/build-widget.py --all            # 重烘焙全部 bundle（改 widget-base 后必须）
python3 _tools/build-widget.py --all --check    # 应全部「产物最新」
python3 check-bundle.py                         # 含 gate G/H/K/L（产物对表 + 交互回归）
node _tools/test-widget-ui.mjs                  # 有 ✅ widget UI 回归全部通过
```

第四节（`test-widget-ui.mjs` §8）已把本契约固化为回归：

1. 任一视频节点（声明 `mediaVideoParam`/`mediaVideoOutput`）在 DOM stub 环境
   mount/unmount 不抛；**节点内可见视频一律轻预览**（无原生 `controls`、`muted`、
   `preload='metadata'`、保留 `loop`、无 canvas 胶片条）；
2. `createVideoScrubber` 完整路径：16 格缩略图全部画上、帧号格式
   `第 N 帧 / 总帧数 · t 秒`、点按胶片条 seek 到对应时间、`onSeek` 回传秒值、
   播放头跟随；
3. **弹窗=全功能**：点击媒体区视频 / ⛶ / 预览视频都能开弹窗（✕ 与 ⛶ 在场），
   stub 环境 scrubber 降级为原生 `controls` 且不抛；可抽帧的假视频下弹窗内确有
   16 格胶片条 + 帧号 + `▶`/`🔊` 控制行；✕ / Esc / 点遮罩三条途径都能关；
4. **节点内对比区=轻预览**：只有分割线（`cursor:ew-resize` + `⇄`）与 `A`/`B` 角标；
   **不得**再出现 `▶ 播放` / `◀ 帧` / `帧 ▶` / `f N / M` / 胶片条缩略格；点击对比区
   进对比弹窗，弹窗内才有控制行 + 帧号 + 两侧视频 + 分割线；
5. 物化优先（`media.input_a` 生效）→ 无物化时降级节点代理 `/videos/{id}` →
   两侧都缺时隐藏 → 单侧缺失时给提示文案并退化单视频 → 执行中不显示。

---

## 9. 已知约束（不要试图在节点侧绕过）

1. **kind 是不透明标签**：Studio 只解释 `mode` 与 `source`，新增 kind 无需改 Studio；
   但同一 `(execution, node, kind)` 只会保留最新一份 —— `input_a`/`input_b` 天然
   一对一，不要用 `append`。
2. **`media` 值只含「最近一次执行」的那份**：切换执行实例时画布会重新拉
   `/executions/:id/nodes` 重建 `media`，节点包不必自己做缓存。
3. **不要在 `outputs` 里塞视频 URL/base64**：画布只认 `props.media` 与
   `preview`，`outputs` 里的大对象会撞 execution 快照体积。
4. **画布抽帧是浏览器行为**：`/videos/*` 与 `/api/v1/media/file` 都是同源 URL，
   canvas 不会被污染（无需 `crossOrigin`）；若将来改成跨域直连，需同步加
   CORS 头，否则 `drawImage` 会抛安全错误并触发降级（视频仍能播，只是没有胶片条）。
5. **胶片条抽帧开销**：每个 scrubber 会建一个隐藏副 `<video>` 做 16 次 seek，完成后
   立即释放（`removeAttribute('src') + load()`）。**节点内不再挂 scrubber**，只有弹窗
   挂一个——同一时刻最多一个弹窗，因此天然不会重复抽帧；别为「节点内也想要胶片条」
   再加一份（这正是 2026-11-27 被砍掉的复杂度）。
6. **弹窗是覆盖层**：`document.body` 直挂 `position:fixed` 遮罩，`z-index:9999`；
   关闭走宿主 `closeLightbox()`（✕ / Esc / 点遮罩都会调它），弹窗自己把
   `overlay.__cleanup` 里的定时器/监听/胶片条清掉。不要在节点 DOM 里内联弹窗。

# 节点 Widget 浅色主题适配调查报告

- 调查时间：2026-11-27（exec 2147 / WT2，只读探查节点，未改任何业务代码）
- 涉及仓库：
  - `flowx-pixelforge-nodes`（本仓，节点 widget 产物）
  - `flowx-studio`（`web/src`，画布宿主，只读引用）
  - `flowx-vibe-coding`（跨仓同源副本，附带结论）
- 问题现象（浅色模式浏览器实测）：widget 正文 `color: rgba(255,255,255,0.85)`（白字压浅灰节点面不可读）、代码 chip `background: rgba(0,0,0,0.3)`。pi-vibe-coding 节点结论区（`.vibe-md`）是典型受害者。

---

## ① Widget 渲染链路与 theme 传递实况

### 1.1 装载链路（flowx-studio 侧）

```
flowx.json "ui": { "entry": "ui/node-widget.js", width, height, collapsed, apiVersion: 1 }
        │
        ▼
GlowNode.tsx（web/src/components/GlowNode.tsx）
  hasUI = !!(ui.entry && nodeDbId)
  url = buildWidgetUrl(nodeDbId, entry, nodeUpdatedAt)
      = /api/v1/nodes/<id>/ui/node-widget.js?v=<updatedAt>   ← ?v= 即缓存破坏键
        │
        ▼
ModuleNodeWidget.tsx（web/src/components/ModuleNodeWidget.tsx）
  loadWidgetBundle(url)：
    · 模块级缓存 moduleCache（同 URL 只加载一次，同包多实例共享）
    · 串行加载队列 loadQueue（IIFE 经全局槽位注册，并发会串扰）
    · 先 `await import(url)`（ESM），失败回退 <script> 标签
    · mount 函数来源：ESM default export || window.FlowXNodeWidget.define() 注册的 __flowxPendingWidget
    · 加载失败自动重试 2 次（1.5s/4s，URL 追加 _retry= 绕开 Chrome 失败缓存）
  mount(containerRef.current, propsRef.current) → 返回 { update, unmount }
  propsKey = JSON.stringify(widgetProps) + (onParamsChange ? '|rw' : '|ro')
  propsKey 变化 → handle.update(props)
  url 变化（重新 import 节点后 updatedAt 变）→ 卸载重挂
```

### 1.2 Widget DOM 挂载层级与 CSS 隔离

```
<div 节点卡片  bg-[var(--node-surface)] border-white/10>      ← GlowNode 外壳（浅色已修好）
  └─ <div mt-2 pt-2 border-t border-white/10>               ← 内嵌 UI 区
      └─ <div relative style={width,height}>                ← ModuleNodeWidget 外层
          └─ <div nodrag nowheel rounded-lg overflow-hidden>← containerRef，widget mount 点
              └─ widget 自建 DOM（全部内联 style / cssText）
```

- **CSS 隔离：没有**。无 Shadow DOM、无 scoped 样式、无 iframe。widget 与 Studio 同处一个文档：
  - widget 的样式 99% 是 JS 里拼的**内联 style 字符串**（`h(tag, 'color:rgba(255,255,255,0.85);…')`），不命中任何 Tailwind 类；
  - 唯一的类名样式是 zero123 注入的全局 `<style>`（`.z123-*` 前缀）和 pi-vibe-coding 的 `.vibe-*`/`.vibe-md`；
  - 正因为如此，index.css 里「Tailwind white → `rgb(var(--color-ink))` 随主题翻转」的机制**罩不到 widget 内部**——外壳浅色修好了，widget 内联色原地不动。
- 反向推论（对修复有利）：widget 内联样式里写 `var(--xxx, fallback)` 是合法的，`:root` 上的 CSS 变量对 widget 完全可达——这是「一次定义、全员生效」的技术基础。

### 1.3 widgetProps.theme 传递实况（含一个已确认的缺陷）

- 契约：`NodeWidgetProps.theme: 'dark' | 'light'`（web/src/types/nodeWidget.ts）。
- 产生：`GlowNode.tsx` 的 `widgetProps` useMemo 里 `theme: getCurrentTheme()`（读 `<html data-theme>`，由 SystemPreferencesEffect 写入）。
- 订阅：GlowNode 有 `useSettingsStore((s) => s.systemSettings.theme)`，主题切换会触发 GlowNode 重渲染。
- ⚠️ **缺陷（实测代码级确认）**：`widgetProps` 的 useMemo **依赖数组不含 theme**（依赖为 nodeId/nodeRef/status/inputs/outputs/params/paramSources/onParamsChange/interactive/selectedExecution/preview/media）。主题切换后：
  1. `widgetProps.theme` 仍是挂载时的旧值；
  2. `propsKey`（JSON.stringify）不变 → **不会调 widget 的 `update()`**。
  即：theme 只在首次 mount 时正确，切换主题后 widget 永远收不到新 theme。
- ⚠️ **消费端实况**：本仓 185 个 `ui/node-widget.js` + `_widget-template` **无一处读取 props.theme**（grep `theme` 零命中）。pi-vibe-coding 自定义 widget 同样零命中。
- 结论：当前 theme 传递链是「通了一半的死路」——即使 widget 想响应主题也收不到切换事件。修复方案必须以「CSS 变量自动翻转（不依赖 JS 事件）」为主、「修复 theme memo 让 update() 触发重绘」为辅（canvas 2D 绘制不吃 CSS 变量，必须靠重渲染）。

---

## ② 深色硬编码普查

### 2.0 总览

| 类别 | 数量 | 来源 |
|---|---|---|
| 含 `ui/node-widget.js` 的节点 | **185** | 全仓普查 |
| 其中：由 `_common/widget-base.js` + `ui/widget-def.js` 经 `_tools/build-widget.py` 拼接生成 | **179** | 产物与源同步（`build-widget.py --all --check` 全过） |
| 其中：手写独立 widget | **6** | detail-refine / inference-op / pose-gate / service-monitor / tripo-sr / zero123 |
| 新节点模板 | 1 | `_widget-template/node-widget.js` |
| 跨仓同源副本 | 1 | `flowx-vibe-coding/_common/widget-base.js` 与本仓**逐字节相同**（git-merge/git-worktree 两节点由其生成）；pi-vibe-coding 为独立自定义 widget |

**关键结论：179/185 的 widget 样式全部来自一份文件 `_common/widget-base.js`（2853 行），改这一处 + 重跑构建即全员生效；不存在「各节点内联拷贝需要逐个同步」的问题**（拷贝是构建产物，源头唯一）。

`widget-def.js` 中出现的颜色值经逐一核对**均为业务参数默认值**（投影颜色 `#000000`、抠图底色 `#FFFFFF` 等，见 breakout-compose:18、grid-compose:10、image-montage:15、image-shadow:14、image-watermark:16-17、matting-composite:9），与 UI 配色无关，不在本问题范围。

### 2.1 表 A：`_common/widget-base.js` 硬编码站点（179 个节点的共同源头）

颜色共出现 **119 行**；`rgba(255,255,255,*` 66 处、`rgba(0,0,0,*` 25 处，其余为 hex。按语义分组（行号→当前值）：

| 分组 | 行号 | 当前值 | 说明 |
|---|---|---|---|
| 状态色板 | 105-110 | `#94a3b8 #22d3ee #34d399 #fb7185 #64748b` | STATUS_COLORS（idle/running/success/failed/skipped） |
| 输入框 | 113 | bg `rgba(255,255,255,0.06)` border `rgba(255,255,255,0.14)` color `rgba(255,255,255,0.9)` | INPUT_CSS |
| 字段标签 | 114 | `rgba(255,255,255,0.35)` | LABEL_CSS |
| 按钮 | 115 | bg `0.07` border `0.15` color `0.75` | BTN_CSS |
| 绑定态输入框 | 116 | indigo 系 `rgba(99,102,241,0.08/0.25)` + `rgba(165,180,252,0.95)` | WIRED_INPUT_CSS |
| 图片 lightbox | 305-319 | 遮罩 `rgba(0,0,0,0.85)`；✕ 钮 border `0.25`/bg `0.10`/color `0.85`；hint `0.4/0.45` | 挂 document.body 的全屏弹层 |
| 视频 lightbox | 339-373 | 同上 + 视频底 `#000` | 同上 |
| **widget 容器** | **388-394** | **bg `rgba(255,255,255,0.04)` border `rgba(255,255,255,0.08)` color `rgba(255,255,255,0.85)`** | **mount 根样式＝报告的主诉白字来源** |
| 长文本全屏编辑器 | 448-461 | 遮罩 `rgba(6,8,15,0.97)`；label `0.6`/count `0.3`；textarea bg `0.06` border `0.16` color `0.92`；完成钮 `rgba(99,102,241,0.9)`/`#fff` | 移动端弹层 |
| 对比控件角标 | 493/508 | tag bg `rgba(0,0,0,0.6)` color `0.9` | 「结果/原图」角标 |
| 文件/上传行 | 646-657 | 状态 `0.45`；预览图底 **`rgba(0,0,0,0.3)`**；选取钮 `#a5b4fc`/`rgba(165,180,252,0.4)` | kind:'file' 控件 |
| 模型下拉 | 784-807 | 状态 `0.45`；缩略图底 `rgba(0,0,0,0.3)` | |
| 滑杆 | 884-892 | 值 `0.7`；轨道 `rgba(255,255,255,0.15)` | |
| 复选框 | 967-968 | `rgba(255,255,255,0.75)` | |
| 模型列表 hint | 1007/1022 | `rgba(255,255,255,0.35)` | |
| **曲线编辑器** | **1134-1193** | canvas 底 `rgba(0,0,0,0.35)` border `0.12`；**canvas 内 strokeStyle `rgba(255,255,255,0.07/0.16)`（JS 绘制，不吃 CSS）** | image-curves 等 |
| 通用 hint | 1286-1287 | `rgba(255,255,255,0.4)` | |
| 九宫格/格选 | 1485-1560 | mini 底 `rgba(0,0,0,0.35)`；cell bg `0.06`；序号 `0.25`；选中描边 `#22d3ee` | grid-picker 等 |
| 头部状态行 | 1684-1710 | statusLabel `0.35`；预览图底 `rgba(0,0,0,0.3)` 等 | |
| 预览信息行 | 1752-1791 | `0.4`；媒体盒底 `rgba(0,0,0,0.3)`；遮罩/描边若干 | |
| **缩略图画布** | **1902-2201** | canvas 底 `#0b1220`；**ctx.fillStyle `#0b1220`（JS 绘制 ×2）** | mask-paint 等 |
| 蒙版涂抹区 | 2436-2442 | 底 `rgba(0,0,0,0.35)` 等 | mask-paint |
| 矩阵/选区图 | 2566-2588 | 图底 `rgba(0,0,0,0.3)`；chip 开 `rgba(52,211,153,0.85)`/`#06251a`、关 `rgba(255,255,255,0.12)`/`0.7` | |
| 黑名单列表 | 2632-2652 | `rgba(255,255,255,0.8)` 等 | |
| 高级折叠盒 | 2693 | border `rgba(255,255,255,0.08)` | |
| 输出摘要 | 2714-2756 | 媒体盒底 `rgba(0,0,0,0.3)`；文本 `0.45` 等 | |

其余散点（2100-2749 区间）均为同一色族（`rgba(255,255,255,0.25~0.9)` 文字、`rgba(0,0,0,0.3~0.6)` 媒体/遮罩底、`#0b1220` 画布底、`#22d3ee` 强调），不再逐行列举。

**不吃 CSS 变量的站点（必须 JS 侧解析后重绘）**：曲线编辑器 strokeStyle（1172/1178/1181）、缩略图 ctx.fillStyle `#0b1220`（2100/2201）、以及少量 canvas fillText 颜色。这是「不能只靠 CSS 变量」的唯一技术原因。

### 2.2 表 B：6 个手写 widget（各自的 node-widget.js 内联硬编码）

| 节点 | 文件行数 | 代表站点（行 → 值） | 是否消费 theme |
|---|---|---|---|
| detail-refine | 1586 | 74-76 复制自旧版 base 的 INPUT/LABEL/BTN_CSS；263 容器 color `rgba(255,255,255,0.85)`；181/230 lightbox 白色系；218 `#000` | 否 |
| inference-op | 483 | 21-24 同上；38/44 容器 `0.04`/`0.85`；150 按钮；163/189 文本 `0.85/0.9`；233 预览图底 `rgba(0,0,0,0.3)`；238 lightbox 遮罩 | 否 |
| pose-gate | 663 | 52 正文 `#cdd6e4`；55 `#8b98ad`；59 图底 `#000`；64 主钮 `#7c5cff`/`#fff`；417 标题 `#fff`；426 画布 `#000`；458 面板 `#1b1f2a`/`#dbe3ef` | 否 |
| service-monitor | 369 | 52/58 容器 `0.04`/`0.85`；73 `0.35`；195-196 DIM `rgba(255,255,255,0.4)` | 否 |
| tripo-sr | 4839 | 4691 容器 `background:#14171c`；4693 `#9aa4b2`；4703-4704 `#7cc4ff`/`#2a2f38`/`#c9d2dd`（内嵌 3D 查看器，大面积深色为有意设计） | 否 |
| zero123 | 5415 | 4813 容器 `#11141a`；**4744 起注入全局 `<style>`：`.z123-*` 类**——4749 面板 `#0f1217`、4754 `#e5e9f0`、4757/4763 钮 `#1b2330`/`#c3ccda`、4747 遮罩 `rgba(0,0,0,.78)` | 否 |

注：tripo-sr / zero123 本体是 3D 模型查看器，深色查看区有一定合理性；但**容器文字色**仍需随主题。按 AGENTS.md 记录这 6 个节点当前「不在用」，优先级最低。

### 2.3 表 C：185 个节点全量分类清单（普查覆盖）

**A 类（179 个，共享 `_common/widget-base.js`，改源头+重建即修复）**：
beautify-batch, breakout-compose, brushnet-apply, brushnet-load, catvton-load, catvton-tryon, checkpoint-loader, checkpoint-loader-inpaint, checkpoint-restore, checkpoint-save, clip-text-encode, clip-text-encode-task, clip-vision-load, colorize, colorize-load, cond-average, cond-combine, cond-concat, cond-pack, cond-set-area, cond-timestep-range, controlnet-apply, controlnet-load, echo-node, embedding-load, empty-latent, env-dump, face-mask, face-restore, face-similarity, flux-clip-encode, flux-controlnet-load, flux-detail-refine, flux-dual-clip-load, flux-empty-latent, flux-kontext-edit, flux-lora-load, flux-mask-refine, flux-pulid-face, flux-redux-apply, flux-sampler, flux-unet-load, flux-vae-decode, flux-vae-encode, flux-vae-load, frames-to-video, grid-compose, grid-picker, grounding-detect, grounding-dino-load, h3-text-encode, iclight, iclight-load, image-adjust, image-batch-load, image-batch-save, image-blur, image-channel-extract, image-channel-merge, image-compare, image-composite, image-crop, image-curves, image-flip, image-hsl, image-montage, image-noise, image-pad, image-person-mask, image-rotate, image-shadow, image-sharpen, image-upscale, image-watermark, inference-ensure, instantid-apply, instantid-face-analyze, ipadapter-apply, ipadapter-load, ksampler, ksampler-brushnet, ksampler-inpaint, latent-composite, latent-set-noise-mask, latent-upscale, lease-release, load-audio, load-image, load-video, lora-loader, mask-bbox-crop, mask-feather, mask-from-image, mask-grow, mask-invert, mask-ops, mask-paint, mask-to-image, matting-birefnet, matting-composite, matting-refine, minimax-h3-gen, minimax-h3-lora-load, minimax-h3-pipe, minimax-h3-te-load, minimax-h3-transformer-load, minimax-h3-vae-load, model-unload, motion-loader, preprocess-anyline, preprocess-canny, preprocess-depth, preprocess-face, preprocess-lineart, preprocess-mlsd, preprocess-normal, preprocess-openpose, preprocess-scribble, preprocess-shuffle, preprocess-softedge, qwen-image-gen, qwen-image-pipe, qwen-image-te-load, qwen-image-transformer-load, qwen-image-vae-load, sam-auto-segment, sam-load, sam-segment, save-image, save-mesh, save-video, sd3-clip-encode, sd3-empty-latent, sd3-sampler, sd3-vae-decode, sd3-vae-encode, tiled-upscale-apply, tiled-upscale-plan, upscale-model-apply, upscale-model-load, vae-decode, vae-decode-video, vae-encode, vae-encode-inpaint-masked, vae-load, video-bg-erase, video-concat, video-control-preprocess, video-depth, video-enhance, video-face-crop, video-face-detail, video-face-stitch, video-flashvsr, video-flow-lock, video-gen, video-last-frame, video-person-mask, video-pose-mask, video-repaint, video-sample-latent, video-to-frames, video-v2v, vram-ops, vram-policy, wan-animate, wan-animate-preprocess, wan-animate2, wan-gen, wan-image-encoder-load, wan-lora-load, wan-pipe, wan-te-cache, wan-te-load, wan-text-encode, wan-transformer-load, wan-vace, wan-vace-standalone, wan-vae-load

**B 类（6 个手写，需逐个改）**：detail-refine, inference-op, pose-gate, service-monitor, tripo-sr, zero123

**C 类（模板，随 A 类同步）**：`_widget-template/node-widget.js`（与旧版单节点 widget 同源，388-394 同款容器白字 + lightbox 白色系）

**D 类（跨仓，附带处理）**：`flowx-vibe-coding` 仓——`_common/widget-base.js` 与本仓逐字节相同（git-merge/git-worktree 受影响，可整文件同步）；`nodes/pi-vibe-coding/ui/src/widget.js`（经 `ui/build.py` + marked/DOMPurify 打成 bundle）自带硬编码：**`.vibe-md pre{ background:rgba(0,0,0,0.35); color:rgba(255,255,255,0.85) }`（node-widget.js:136）、`.vibe-md :not(pre)>code{ background:rgba(0,0,0,0.3) }`（:138）**、容器 `color:rgba(255,255,255,0.85)`（:178/:338/:680/:790）、结论区 `background:rgba(0,0,0,0.3)`（:974）——**即任务书描述的实测值来源**。

---

## ③ 修复方案（公共层优先，一次定义全员生效）

### 3.1 总思路：语义 CSS 变量 + `var(--nw-*, <深色原值>)` 双保险兜底

- **flowx-studio 在 `:root[data-theme='dark'|'light']` 各定义一组 `--nw-*` 语义变量**（nw = node-widget）；widget 内联样式把硬编码值换成 `var(--nw-text, rgba(255,255,255,0.85))` 形式。
- **深色零变化的保证有两层**：
  1. 深色主题块里变量值 = 现有硬编码值，逐色相等；
  2. `var()` 的兜底参数就是深色原值——即使旧版 Studio（未注入变量）加载新版 widget，观感也与今天完全一致。两个方向都向后兼容，可以乱序发布。
- **主题切换无需 JS 事件**：变量挂在 `:root` 上，`data-theme` 一翻，widget 内联样式里的 `var()` 自动重算——正好绕开 ①1.3 的 theme memo 缺陷。
- lightbox/文本编辑器等挂在 `document.body` 的弹层同样在 `:root` 作用域内，`var()` 生效，无需特殊处理。

### 3.2 flowx-studio 配合点（2 个文件）

**A. `web/src/index.css`（必做）**：在两个主题块各加一组变量。建议语义集（dark 值 = 现状，light 值为建议起点，实施时以目视为准）：

```css
:root, :root[data-theme='dark'] {
  --nw-surface: rgba(255,255,255,0.04);   /* widget 容器底 */
  --nw-border:  rgba(255,255,255,0.10);   /* 容器/盒子描边 */
  --nw-text:        rgba(255,255,255,0.85); /* 正文 */
  --nw-text-strong: rgba(255,255,255,0.92); /* 输入值/强调 */
  --nw-text-dim:    rgba(255,255,255,0.45); /* 次要说明 */
  --nw-text-faint:  rgba(255,255,255,0.32); /* hint/占位 */
  --nw-input-bg:     rgba(255,255,255,0.06);
  --nw-input-border: rgba(255,255,255,0.14);
  --nw-btn-bg:       rgba(255,255,255,0.07);
  --nw-media-bg:  rgba(0,0,0,0.30);       /* 图/视频占位底、代码 chip 底 */
  --nw-canvas-bg: rgba(0,0,0,0.35);       /* 曲线/涂抹画布底（含 #0b1220 的等效） */
}
:root[data-theme='light'] {
  --nw-surface: rgba(255,255,255,0.60);   /* 白卡浮在浅灰 --node-surface 上 */
  --nw-border:  rgba(15,23,42,0.12);
  --nw-text:        rgba(15,23,42,0.85);
  --nw-text-strong: rgba(15,23,42,0.92);
  --nw-text-dim:    rgba(15,23,42,0.55);
  --nw-text-faint:  rgba(15,23,42,0.40);
  --nw-input-bg:     rgba(15,23,42,0.05);
  --nw-input-border: rgba(15,23,42,0.16);
  --nw-btn-bg:       rgba(15,23,42,0.06);
  --nw-media-bg:  rgba(15,23,42,0.08);
  --nw-canvas-bg: rgba(15,23,42,0.07);
}
```

状态色**不新增变量**：widget-base 的 STATUS_COLORS 直接改吃 Studio 已有的 `--status-running/success/error/idle`（`var(--status-running, #22d3ee)`），浅色自动跟随 GlowNode 同款浅色板。
全屏 lightbox 遮罩（`rgba(0,0,0,0.85)` 影院模式）**建议两主题都保持深色**——全屏看图场景深色是功能性的，且保持后深色/浅色都零风险；只把其中的文字/按钮颜色变量化。

**B. `web/src/components/GlowNode.tsx`（必做，一行级）**：`widgetProps` 的 useMemo 依赖数组**补上 theme**——把 `theme: getCurrentTheme()` 提出为 `const theme = getCurrentTheme()`（或复用已有 `isLight`），并加入 deps。效果：主题切换 → widgetProps 换代 → propsKey 变化 → 调 widget 的 `update()` → canvas 类 widget 重绘。这同时修掉 ①1.3 的契约缺陷（theme prop 切换后不再过期）。

### 3.3 节点公共层（`_common/widget-base.js`，A 类 179 个节点的唯一源头）

1. 顶部集中定义语义常量（替换现有 INPUT_CSS/LABEL_CSS/BTN_CSS 及散落字面值）：
   ```js
   const NW = {
     surface: 'var(--nw-surface, rgba(255,255,255,0.04))',
     text:    'var(--nw-text, rgba(255,255,255,0.85))',
     // …全表
   }
   ```
   119 行站点按 2.1 表 A 的分组逐组替换。WIRED_INPUT_CSS 的 indigo 系深浅两色下都可读，可不动（或微调透明度）。
2. **canvas 2D 站点**（曲线 strokeStyle、`#0b1220` fillStyle 等，见 2.1 末段）不吃 CSS 变量 → 加一个小 helper：
   ```js
   const nw = (el, name, fallback) =>
     getComputedStyle(el).getPropertyValue(name).trim() || fallback
   ```
   绘制时 `g.strokeStyle = nw(el, '--nw-grid', 'rgba(255,255,255,0.07)')`；并保证这些 canvas 在 `update()` 里重绘（依赖 3.2-B 的 memo 修复让主题切换触发 update）。
3. STATUS_COLORS 改 `var(--status-*, 原hex)`。
4. lightbox 遮罩保持深色不动（见 3.2-A），只变量化其文字/按钮。

### 3.4 各节点侧

- **A 类 179 个：零手改**。改完 base 后 `python3 _tools/build-widget.py --all` 全量再生（产物是 base+widget-def.js 的纯拼接）；`--all --check` 验证。同步成本 = 一次命令。
- **B 类 6 个手写**：按 2.2 表 B 逐文件把容器/正文/按钮色换 `var()`。detail-refine、inference-op 与 base 同源度高，可直接对齐；pose-gate/service-monitor 量小；tripo-sr/zero123 只改容器文字与面板色，3D 查看区深色保留。
- **C 类模板** `_widget-template`：随 base 同步改，防新节点把旧配色再带回来。
- **D 类跨仓**：`flowx-vibe-coding/_common/widget-base.js` 与本仓整文件同步；pi-vibe-coding 的 `ui/src/widget.js` 把 `.vibe-md` 那组值换 `var()` 后 `python3 ui/build.py` 重建。

### 3.5 部署约束（验收重点：改动必须重新 import 才生效）

widget bundle 由 **Studio 节点库**托管（不随 git 生效）：`GET /api/v1/nodes/<id>/ui/<entry>?v=<updatedAt>`，且 ModuleNodeWidget 有模块级缓存。因此：

1. `_tools/build-widget.py --all` 重建 179 个产物；
2. **对全部 185 个含 ui/ 的节点执行 `flowx-studio node import --type folder --path <dir> --overwrite`**（A 类可批量循环；纯 UI 改动无需走 deploy-nodes.sh 的服务端链路，但同族改动混在一起的直接 `deploy-nodes.sh <fam>`）——import 更新 `updatedAt` → `?v=` 变化 → 画布加载新 bundle；
3. 漏 import 的节点会继续加载旧 bundle（不会报错，静默旧配色）——收尾用 `build-widget.py --all --check` + 抽查画布上 2~3 个不同族节点验证；
4. 用户侧 F5 刷新画布数据即可（`?v=` 已缓存破坏，不必强刷清缓存，但 AGENTS.md 惯例建议提醒强刷一次）；
5. pi-vibe-coding 节点同样需在其仓重建后 import。

---

## ④ 分批实施计划

| 批次 | 内容 | 文件 | 风险 | 依赖 |
|---|---|---|---|---|
| **P0** | flowx-studio：index.css 注入 `--nw-*` 双主题变量；GlowNode widgetProps memo 补 theme 依赖 | `web/src/index.css`、`web/src/components/GlowNode.tsx` | 零：dark 变量值=现值；widget 还没消费变量，页面无变化 | 无，先行 |
| **P1** | 节点公共层：widget-base.js 语义化（含 canvas helper + STATUS_COLORS 吃 --status-*）→ `build-widget.py --all` → 185 节点全量 import；`_widget-template` 同步 | `_common/widget-base.js`、179 个产物、`_widget-template/node-widget.js` | 低：var() 兜底保证旧 Studio/深色零变化；canvas 重绘路径需重点回归 image-curves、mask-paint | P0（变量先就位，浅色才有值可读） |
| **P2** | 6 个手写 widget 逐改 + import | 表 B 六节点 | 低（节点当前不在用） | P1（变量集定稿后照抄） |
| **P3** | 跨仓：flowx-vibe-coding 同步 base + pi-vibe-coding `.vibe-md` 变量化、重建、import | `flowx-vibe-coding/_common/widget-base.js`、`nodes/pi-vibe-coding/ui/src/widget.js` | 低 | P1（直接搬定稿 base） |

**每批验收**：
1. `python3 _tools/build-widget.py --all --check` 全绿；
2. `node _tools/test-widget-ui.mjs` 交互回归全过（上传/弹层/只读态）；
3. 真机浏览器：深色模式逐类抽查（容器、输入、按钮、滑杆、曲线编辑器、mask-paint、lightbox）与改前截图一致；切浅色后正文/代码 chip/输入框可读；深浅来回切换时 canvas 类控件（曲线、缩略图）随 update() 重绘无残色；
4. 抽查 `document.documentElement.dataset.theme` 切换后 widget 正文 `getComputedStyle` 值随 `--nw-text` 翻转。

**回滚**：P0 变量块删除即还原；P1 单文件回退 `_common/widget-base.js` + 重建 + 全量 import 即可（无 schema/协议变更）。

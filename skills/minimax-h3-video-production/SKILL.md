---
name: minimax-h3-video-production
description: 用 flowx-pixelforge-nodes 节点链生产 MiniMax-H3 视频（文生视频 T2VA / 首帧接续 I2VA / 首尾帧插值 FL2VA / 参考引导 Ref2VA / 续拍接上一段 / 1080p 交付）。当用户要求「用 H3 做视频」「把某张图做成视频」「续拍上一段」「角色/机甲从 A 运动到 B」「输出 1080p」，或反馈「一边升一边变形」「后段还挂着线缆」「镜头乱甩」「主体出画」「切不到地面」等问题排查时使用。含显存预算公式、配套首末帧生成法、五个真机失效模式的根因与修法、prompt 骨架、工作流模板与平台纪律。
---

# MiniMax-H3 视频生产指南（真机经验固化）

> 配套 skill：`minimax-h3-nodes-prompt`（prompt 措辞/语法）、`flowx-studio`（工作流编排）。
> 本篇只讲**工程面**：能不能跑、怎么不崩、怎么接续、怎么交付 1080p。

## 0. 先算账：分辨率 × 帧数 = 时序 token（决定能不能跑）

token/帧 = (W/16) × (H/16)。H3 是时序注意力，token 随帧数线性叠加。

| 分辨率 | token/帧 | 124 帧 (5.17s) | 158 帧 (6.58s) | 243 帧 (10.1s) | 12GB 卡 | 24GB 卡 |
|---|---|---|---|---|---|---|
| 832×480 | 1560 | 193k | 246k | 379k | ✗ | ✓ |
| 896×512 | 1792 | 222k | 283k | 435k | ✗ | ✓（≤158 帧） |
| 960×544 | 2040 | 253k | 322k | 496k | ✗ | ✓（≤158 帧） |
| 1152×648 | 2916 | 361k | 461k | 709k | ✗ | ✗ |
| 1920×1088 | 8160 | 1011k | 1.29M | 1.98M | ✗ | ✗ |

**硬约束（必记）**
- **时长 ≥5s ⇒ 帧数 ≥124**（服务端直接拒绝："时长 3.0s 超出 H3 范围 [5,15] 秒"）。
- 帧数还须满足 **17n+5**（合法值：124 / 141 / 158 / 175 / 192 / 209 / 226 / 243…）。90 帧、73 帧这类"好看的时长"一律非法。
- **12GB 卡跑不了 H3 视频**：即便 640×384×124（119k token）也 OOM。要 24GB 级卡（3090/4090）。
- **1080p 不可能原生采样**（101 万 token 起）→ 走 §4 超分路线。

## 1. 模式选择（选错 = 白跑一轮）

| 需求 | 模式 | 节点接法 | checkpoint / LoRA |
|---|---|---|---|
| 纯文字生视频 | T2VA | `h3-text-encode` 只给 prompt | fl2va |
| 以这张图为起点演下去 | I2VA | encode 与 sample **都**接 `image` | fl2va + fl2v turbo |
| 从 A 精确变到 B | FL2VA | encode 与 sample **都**接 `image` + `last_image` | fl2va + fl2v turbo |
| 用多张图/一段视频当参考 | Ref2VA | `references` JSON（image/video/audio 数组）**同时接 encode 与 sample** | **ref2va** + ref2v turbo |
| **续拍上一段视频** | FL2VA | **首帧 = 上一段的尾帧**（见 §3） | fl2va + fl2v turbo |

⚠️ 三条高频错配（每个都浪费 15 分钟+）：
1. `image` 只接 encode 不接 sample → 报「cond 是 fl2va 编码，本次未给 image/last_image」。
2. `references` 只接 encode 不接 sample → 报「cond 是 ref2va 编码，本次未给 references」。
3. Ref2VA 任务却用了 fl2va 权重（或反之）→ 键名/分区不匹配。

## 2. 五个真机失效模式（根因 → 修法）

| 现象 | 真因 | 修法 |
|---|---|---|
| **一边运动一边变形**（肢体拉长、体型走形） | FL2VA 中间帧是模型在首末帧之间的**调和产物**；首末帧主体尺度/姿态差异越大越明显 | **首末帧必须配套**：同 seed + 同 prompt 骨架 + 同机位同比例（§3） |
| **后段还挂着缆索/管子** | **末帧图本身带缆索**，模型把首帧的缆索"拉长"成垂线；prompt 写死无效 | 换一张**背后彻底干净**的末帧（H3-Image 生成，front three-quarter view + back completely bare + no cables/pipes/hoses/wires） |
| **镜头乱甩 / 主体出画** | 让模型拍"静止"就会重新构图（它没有静止长镜头的先验） | 静止段必须配一个微动作（"shifting its weight slightly as the last cable pulls free"）；或改用 FL2VA 连续运动代替"停住再动" |
| **切不到地面 / 换不了机位** | 首帧接续（I2VA/FL2VA 的 image）**不换机位**——首帧是井内仰视，模型就一路井内仰视 | 换场景要给**末帧**（FL2VA），不要指望模型自己切；同一段内写 `[Shot 1]/[Shot 2]` 可以切，但换镜瞬间常伴随主体出画 |
| **穿模**（机甲嵌进井口/墙体/栏杆） | 末帧里主体与结构**重叠**（机甲正压在圆环上）→ 插值路径把两者叠在一起 | 末帧让主体与结构**彻底分离**（机甲站在开阔地、井口退到远处一侧、中间留空地）；prompt 追加 `never intersecting, clipping or passing through the concrete rim, the gantry beams or any structure, its silhouette always fully separated from the building` |
| **跑到一半报 object not found / 组件失效** | 服务端对象 TTL（`OBJECT_TTL_ORPHAN_SECONDS`，默认 1800s）会回收无人引用的组件对象 | 失败后**从第一个 loader 重跑整链**（`execution continue --from <第一个 loader> --file <yaml>`），不要只重跑失败节点 |

## 3. 配套首末帧 + 续拍接续（这一段是全流程的关键）

### 3.1 为什么必须"配套"
形变与残线的根源都是**首末帧主体不一致**。正解是用**同一个 H3-Image**（同 seed）生成两张只差"高度与环境"的图：

- 首帧：井底站姿、背后两根缆索、低角度仰视、机甲占画面约 1/3~2/3、上方留白
- 末帧：地面站姿、**背后一根线都没有**、**同机位同比例**、身后是发射井口/天空

prompt 骨架（同 seed，只换场景段与"背后是否干净"）：
```
low-angle wide view looking up: the colossal matte gunmetal-grey armored combat mecha with a glowing
cyan visor stands full height, occupying about one third of the frame height with generous empty space
above it, its entire body from head to armored feet visible, seen from a front three-quarter view,
legs planted apart, both arms hanging at its sides, its back completely bare with no cables, no pipes,
no hoses, no wires and no umbilical lines attached anywhere, <场景段>, dawn light, drifting steam,
tiny orange-vested engineers for scale
```
姿态词（legs planted apart / arms at its sides / low-angle full-body framing / filling the frame）必须两帧都写，否则模型自由发挥姿态 → 插值时形变。

### 3.2 续拍上一段视频
```
ffmpeg -v error -sseof -0.05 -i 第一段.mp4 -frames:v 1 -q:v 2 tail_first.png -y
```
→ FL2VA 的 `LoadFirst` 指向 `tail_first.png`（**必须是上一段的尾帧，不是同场景静态图**，否则等于重做、不算接续）→ 接缝零跳变。

### 3.3 事件先后（先断缆后上升）
首帧带缆索 + 末帧干净 → 插值中缆索自然脱落；prompt 再锁先后：
```
FIRST, in the opening moment, while the platform is still, the black power umbilical cables disconnect from
the mecha itself: the connectors tear out of the sockets on its back and shoulders, bright orange sparks
bursting at those connection points on the machine, the freed heavy cables whipping loose and falling back
down into the shaft. From that instant onward the machine's back stays completely bare for the rest of the
video: no cable, no pipe, no hose, no wire, no umbilical line and no rope is ever visible on, behind or
around the mecha again. THEN the elevator platform begins to climb, rising continuously and evenly, only ever
upward and never downward, the whole mecha keeping the same size, the same proportions and the same upright
stance in every frame, never warping, never stretching and never changing shape.
```
声音事件也要排序（断裂声在前、液压声后），写在 `overall_soundscape`。

### 3.4 H3-Image 部署（新机首次跑通，24GB 卡）
- **diffusers ≥ 0.43.0**（0.42.1 无 `MiniMaxH3ImageModularPipeline`；0.43 与 H3 视频链兼容；**升级后必须重启推理服务**）
- 权重软链：`/model/ModelScope/Comfy-Org/MiniMax-H3-Image/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors` + `.../vae/minimax_h3_image_vae_fp16.safetensors`；TE 复用 H3 视频的 `qwen3vl_32b_minimax_h3_int8_convrot.safetensors`；processor/tokenizer → `/model/ModelScope/MiniMax/MiniMax-H3-Image/`
- **config 三件套**（族代码读 `H3IMG_CONFIG_DIR/config/{transformer,vae,scheduler}/config.json`）：
  - `transformer/config.json`：**用 `inspect.signature(MiniMaxH3ImageTransformer2DModel.__init__)` 取默认参数**（19 字段，含 `num_pdd_heads=6`）→ **切勿实例化模型**（33B DiT 空壳 → OOM 被 kill，`rc=137`）
  - `vae/config.json`：软链官方 `MiniMax-H3-Image/vae/config.json`
  - `scheduler/config.json`：**文件名是 config.json**（不是 scheduler_config.json）；`euler_update_form` / `shift_provided_sigmas` 不是 diffusers FlowMatch 调度器的参数 → 只能手写进 JSON（ConfigMixin 忽略多余键）

## 4. 1080p 交付路线（原生不可行时的标准做法）

```
采样 896×512（或 960×544）→ video-enhance(upscale_model="RealESRGAN_x2") → 1792×1024 → ffmpeg lanczos → 1920×1080
```
- `video-enhance` 节点：`face_model="none"` 关人脸修复（**空串会被当默认值**，仍去找 `/models/facerestore/GFPGANv1.3.pth` 而报错）；`upscale_model="RealESRGAN_x2"`（权重软链 `/model/HuggingFace/ai-forever/Real-ESRGAN/RealESRGAN_x2.pth` → `models/upscale/`）
- 拼接多段：各自统一到 1920×1080 / 24fps 后 `ffmpeg -f concat -safe 0 -i list.txt -c copy`
- 本地 ffmpeg 写 `/tmp` 会被拒（Termux 权限）→ 写当前目录

## 5. 工作流模板

见 `references/recipes.md`：节点链、nodeRef、参数、FL2VA prompt 全文骨架、拼接命令。

## 6. 平台与纪律（compshare 24GB 卡）

- **开机→部署→跑→关机**闭环；按小时计费，**结束必须 `instance stop` 并确认 State=Stopped**
- 售罄时 `instance start` 报 "out of resources" → 循环重试（~70s 间隔），本次 14 次约 14 分钟放货
- **实例重启后推理服务不会自动起**（native 模式无 systemd）→ 手写 `/root/start-inference.sh` 守护循环并 `setsid` 拉起
- `pgrep -f "uvicorn app.main"` **会匹配到自身命令行**造成"服务在跑"误判 → 用 `curl /health` 判定
- `VRAM_STRICT=1` 会让 H3 被显存闸门误拒 → `POST /model/policy {"vram_strict":0}`
- 组件**加载必须串行**（TrLoad→LoraLoad→TeLoad→VaeLoad→Pipe）：并发加载 21+27+10GB 会 OOM 杀服务（表现为 job 404 / 服务重启）
- Termux 侧 SSH 隧道会被系统清理 → 守护脚本循环重连；僵尸 ssh 会占端口需先 kill 再起
- 监控用 `flowx-studio execution watch --id E`（实时推节点成败 + 失败原因，结束自动退出），别轮询 logs

## 参考

- `references/pitfalls.md` —— 五个失效模式的详细诊断信号与逐条修法
- `references/recipes.md` —— 工作流 yaml 模板、prompt 骨架、常用命令
- `references/hardware.md` —— 显存/token 预算、3090 部署步骤、1080p 路线细节

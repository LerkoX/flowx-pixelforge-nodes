---
name: minimax-h3-nodes-prompt
description: 为 MiniMax-H3 音视频生成模型撰写/优化提示词（flowx-pixelforge-nodes 节点生态：minimax-h3-sample / h3-text-encode / minimax-h3-decode 等）。当用户要求写 H3 视频生成提示词（T2V / I2V 首帧 / 首尾帧 / ref2va 图像视频参考 / akatz 人物替换 / inpaint 局部编辑 / Viggle 驱动 / 末帧续接长视频）、生成的视频内容不符合预期需要改 prompt、或询问 H3 prompt 写法与参数搭配时使用。涵盖 H3 特有语法（<Picture 1> 引用、身份锚、无 CFG 的正向描述原则）与真机验证过的配方与反模式。
---

# MiniMax-H3 提示词撰写指南（真机经验固化）

## 0. 模型硬约束（写 prompt 前先对齐参数，避免白跑）

- **无 CFG、无负向提示词**：H3 是 guidance-distilled 模型，没有 negative_prompt
  通道。**不要写否定式**（no / without / remove / not）——模型只会把否定词当描述。
  想要「没有 X」→ 直接正向描述「有 Y」的样子。
- **强文本引导**：prompt 是主要语义控制通道，必填且要具体；但**参考图质量 >>
  prompt**（身份类属性优先落在参考图上，prompt 锚会被 seed 方差淹没）。
- **音视频联合生成**：24fps；时长 5~15s；帧数契约 17n+5（125≈5.2s / 210≈8.75s /
  365≈15.2s）；画布 ≤768×1344（横 1344×768、竖 768×1344，边长须 32 倍数）。
- **自带 32kHz 立体声**：prompt 末尾可以写声音（环境音/台词语气/音乐风格）。
- **语言**：官方训练以英文为主，**推荐英文 prompt**；中文可跑但语义服从度低。
- **步数搭配**：turbo-4step LoRA → steps=5（diffusers 语义差 1）；akatz 换人 →
  steps=9~16；DMD r64（Viggle）→ steps=4；无 LoRA → 31~51。

## 1. 基本结构（推荐语序）

```
[镜头语言] + [主体与外观（服装材质+颜色锚）] + [动作/运动] + [环境与光] + [风格] + [声音]
```

例：
```
Slow dolly-in on a young woman in a flowing red silk gown with realistic
fabric folds, dancing gracefully in an ornate European ballroom, warm
chandelier light, cinematic, shallow depth of field. Soft orchestral music.
```

要点：
- **服装必须写「材质 + 颜色 + 褶皱」**：单写 white robe 易过曝，写
  `smooth light-grey silk taoist robes with realistic fabric folds` 稳定得多。
- **15s 内最多 2~3 个动作节拍**：塞太多动作模型会赶场，每个动作都不完整。
- 运动描述用动词具体的短语（dancing gracefully / turning her head slowly /
  energy sphere erupting forward），避免抽象词（beautiful / amazing）。

## 2. 各场景配方

### 2.1 T2V（fl2va 基底，纯文生）
按 §1 结构自由创作。首帧 Image 留空。

### 2.2 I2V 首帧（gen 的 `image` 参数）
prompt 描述**首帧之后发生什么**（首帧内容不必重复描述，但要与首帧主体一致）。

### 2.3 首尾帧插值（`image` + `last_image`）
描述**从首帧到尾帧的过渡过程**，两个端点画面不必复述；模型会自动补中间爆发/
过渡特效。例：「the energy sphere grows and erupts forward, engulfing the frame」。

### 2.4 ref2va 图像参考（`reference_image` / references）
- 用 `<Picture 1>` 占位符引用第一张参考图（图在参考列表的位置，视频在前图在后）。
- **身份锚句式**：`a woman wearing the same red gown as in the picture`——
  把要锁定的属性（服装颜色/发型）显式挂到参考图上。
- 换人场景（akatz swap）配官方**极简 prompt** + 身份锚即可，过度描述反而稀释
  参考图信号。定版例：
  ```
  A woman with golden hair wearing the same red gown as in the picture,
  dancing gracefully.
  ```
- 双角色场景 prompt 里可用 `<Picture 1>` / `<Picture 2>` 区分（顺序=references 顺序）。

### 2.5 inpaint 局部编辑（`inpaint_video` + `inpaint_mask`）
- **描述遮罩区期望出现的内容**，不要写「移除 X」类指令。
- 保留区会被冻结，prompt 只需覆盖编辑区 + 全局风格词。
- 服装断裂/贴纸感 → prompt 补材质词（realistic fabric folds）。

### 2.6 Viggle 驱动（冻结文本嵌入）
prompt 影响弱（362-token 冻结嵌入），主要靠驱动视频供姿态、参考图供身份。
prompt 保持一句话极简即可，不要花篇幅调细节。

### 2.7 末帧续接长视频（多轮接力，生产配方）

H3 视频直接循环接力会遇到四个坑：**动作卡顿、色偏累积（Video Frying）、角色
走样、音频断层**。定版打法（video-trim v1.1.0 节点已固化）：

**a. 显式续接提示词（ref2va 视频参考通道）**：用尾段视频作 references 时，
prompt 声明首尾对齐（社区句式）：
```
Target video is a seamless continuation of <video_0>. First frame is the
last frame of <video_0>. <接下来要发生的动作，不重复前一段已演完的内容>
```
⚠ **真机验证结论（exec 2186，3090）**：`<video_0>` 在我们的 ref2va 栈上是
**纯文本**（服务端无占位符解析；参考视频被 VAE 编码成 vision tokens 作语义
条件）。生成首帧与尾段末尾帧**语义相似但无帧级对齐**（首帧 diff 最小值
≈46，为「同场景不同时刻」量级，非帧级）。且 ref2va 参考分支采样慢 4.6×
（708s vs 通道 A 155s）。

⇒ **多轮接力定版**：帧级无缝续接必须走**通道 A（fl2va + image=last_frame）**；
通道 B（references 视频参考）只提供身份/风格软衔接——适合「换段重生」或配合
特写切镜（见 d）消化接缝，不要指望它无缝续帧。

**b. 程序化抽帧 + 避开模糊帧**：不要手动截图——用 video-trim 的
`tail_seconds` + `sharp_search`（末尾 N 帧窗口 Laplacian 方差选最清晰帧）。
上一段最末尾出现动态模糊/肢体崩坏时，选点会自动向前倒推；成片拼接时上一段
要截到衔接帧（`cut_mode=to_sharp` 或按 `cut_index` 后期截）——避免动作重复
和把畸变带入下一轮。

**c. 抑制色偏/画质退化**：接力 3 段以上极易对比度偏移、噪点累积、面部劣化。
定版：video-trim 传 `color_ref`（第一段基准帧）对衔接帧做低频色彩迁移；
轻超分/去噪走 upscale-model-apply（图像）或 FlashVSR（视频）。

**d. 特写切镜消化接缝**：当 Ref2VA 模式或复杂运镜导致两段无法无缝直连时，
不要死磕一镜到底——从衔接点抽帧用 H3 生成 2~3s 局部特写（手部动作/物体
细节，prompt 按 §1 写但主体写特写对象），剪辑用「中景 → 特写 → 中景」
硬切过渡，既掩盖接缝又提升节奏。

**e. 音频必须独立处理**：仅靠尾帧接力无法维持声线/底噪/配乐连续性。两条路：
① ref2va 模式下 references 同步挂 `{"type":"audio","id":...}` 锚定声线
（load-audio 节点）；② 后期对原生音轨做短淡入淡出（video-concat 已内置
acrossfade）并统一铺设独立环境底噪或重新配音。

prompt 只写**接下来发生的动作**：下一段描述从尾帧自然继续的动作，主体外观
与上一段一致（或沿用参考图+身份锚），否则两段人物会换脸。

### 2.8 V2V 二采（`inpaint_mode=img2img`，2026-12-08 定版）

一采成片的细节精修/重采样。⚠ **旧默认（`inpaint_mode=mix`，每步掺源）是反模式**：
干净源 latent 掺进噪声态生成行 = 分布外输入 → 结构崩塌（背景地标被抹、人物被
参考图换人、塞入 prompt 元素、中文招牌崩坏）且音频全新生成（波形相关 -0.002）。

**img2img 配方**（minimax-h3-sample@1.3.1，语义对齐 ComfyUI 社区 H3 二采的
Add Noise resample + DisableNoise）：
- `inpaint_mode=img2img`：σ_start=1-keep 构造 sigma schedule + 源加噪起步，
  全程自由去噪不掺源
- `inpaint_soft` = **保留强度**（0=全新生成 / 1=不重绘），甜点 **0.85**
- `img2img_audio=1`：音频走同一 t 起点加噪，真机波形相关 +0.96（guzheng/音效
  语义保留）；音质要求苛刻时可直接用一采音轨 ffmpeg mux（零损）
- `inpaint_latent`（推荐）：一采 Sample.latent 直接接入，跳过 VAE decode/
  encode 往返（省 ~100s 且零往返损失，帧间一致性明显更好）；latent 优先于
  inpaint_video
- 二采 prompt 语义 = 「与源帧保持一致 + 只增强纹理」，不描述新内容

**限制**：同分辨率 + turbo LoRA + 少步数下极端高频细节（闪电丝/密集小物件）
仍会软化——蒸馏模型先验限制（社区同款结论），需增步/去 turbo；跨分辨率放大
走 FlashVSR（latent upscaler 权重未引入）。FlashVSR **会丢音轨**，终稿必须
用二采音轨 `-c:v copy -c:a aac` mux 回来。

**镜头设计语法**（时间轴分段，一个 prompt 内完成运镜）：
```
shot: Vertical framing. Starts as a full-body wide shot — perfectly centered
in the middle of the frame with even margins on both sides — then slowly
pushes in, ending on a tight close-up of her face in the final seconds.
action: 0 to 1.5 seconds: ... lifts one leg high in a controlled extension ...
        3 to 4.2 seconds: the camera pushes in through drifting petals ...
        4.2 to 5.2 seconds: tight close-up of her face — alluring smile,
        half-lidded eyes gazing into the lens ...
```
- **人物居中必须显式写**（shot + custom 双锁 "perfectly centered / even
  margins"，最好 custom 加 "In every frame ... stays perfectly centered"）——
  扩散模型默认三分法构图，不写就偏
- **背景替换**：environment 全新描述 + custom 明确「The background in the
  reference pictures is NOT part of this shot」——否则 ref2va 参考一致性会把
  参考图背景带回来
- **表情/气质**：alluring smile / half-lidded eyes / bewitching 等正向词有效

## 3. 反模式清单（真机踩过的坑）

| 反模式 | 后果 | 正确做法 |
|---|---|---|
| 否定式（no X / remove X） | 无 CFG 负向通道，词被当正向描述 | 正向描述期望内容 |
| 高亮材质（white robe / glowing white） | 过曝白块 | grey / light-grey silk + fabric folds |
| 只靠 prompt 锁身份 | seed 方差淹没锚，换脸/裙色漂移 | 身份属性上参考图（设定图>单图），prompt 只做辅助锚 |
| 一段塞 4+ 个动作 | 每个动作都不完整/赶场 | 15s 内 2~3 个节拍 |
| 描述参考图里没有的姿态细节 | 模型自由发挥，姿态漂移 | 姿态靠驱动视频（Viggle）/源视频（inpaint），不靠 prompt |
| 中文长 prompt | 服从度低 | 英文，简洁具体 |
| 动态模糊末帧直接当下一段首帧 | 畸变带进新一段、动作重复 | video-trim sharp_search 选清晰帧，成片截到衔接帧 |
| 接力 3 段+不治色偏 | 对比度偏移/噪点累积/面部劣化（Video Frying） | color_ref 低频色彩迁移 + 轻超分去噪 |
| 接力只管画面不管音频 | 声线漂移、底噪断层 | references 挂 ref_audio 锚定 / acrossfade 淡化 + 独立底噪 |
| 「充气/蓬松/悬空」类词（服装平铺场景） | 画成羽绒服 | 平铺展示写法（Qwen 图像侧教训，编辑类同理） |
| V2V 用 inpaint_mode=mix（每步掺源） | 结构崩塌（抹地标/换人/塞元素）+ 音频全新生成 | inpaint_mode=img2img + soft=保留强度（§2.8） |
| FlashVSR 后直接交付 | 音轨丢失（FlashVSR 只处理视频） | 二采音轨 `-c:v copy -c:a aac` mux 回来 |
| 人物居中靠运气 | 扩散模型默认三分法构图，人物偏侧 | shot + custom 双锁 perfectly centered / even margins |

## 3.5 构图与清晰度（2026-12-08 凡人·镜6 八轮实战）

### 系统性左偏：prompt 拉不回首帧构图
H3 有强烈的「三分法 + 视线留白」先验：三人档场景里人物行稳定落在画面左侧，
**换 seed、换措辞、把 `Symmetrical composition, dead centre` 前置都不管用**——
实测同一镜 8 次生成，主角（靠木杖定位）x 坐标恒定在 **0.32~0.33**（画面左三分之一），
右侧 27% 全是空地，最左人物还被画框裁掉半身。

可行度排序（实测）：

| 方案 | 效果 | 代价 |
|---|---|---|
| 首帧硬锚（先生成居中的静帧 → I2V） | ⭐ 最稳，构图完全可控 | 只能做"首帧之后"的运动；遁光/变形类入场镜头不适用 |
| **后期确定性裁切**（本片采用） | 有效，木杖 x 0.323 → 0.425 | **锐度损失约 30%**（Laplacian var 43.2 → 30.3），需超分补回 |
| 继续抽卡换 seed | ❌ 无效（8 次全偏，是系统先验不是运气） | 每轮 8~10 分钟 |
| 堆构图词（dead centre / balanced negative space） | ⚠️ 边际收益极低，最多把外溢压住一点 | — |

裁切配方（141 帧 1344×768 时）：
```bash
ffmpeg -i in.mp4 -vf "crop=iw*0.76:ih:0:0,scale=1344:768:flags=lanczos" \
       -c:v libx264 -crf 16 -preset slow -pix_fmt yuv420p -c:a copy out.mp4
```
裁左侧窗口再放回原尺寸＝把主体"推"向中间；`iw*0.76` 是按主体实际占位算的，
不要套用固定值（先量主体包围盒）。**代价是 1.3× 放大 → 务必后排 FlashVSR ×2 补锐度。**

### 清晰度口径（别把"糊"归咎于模型）
- 用 `Laplacian 方差` 量化：同一批 2228 的 fl2va 镜 106~478；本片 ref2va 镜 6 只有 43。
- 但**内容主导**：雾霾/荒原/白袍大平面 → 纹理少 → 编码码率自然低（14 Mbps vs 别人 26 Mbps），观感就"糊"。
- 真正的编码损失来自**二次编码**：裁切重编 crf16 后码率 6.5 Mbps、锐度再降。
  要保清晰度：① 尽量不裁（首帧硬锚解决构图）；② 必须裁时先 FlashVSR ×2 再裁（在 2688 尺度裁 0.76 后仍高于 1344，不放大）；③ 全片统一在最后一步才做终编。

### 遁光 / 降临类表现（同一镜 8 轮踩出来的）
| 写法 | 结果 |
|---|---|
| `light pillars strike the ground` / beam / bolt | ❌ 被渲染成**雷劈人物**（竖直光束靠近人=雷击先验） |
| `three streaks ... a bright orb dragging a long thin comet tail` + `sweep in from the far edge of the horizon` | ✅ 远处细线 + 发光球 + 长尾，正确遁光形态 |
| 光到人同时出现 | ❌ 顺序错；用户要「光先到 → 空间波动 → 人显形」 |
| `the three streaks are the three immortals themselves in flight` + `the silver light peels away from the same travellers` + custom `the light adds nobody` | ✅ 涟漪显形时不会把"光球"和"人"当成两批而**凭空加人** |
| `a wide circular space ripple springs out ... concentric rings ... smear the horizon` | ✅ 空间波动特效 |

### 计数与参考图（多人同框必读）
- 三人同框必须 `Count lock: exactly three people ... each of them exactly once`，
  且**用"位置槽位"描述**（centre / on his left / on his right），不要用 `two men and one woman` 这类计数式（会把老者再算一份 → 4~5 人）。
- **禁止复述参考图里已有的道具**：写 "a plain white cane in his right hand" 会让该角色被复制（4 人）；
  只写 `matching <Picture 1> exactly`，道具由参考图带出；若必须提，只放在动作节拍里（"sets the tip of his staff on the earth"）。
- **细长道具不要走 person 抠图**：SAM3/人物遮罩会把法杖上半截裁掉（本片 `SaveJxEFront` 丢了杖头 → 看着像没拐杖）。
  正解 = 引用**原始生成图**（新增 save-image 直接存 `Gen*.image`）。

### 音效陷阱
- `three high thin whistles` → 被渲染成**鸟鸣/鹰啸**；`distant rolling thunder` 也常伴生鹰叫。
- 想要"破空声"写 `a low rush of air`；落地写 `light thuds of feet`；法器顿地写 `one soft tap of a staff on the earth`。

## 4. 快速对照表

| 场景 | 模型基底 | prompt 重点 | 关键参数 |
|---|---|---|---|
| T2V | fl2va | §1 全结构 | steps=5(turbo)/31+(裸) |
| 换人 | ref2va + akatz v1.5 | 极简 + same X as in the picture | steps=9，aug=0.999，soft=1.0 |
| 修脸 | ref2va | 脸部外观 + 材质 | soft≈0.5~0.8（soft_auto），steps=5~8 |
| inpaint 局部 | ref2va | 遮罩区期望内容 | inpaint_native=1 |
| Viggle | viggle pruned + DMD r64 | 一句话极简 | steps=4 |
| 首尾帧 | fl2va | 过渡过程 | image + last_image |
| 多轮接力 | ref2va / fl2va | §2.7 显式续接句式 + 只写接下来的动作 | video-trim(tail+sharp+color_ref) → gen.image / references |

### 2.9 Latent 神经放大二采（2026-12-09 打通）

社区 H3 二采标准流程的放大环节：一采低分辨率 → **Latent 空间神经放大** → 低噪二采。
我们收编了 LBH-123-AI 的 `Minimax_h3_latent_Upscaler` 2D v1（182M 参数，262 keys），
接入 `minimax-h3-sample` 的 `img2img_upscale` / `img2img_upscale_tier` 参数
（job 内放大，零对象传递）。

#### ⭐ 关键：**二次归一化**（踩了 6 轮才找到）

```
ComfyUI vae.encode() 末尾就做 (mean - latents_mean)/latents_std
   ↳ latent_format.scale_factor = 1.0（恒等）→ ComfyUI LATENT 就是「归一化域」
社区节点又做一次 (s - mean)/std  →  模型训练时吃的是**二次归一化**输入
```
我们的 `src5d` 与 ComfyUI LATENT 同为归一化域，所以正确变换是：
```python
x2  = (src5d - mean) / std     # 二次归一化（喂模型）
out = model(x2) * std + mean   # 回到 src5d 域
```
**直接喂 src5d（少一次）会输出爆炸**：std 7.7 / min -60 → 解码即粉红噪声。

#### 排查记录（同类移植可复用）
| 假设 | 结论 |
|---|---|
| 归一化常数不同 | ❌ 逐位一致（H3 config == LBH 硬编码） |
| 形状/scale 算错 | ❌ 24×42→48×84 scale=2.0 正确 |
| 权重加载不全 | ❌ 262 keys 全匹配 |
| fp16 数值问题 | ❌ fp16/bf16/fp32 输出完全一致 |
| CoordConv 坐标范围 | ❌ 固定 linspace(-1,1)，与分辨率无关 |
| **输入域少归一化一次** | ✅ **根因** |

#### 实测对比（同 seed 同 prompt，exec 2290）
| 路线 | 分辨率 | 锐度均值 | 耗时 |
|---|---|---|---|
| **B：384×672 一采 → latent×2 → 768×1344 二采** | 768×1344（1.03MP，H3 顶格） | **342.4** | ~10 min |
| A：480×832 一采 → 同分辨率二采 → FlashVSR×2 | 896×1664（1.49MP，超分） | 310.2 | ~12 min |

B 更快、更锐（+10%）、画面在 H3 原生画布内；A 分辨率更高但属超分放大。

**可用的二采链路（定版）**：
```
一采 480×832 → img2img 同分辨率二采（inpaint_latent 直连 + keep=0.85
+ img2img_audio=1 + ref_short_edge=768）→ GFPGAN → FlashVSR ×2
```
- `inpaint_latent` 直连（一采 Sample.latent → 二采），免 VAE decode/encode 往返
- `ref_short_edge=768`：参考图短边不被压到画布尺寸（否则脸部参考缩水 → 脸崩）
- 蹦脸兜底走 GFPGAN（face_weight 0.35）——H3 裁片重绘与二采 pipe 常驻显存冲突
  （LRU 淘汰组件 → object not found）
- FlashVSR 会丢音轨，终稿用二采音轨 `-c:v copy -c:a aac` mux 回来

**调试坑记录**（同类工作流可复用）：
| 现象 | 根因 |
|---|---|
| 独立 Upscale 节点输出对象在下游 404 | 该对象 id 未落到同一 store 作用域（未定位，改用 job 内放大绕开） |
| `img2img_upscale` 参数不生效 | main.py 里读取写在 `if ipv or ipm:` 块内，latent 直连分支不经过 |
| 收编源码逐个 `name 'X' is not defined` | 手工抽取区块漏掉辅助函数；应**整段内联**（LATENTS_MEAN 到 load_model 结尾） |
| 服务端插件上传 400 `_os is not defined` | 收编代码用到的别名/常量必须在顶层 import |
| 磁盘 100% → ffmpeg 静默 Broken pipe | 先 `df -h`；`input/videos` 等目录被清理后要重建 |

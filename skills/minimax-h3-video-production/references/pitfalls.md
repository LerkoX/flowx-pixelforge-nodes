# 五个真机失效模式：诊断信号与逐条修法

> 配套 `SKILL.md`。每条给出「怎么认出它 → 为什么 → 怎么修 → 别再踩」。

## 1. 一边运动一边变形（肢体被拉长 / 体型走形）

**认出它**：FL2VA 中间帧机甲比例与首末帧对不上——腿变长、手臂变细、身体被"拉高"。抽 0.4s 间隔的帧最明显。

**为什么**：FL2VA 的中间帧不是"渲染"，而是模型在首末帧之间的**调和产物**。首帧机甲小而紧凑、末帧机甲巨大占满画面时，模型只能取折中 → 形变。**差异越大，形变越厉害**。

**修法**（按优先级）：
1. **配套首末帧**（根治）：同一 H3-Image、**同 seed**、同 prompt 骨架、只换场景段 → 两帧的机甲体型/站姿/镜头高度一致 → 插值只产生位移。
   - 姿态必须两帧都写死：`legs planted apart`、`both arms hanging at its sides`、`low-angle full-body framing`、`occupying about one third of the frame height with generous empty space above it`
2. prompt 加保形约束（辅助）：`the whole mecha keeping the same size, the same proportions and the same upright stance in every frame, never warping, never stretching and never changing shape`
3. 换首帧来源：若首帧是"上一段视频的尾帧"，则末帧也要向**那帧**对齐（不是向另一张静态图）

**别再踩**：不要拿"井底远景"当首帧 + "地面特写"当末帧 —— 这是形变最大的组合。

## 2. 后段还挂着一条缆索 / 管子

**认出它**：地面段机甲背后垂下 1~2 条细黑线，一直拖到地面。

**为什么**：**末帧图本身带缆索**（或机甲自带黑色部件）。模型在插值时把首帧的缆索"拉长"成垂线。prompt 里写 `no cables, no pipes, no hoses, no wires … never seen again` **无效**（模型只会把否定词当描述）。

**修法**：
1. 换一张**背后彻底干净**的末帧：H3-Image 生成，prompt 写 `seen from a front three-quarter view so that nothing hangs behind it` + `its back completely bare with no cables, no pipes, no hoses, no wires and no umbilical lines attached anywhere, carrying only its own armor panels and shoulder equipment pods`
2. 末帧与首帧配套（§1），缆索自然在插值中脱落
3. 本地后期抹线只对"两侧都是亮背景"的孤立细条有效（判据：灰度 <105 的连续暗段且长度 ≤16px，左右像素 >135）；**紧贴机甲的细条抹不掉**，不要在这条路上耗时间

**别再踩**：用"上一版视频的最后一帧"当末帧之前，先看它背后有没有线——它会把线忠实插值下去。

## 3. 镜头乱甩 / 主体出画

**认出它**：帧 2~4 秒画面只剩井壁/招牌，机甲消失；或镜头大幅旋转倾斜。

**为什么**：让模型拍"静止"就会重新构图——H3 训练分布里没有"静止长镜头"，内容一动没事可做时它就换机位。

**修法**：
1. 静止段必须配一个**微动作**：`the machine shifting its weight slightly as the last cable pulls free`
2. 去掉极端否定（`nothing ascends / the platform does not move one centimetre / no frame is ever empty`）——强否定会让模型自由发挥镜头
3. 改成正向构图约束：`the camera holds a steady three-quarter side view on the machine, the mecha staying in the centre of the picture in every frame`
4. 用 FL2VA 连续运动代替"停住再动"

**别再踩**：想把"先断缆、后上升"拆成两段（段A 静止断缆 + 段B 上升）——段A 会因静止而甩镜头，两次尝试均失败。

## 4. 切不到地面 / 换不了机位

**认出它**：prompt 明确写"地面机位"，成片却全程井内仰视。

**为什么**：**首帧接续不换机位**。I2VA/FL2VA 的 `image` 是"起点"，模型会延续它的视角；它不会在段中换到另一个场景。同一段内写 `[Shot 1]/[Shot 2]` 可以换，但换镜瞬间常伴随主体出画（§3）。

**修法**：
1. 跨场景 → **给末帧**（FL2VA），让路径本身把机位带过去
2. 必须在段中切 → 同一段内 `[Shot 1]/[Shot 2]`，并写"the camera cuts to …"，同时接受换镜瞬间可能出画

**别再踩**：别用"首帧接续 + prompt 要求换机位"这套组合。

## 5. 跑到一半 object not found / 组件失效

**认出它**：
```
object 'xxx' not found：已过期淘汰（kind=MODEL producer=minimax.h3.pipe@…，原因=孤儿到期，450 秒前）
```
或 `job 404`（服务进程被杀，内存 OOM）。

**为什么**：
- 服务端对象仓库对**无人引用**的组件对象（MODEL/TEXT_ENCODER/VAE）做孤儿回收（`OBJECT_TTL_ORPHAN_SECONDS`，默认 1800s；容器实例 450s 也出现过）
- `job 404` = 推理进程被 OOM kill（并发加载 21+27+10GB）或被平台重启

**修法**：
1. 失败后**从第一个 loader 重跑整链**：`flowx-studio execution continue --id E --from <第一个 loader 节点名> --file <yaml>`（上游组件对象已过期，只重跑失败节点必再失败）
2. 组件**串行加载**：TrLoad → LoraLoad → TeLoad → VaeLoad → Pipe（并发加载会 OOM 杀服务）
3. 媒体对象（COND/LATENT/IMAGE）可开对象磁盘缓存保命：`POST /objects/disk-cache {"enabled":true}`

**别再踩**：`--from` 指向某个 loader 时，它上游那些"SUCCESS 但已过期"的组件不会自动重建 → 从**第一个** loader 起。

## 6. 穿模（主体嵌进结构里）

**认出它**：升井段落里机甲下半身"陷进"井口圆环/墙体/栏杆里，边缘互相穿插。

**为什么**：**末帧里主体与结构重叠**。上一版末帧机甲正好压在井口圆环上 → 插值路径必须同时满足"机甲在环内"与"机甲在环外且站在地上"，于是中间帧把两者叠穿。

**修法**：
1. **末帧让主体与结构彻底分离**：机甲站在**开阔空地**上，井口退到**远处一侧**，中间留一段空地（prompt：`well clear of the circular mouth of the launch silo which stands far behind and to one side in the distance, a wide band of empty concrete between the machine and the silo structure so that nothing at all overlaps the mecha`）
2. prompt 追加穿插约束：`never intersecting, clipping or passing through the concrete rim, the gantry beams or any structure, its silhouette always fully separated from the building with clear space around it`
3. 注意与「形变」的平衡：末帧可以换背景（分离），但**机位、主体比例、姿态要保持与首帧一致**，否则形变回来

**别再踩**：末帧"构图好看但主体压在结构上"是穿模的直接来源——检查末帧时先看主体与背景有没有重叠。

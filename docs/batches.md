# 批次验收记录（dev-plan 批次归档）

> 本文件收录 README 移出的历史批次验收记录：B3 / B4 / B5 / B7
>（含 wf/exec 编号、`dev-plan §xx` 引用、`_tools/verify_*.py` 复核结果）。
> `flowx-dev-plan.md` 指原 `flowx-pixelforge` 仓的 `docs/dev-plan.md`（拆分前历史文档）。

### B3（dev-plan §49）：SAM / GroundingDINO 分割 + 分块重绘超分

**权重（宿主 `D:\flowx-data\models`，容器内挂载 `/models`）**

| 目录 | 来源仓库 | 文件 | 体积 | 用途 |
| --- | --- | --- | --- | --- |
| `sam/vit_l` | `facebook/sam-vit-large` | `config.json` / `preprocessor_config.json` / `model.safetensors` | 1249MB | **默认** SAM 变体（精度/显存平衡，点选首次 1.65s） |
| `sam/vit_h` | `facebook/sam-vit-huge` | 同上 | 2564MB | 更准但慢（点选首次 6.17s，装载 163s） |
| `sam/vit_b` | `facebook/sam-vit-base` | 同上 | 375MB | 最省 |
| `grounding/tiny` | `IDEA-Research/grounding-dino-tiny` | `config.json` / `preprocessor_config.json` / `model.safetensors` / tokenizer 若干 | 690MB | **默认** 文本检测（0.6s/次） |
| `grounding/base` | `IDEA-Research/grounding-dino-base` | 同上 | 934MB | 更准 |

- 环境变量：`SAM_MODELS_DIR`（默认 `/models/sam`）、`GROUNDING_MODELS_DIR`（默认 `/models/grounding`）
- **零新增 Python 依赖**（`transformers==4.44.2` 已含 `SamModel`/`GroundingDinoForObjectDetection`，`timm` 由 B2 引入）⇒ **不重建推理镜像**
- 精度纪律：默认 **fp32**（Pascal GP104 非张量 fp16 吞吐 = fp32 的 1/64），变体参数可切 `fp16`/`auto`

**节点（7 个，id 212–218）**：`sam-load` / `sam-segment`（点·框选画布编辑器）/ `sam-auto-segment`（编号网格点选）
/ `grounding-dino-load` / `grounding-detect`（文本→框→SAM 像素级）/ `tiled-upscale-plan`（切片网格覆盖层）
/ `tiled-upscale-apply`（逐块重绘 + 权重归一化无缝融合 + 真实进度条）

**算子族**：`_common/server_ops/seg.py`（5 算子）、`_common/server_ops/tiled.py`（2 算子）；
模型经 `model_manager._register` 进 LRU（键 `sam:<variant>` / `gd:<variant>`，可 `model-unload`）。

**验收**：wf 133–138 / exec 649–666（local+docker 双路径）；`_tools/verify_seg.py`（15 项）与
`_tools/verify_tiled.py`（9 项）**FAILED = 0**；明细见 `flowx-dev-plan.md` §49.11。



### B4/S1（dev-plan §50）：DDColor 老照片上色

**权重（宿主 `D:\flowx-data\models\colorize\<variant>\`，容器内 `/models/colorize`）**

| 变体 | 上游仓库 | 体积 | 说明 |
| --- | --- | --- | --- |
| `modelscope` | `piddnad/ddcolor_modelscope` | 870MB | **默认**（清洗数据版，泛化最好） |
| `paper` | `piddnad/ddcolor_paper` | 870MB | 论文版 |
| `artistic` | `piddnad/ddcolor_artistic` | 870MB | 艺术风格版 |
| `paper_tiny` | `piddnad/ddcolor_paper_tiny` | 211MB | 最轻量（convnext-t） |

- 每个目录需 `config.json` + `pytorch_model.bin`；环境变量 `COLORIZE_MODELS_DIR`（默认 `/models/colorize`）
- **零新增依赖**（torch + timm + cv2 已有）⇒ **不重建推理镜像**；上游 5 个模块逐行内联进 `server_ops/colorize.py`
  的惰性工厂 `_ddclasses()`（保真对照：与官方 `ColorizationPipeline` **逐字节一致**）
- 节点：`colorize-load`（预热/换变体）/ `colorize`（上色，保留原图 L 通道只预测 ab，确定性可逐字节回归）
- 验收：`_tools/verify_colorize.py`（A1~A6，PASSED=26/FAILED=0）；明细见 dev-plan §50.8



### B4/S2（dev-plan §50）：电商模板与 `image-watermark`

- 新节点 **`image-watermark`**（纯节点侧 PIL，零 numpy）：文字/Logo 水印、九宫格定位、不透明度、描边、
  旋转、平铺（防盗图样张）、Logo 缩放；输出 `box(x,y,w,h)` 作为「非水印区逐字节不变」判据的锚点。
  ⚠️ 中文水印必须给 `font_path` 指向含 CJK 的 TTF（默认字体只有 ASCII）。
- **3 条模板流水线**（`pipeline/`，2026-11 已废弃删除）：`ecom-white-bg`（白底主图 1:1）、
  `ecom-scene`（场景换底）、`ecom-model-spec`（人脸修复 + RealESRGAN 4x + 水印）
- 复核脚本：`_tools/verify_ecom.py`（C1 白底纯度 / C2 尺寸规格 / C3 水印只改水印区 / C4 场景合成保主体）
- 运维事实：`matting-composite` 的 `feather=8` ≈ **24px 过渡带**（`feather` 在节点内部生效，
  落盘的 mask 是未羽化的）；复核要按"腐蚀后的核心"或"远离轮廓的背景"判定
- 明细见 dev-plan §50.9



### B4/S3（dev-plan §50.10–§50.11）：IC-Light 重打光

- **权重**（宿主 `/models`）：`iclight/iclight_sd15_fc.safetensors`（1639MB，默认）与
  `iclight/iclight_sd15_fbc.safetensors`（1639MB），来自 HF `lllyasviel/ic-light`（`gated=False`）；
  基座复用宿主既存的 **diffusers 目录格式 SD1.5** `/models/v1-5-pruned-emaonly-fp16`（零下载）。
- **算子族** `_common/server_ops/iclight.py`：`iclight.load`（变体→`iclight:<fc|fbc>`，进 LRU）
  + `iclight.relight`（重打光，两阶段）。关键机制（官方逐行等价）：UNet `conv_in` 扩到 8/12 通道、
  权重按 **delta（origin+offset）** `strict=True` 加载、猴子补丁 `unet.forward` 注入 `concat_conds`。
- **节点**：`iclight-load`（id 227）/ `iclight`（id 228）；`light_dir=none|left|right|top|bottom`，
  给了 `mask` 就按官方公式合成 127 灰底；`fbc` 可给 `bg` 图作为背景条件。
- **流水线**：`iclight-e2e-local`（wf 150）/ `iclight-e2e`（wf 151，docker 路径）。
- **复核**：`_tools/verify_iclight.py`（A1 尺寸 / A2 逐字节确定性 / A3 光方向物理判据 /
  A4 相对输入位移 / A5 再抠图 IoU / A6 highres 生效 / A7 执行器无关）——**17/17**。
- ⚠️ 常驻 4.07GB，与 flux（pinned 6.47GB）在 8GB 卡上互斥；fc/fbc 不要同时装载。
- ⚠️ 复现纪律：本族**显式传 `torch.Generator`** ⇒ 同种子逐字节可复现（含跨执行器）。



### B5/51.1：gate N —— `main()` 桩冒烟

`_tools/test-main-smoke.py`：对每个节点把 `flowx_client`/`image_io`/`executor_base` 换成桩，
用 flowx.json 参数默认值真跑一遍 `main()`。**为什么需要**：`node mock` 跑的是 `mock.py`，
跑不到 `main.py`（B4/S2 的 `NameError`、B4/S3 的可选参数问题都只在真机暴露）。
已挂进 `check-bundle.py`；负例自检 `--selftest` 5/5。当前 99 节点 = PASS 98 / SKIP 1 / FAIL 0。
改完 `main.py` 先跑：`python3 _tools/test-main-smoke.py <节点名>`。



### B5/51.3：InstantID 量化基线（原 `pipeline/instantid-ab-baseline.yaml`，wf 152；该目录已废弃）

受控 A/B（同底模/同参考脸/同 seed/同提示词，只改身份强度 0.8 → 0.0），用 `face.similarity`
度量身份余弦：**开启 0.7457 / 关闭基线 0.0356（Δ=+0.7101）** ⇒ 现有 InstantID 身份保持很强。
⚠️ 隧道下冷加载 SDXL(6.9GB)+CN(2.5GB) 实测 42 分钟 + >30 分钟；模型热了之后 512²/12 步
每分支约 6 分钟。⚠️ 失败执行会留 lease 钉住模型（`/model/unload` 的字段是 `target`，
对 pinned 项返回 `unloaded:(none)`），等 30 分钟自动过期。详见 dev-plan §51.3。



### B5/52：服务端插件归属簿修复 + G11 批量节点

- **服务端（已入库，未强制重启）**：修 `plugin_ops` 归属簿三个可证缺陷 —— ① 幽灵归属
  （手工删插件文件后归属簿仍指向它 ⇒ 假 409 且 DELETE 反 404）② 陈旧算子泄漏（同文件重传后
  改名/删掉的算子永久留在注册表）③ 回滚不补 `sys.modules`。新增
  `plugins.stale_owners` / `plugins.reconcile` / `plugins.plugin_module_name`，测试
  服务端仓 `flowx-pixelforge` 的 `inference-server/tests/test_plugin_registry.py`（15/15）。下次自然重启生效。
- **新节点（local-only，不进镜像）**：`image-batch-load`(229) / `image-batch-save`(230) /
  `image-montage`(231)；共享件 `_common/image_batch.py`、`_common/image_montage.py`。
- **流水线**：`batch-montage-preview`(wf 153) / `batch-roundtrip`(wf 154)。
- **复核**：`_tools/verify_batch.py`（10/10）：批量另存命名/等价性、拼图尺寸公式、格内逐字节保真。
- ⚠️ 服务端上传会**归一化图像编码**（灰度模式图会上传后重编码，像素不变）⇒ 判据写"等价"而非
  "字节一致"。⚠️ `image-montage` 的 `label=name` 必须接 `image-batch-load` 的 `names`。
- 明细见 dev-plan §52.1/§52.3/§52.4。



### B5/52.5：运维工具

- `_tools/purge-plugin-versions.py`（既有）：清理 `plugins.d` 里被取代的族版本文件（dry-run 默认）。
  本轮实测：插件文件 47→44、算子 113→104（删 seg 两个旧版 + tiled 一个旧版；当前版本完好）。
  未版本化的历史插件**不动**（老 bundle 还在用）。
- `_tools/index-e2e-out.py`（新增，**只读不搬文件**）：给 `~/flowx-e2e-out/` 建 `INDEX.md` ——
  按前缀报份数/最新一份/sha256/「不同 sha 个数」（= 同参数多次运行是否逐字节稳定的直接观测）。
  实测 143 组 / 269 文件 / 58.5MB。⚠️ 复核脚本按"最新一份"取产物 ⇒ 该目录**不能搬移归档**。


### B7/53：视频到视频（P2，v2v 换人/转绘）

- **节点（5 个）**：`load-video`(local-only，读本机原片并上传) / `video-to-frames` / `frames-to-video`
  / `video-repaint`（逐帧重绘，换人主力）/ `video-v2v`（整段 v2v）。
  算子族：`_common/server_ops/video_flow.py`（5 算子同文件，`OP_FAMILY=video_flow`）。
- **服务端改动**：`POST /videos`（原片字节入站 + 返回服务端路径）、
  `object_store._adopt_video_file`（VIDEO 预编码直通：拷进对象目录、不重编码）、
  `load_motion` 组合管 VAE dtype 二次断言（见下"真机定位缺陷"）。
  ⚠️ 这三处是**服务端代码**（非插件）⇒ 必须**重建/重启推理服务**才生效；
  算子本身走 `/admin/plugins` 热加载，无需重启。
- **帧序列契约**：帧批是**单个 IMAGE 对象的列表形态**（`GET /images/{id}?index=n` 取第 n 帧），
  节点间只传一个对象 ID（不是几十个 ID 拼串）。
- **真机定位缺陷（本批次修）**：`load_motion` 组合管出现「`vae.decode` 已被 `_decode_fp32`
  包装、VAE 权重却是 fp16」的不一致态 ⇒ `decode_latents` 里 conv2d 报
  `Input type (float) and bias type (c10::Half)`；**既有 t2v（`video.sample`）同样复现**。
  处置：① 核心 `load_motion` 在 offload 后二次断言 fp32；② 算子层 `align_vae_dtype()`
  （按 `inspect.ismethod` 判定"解码入口被包装过"，不按名字，抗多层调试包装）+
  `_VAEDtypeShim`（`force_upcast` 对外恒 False + encode/decode 出入参按真实 VAE 精度转换，
  拦住管道"按计算精度把 VAE 转 fp16"那一步）。
- **流水线**：`video-v2v-repaint.yaml`（跳舞视频换人：源片 + IPAdapter 参考人物 → 逐帧重绘）、
  `video-v2v-animatediff.yaml`（整段 v2v）。Studio wf 173/174。
- **验收**：算子契约由本仓 `_tools/check-op-signatures.py`（gate O，纯 AST）覆盖；集成测试在
  服务端仓 `flowx-pixelforge` 的 `inference-server/tests/test_video_flow.py`（抽帧/缩放纯逻辑 +
  VIDEO 直通，跨仓用 `FLOWX_NODES_DIR` 指向本仓）；真机实测见该仓 `ROADMAP.md` 阶段 9.5。
- ⚠️ 逐帧重绘耗时 = 帧数 × 单帧耗时：先用 `max_frames=8` + `width=512` 小样验证效果再放开全片。
- ⚠️ **有效去噪步数（真机事故 2026-10-14）**：v2v 管道的 `strength` 是**时间轴截断比例**，
  有效步数 = `int(steps × strength)` —— `steps=3, strength=0.6` 实际只跑 **1 步**（DDIM linspace
  3 步 = [999,666,333]，截断后只剩 t=333），提示词完全无效、测出 ρ(源,出)=0.80~0.86（"没有油画风"）。
  处置：算子打印有效步数（=0 报错 / =1 告警）、`video-v2v` 新增 `enforce_inference_steps`
  （ComfyUI 语义）、模板配比改 25×0.7；逐帧重绘同口径（`resolve_span`，≈`int(steps×strength)`）。

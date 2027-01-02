# 模型权重清单与离线依赖

> 各类权重目录、必需文件、上游仓库、大小、环境变量覆盖，以及离线 wheel 安装方式。

### G7 预处理器权重清单（`/models/preprocessors/`，宿主 `D:\flowx-data\models\preprocessors`）

G7 族算子（`preprocess.anyline/lineart/softedge/scribble/mlsd/normal/shuffle`）与既有
`preprocess.openpose/depth` 一样，**权重全部本地加载（零网络访问）**，缺文件时报错直接点名缺哪个文件。
任一权重缺失只影响对应那个算子，不影响其他算子与既有流水线。

| 节点 | 权重目录 | 必需文件 | 上游仓库 | 大小 |
| --- | --- | --- | --- | --- |
| `preprocess-anyline` | `anyline/` | `MTEED.pth` | `TheMistoAI/MistoLine` → `Anyline/MTEED.pth` | 0.25MB |
| `preprocess-lineart` | `lineart/` | `sk_model.pth`、`sk_model2.pth` | `lllyasviel/Annotators` | 17MB×2 |
| ↑（variant=anime） | `lineart_anime/` | `netG.pth` | `lllyasviel/Annotators` | 218MB |
| ↑（variant=standard） | — | 无权重（纯算法，无需下载） | — | — |
| `preprocess-softedge`（pidi） | `pidi/` | `table5_pidinet.pth` | `lllyasviel/Annotators` | 2.9MB |
| ↑（variant=hed） | `hed/` | `ControlNetHED.pth` | `lllyasviel/Annotators` | 29MB |
| `preprocess-scribble` | `pidi/` | `table5_pidinet.pth`（与 softedge 共用） | `lllyasviel/Annotators` | — |
| `preprocess-mlsd` | `mlsd/` | `mlsd_large_512_fp32.pth` | `lllyasviel/Annotators` | 6.3MB |
| `preprocess-normal` | `normalbae/` | `scannet.pt` | `lllyasviel/Annotators` | 291MB |
| `preprocess-shuffle` | — | 无权重（纯算法） | — | — |

> G7 族算子实现集中在 `_common/server_ops/preprocess_g7.py`（7 算子一个文件，由 `_tools/sync-common.py` 分发到 7 个节点目录）；三算子族 canny/depth/openpose 仍在 `_common/server_ops/preprocess.py`——**两族必须分开**：服务端上传文件名 = 算子名（点换下划线），跨文件重名算子一律 409 全量回滚。
| （既有）`preprocess-openpose` | `openpose/` | `body_pose_model.pth`、`hand_pose_model.pth`、`facenet.pth` | `lllyasviel/Annotators` | 510MB |
| （既有）`preprocess-depth` | `midas/` | `dpt_hybrid-midas-501f0c75.pt` | `lllyasviel/Annotators` | 493MB |

下载与落盘（本机无 GPU、无外网的环境：手机侧下载后离线送入宿主机）：

```bash
# 1) 有外网的一侧下载（huggingface.co；国内可换 hf-mirror.com，但 resolve 会 302 回 HF，
#    实际要能连 huggingface.co）
curl -L -O https://huggingface.co/lllyasviel/Annotators/resolve/main/scannet.pt
# 2) 送入宿主机 D:\flowx-data\models\preprocessors/<子目录>/（大文件用分块或局域网 HTTP，
#    docker cp 对 >100MB 文件在此隧道上会卡死）
```

### B2 权重清单（BiRefNet 抠图 + 人脸修复）

两类权重都是**本地加载、零网络访问**，缺文件时报错点名缺哪个文件与目标目录。

| 目录（`/models/`，宿主 `D:\flowx-data\models`） | 必需文件 | 上游 | 大小 | env 覆盖 |
| --- | --- | --- | --- | --- |
| `matting/lite/` | `config.json`、`birefnet.py`、`BiRefNet_config.py`、`model.safetensors` | HF `ZhengPeng7/BiRefNet_lite` | 178MB | `MATTING_MODELS_DIR` |
| `matting/main/` | 同上 4 件 | HF `ZhengPeng7/BiRefNet` | 445MB | 同上 |
| `matting/portrait/` | 同上 4 件 | HF `ZhengPeng7/BiRefNet-portrait` | 885MB | 同上 |
| `facerestore/` | `GFPGANv1.3.pth`（或 v1.2）、`RestoreFormer.pth` | TencentARC GitHub release | 349MB / 291MB | `FACERESTORE_MODELS_DIR` |
| `insightface/` | antelopev2 模型包（`models/antelopev2/*.onnx`） | insightface 官方 zip | 352MB | `INSIGHTFACE_HOME` |

要点：

- **matting 的 4 个文件必须同目录**：后三个是 `trust_remote_code` 的自定义建模代码，
  `config.json` 里 `bb_pretrained=false` ⇒ 不会再拉 backbone 预训练权重（离线可用）。
  下载后可用 `python -c "import json,struct;..."` 校验 safetensors 头（见 `_e2e` 复核脚本）。
- **facerestore 只支持 GFPGAN / RestoreFormer**：spandrel 0.4.2（当前最新发布版）的
  wheel 里没有 CodeFormer 架构，`face.restore(model='codeformer')` 会明确报错（dev-plan §48.7）。
- insightface 模型包（antelopev2）：`FaceAnalysis` 首次调用会自动下载到 `INSIGHTFACE_HOME`；
  **容器必须挂载 `/models`**，否则会下到容器临时层、重建即丢（踩过）。

**TEED 未纳入**：`TheMistoAI/TEED` 仓库已私有（401），controlnet_aux 的 `TEEDdetector`
在 0.0.10 里仅暴露类、拿不到可分发权重；软边缘需求由 `softedge(pidi/hed)` 覆盖。

**seg 未纳入**：controlnet_aux 0.0.10 无语义分割检测器（`segment_anything` 的 SamDetector
属 G2 批次），seg 语义由 G2 批次的 SAM 节点承接（见 dev-plan §四十四 G2）。

## Pillow：离线 wheel

远端 docker 宿主**没有外网**（`pip install` 报 `Network is unreachable`），故把
manylinux cp311 wheel 放在 `_wheels/` 随构建上下文带进去离线安装：

```bash
pip download Pillow==12.3.0 --only-binary=:all: --no-deps \
  --platform manylinux_2_28_x86_64 --python-version 3.11 --implementation cp --abi cp311 -d _wheels
```

升级 Pillow 时重跑上面这条并同步 Dockerfile 的版本号即可（只有这 9 个 PIL 节点用它）。

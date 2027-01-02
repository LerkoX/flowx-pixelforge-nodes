# PixelForge 节点包与共享镜像

[![License](https://img.shields.io/badge/license-GPL--3.0-blue)](LICENSE)

本仓库是 FlowX 节点包的**唯一事实源**：每个节点一个包（`flowx.json` + `main.py` +
`flowx_client.py`，部分带 `server_op.py` / `ui/` / `mock.py`），按
`nodes/<分类>/<节点>/` 两层组织。分类只是物理归组，**节点身份 = `flowx.json` 的 name**，
与目录位置无关（`sync-common.py` / `check-bundle.py` / `deploy-nodes.sh` 均按目录名全局唯一解析）。

Studio 通过 `node import` 导入这些包；docker 执行时从共享镜像
`lerkobba/flowx-pixelforge-nodes:v<BUNDLE_VERSION>` 的 `/opt/flowx-nodes/<name>/` 直接运行
（镜像内平铺，Dockerfile 构建时拍平），不再从 Studio 拉取代码。

## 仓库关系

| 仓库 | 角色 |
| --- | --- |
| [flowx](https://github.com/LerkoX/flowx) | DAG 执行引擎 |
| [flowx-studio](https://github.com/LerkoX/flowx-studio) | AI 可视化工作流平台（导入/运行本仓节点） |
| [flowx-pixelforge](https://github.com/LerkoX/flowx-pixelforge) | 推理服务（`inference-server/`：FastAPI 引擎 / 对象仓库 / 任务体系 / 模型管理 / 插件机制） |
| **flowx-pixelforge-nodes**（本仓） | 节点包 + 算子族单一事实源 `_common/server_ops/` + 共享件 + 共享镜像 + 门禁 |
| [flowx-vibe-coding](https://github.com/LerkoX/flowx-vibe-coding) | vibe coding 节点包与编排技能 |

- 本仓 `server_op.py` 经 `POST /admin/plugins` 自注册到推理服务的 `PLUGINS_DIR`，两边靠
  **内容 hash**天然对齐（族文件 `OP_VERSION` = 内容 hash12；上传时服务端按整文件 sha256 认出同一版本），
  拆仓不引入版本漂移。
- 原 `pipeline/` 历史 yaml 已废弃删除；流水线在 Studio 画布维护（`flowx-studio workflow list --json` 导出）。
- 跨仓测试：推理服务 `inference-server/tests/test_*_plugin.py` 需要本仓代码，用 `FLOWX_NODES_DIR`
  或并列同级目录 `../flowx-pixelforge-nodes` 定位。
- 历史上按批次（B3/B4/B5/B7）验收的过程记录已移入 [docs/batches.md](docs/batches.md)；
  其中引用的 `dev-plan §xx` 指 flowx-pixelforge 仓的 `docs/dev-plan.md`（拆分前历史文档）。

## 目录结构

```
nodes/<分类>/<节点>/   节点包：flowx.json / main.py / flowx_client.py（+ server_op.py / ui/ / mock.py）
_common/              共享件单一事实源：flowx_client.py、executor_base.py、widget-base.js 等
_common/server_ops/   算子族单一事实源（每组一个 <族>.py，含 OP_VERSION / OP_FAMILY / register）
_tools/               构建、同步、门禁与运维脚本（sync-common / check-ops / build-widget …）
_widget-template/     widget 构建模板
_wheels/              离线 wheel（Pillow）
Dockerfile            共享镜像定义（COPY . /opt/flowx-nodes/ 单层）
BUNDLE_VERSION        镜像 tag（构建与同步都读它）
sync-flowx-json.py    按清单把 image / executor.bundled 写进各 flowx.json
check-bundle.py       发布门槛（清单一致 + 共享件漂移 + gate J/L/M 等）
docs/                 批次记录 / 权重清单 / 机制详解 / 踩坑记录
skills/               节点相关技能（H3 提示词与视频生产）
```

**分类一览**（17 类）：`h3/`（MiniMax-H3 视频）· `wan/` · `qwen/` · `flux/` · `moss/` · `sd/`（SD1.5/SDXL/SD3 栈）·
`video/` · `image/` · `audio/` · `mask/`（分割/抠图）· `preprocess/` · `enhance/`（修复/超分/上色/打光）·
`core/`（I/O 与系统）· `common/`（流程控制）· `mm-api/`（MiniMax 云 API）· `ark-api/`（火山方舟 API）·
`misc/`（3D/换装等）。节点总数与版本以实际为准：`find nodes -name flowx.json | wc -l`、`cat BUNDLE_VERSION`。

## 快速开始

```bash
# 导入单个节点到 Studio（改代码后同名同版本原地更新需 --overwrite）
flowx-studio node import --type folder --path <本仓路径>/nodes/<分类>/<节点> --overwrite
flowx-studio node mock --id <N>     # 单节点 Mock 预览（无需 GPU）
```

## 加/改一个节点包（发布流程）

```bash
# 1. 改节点包代码或 flowx.json
# 2. 同步 + 门槛校验（必须通过）
python3 _tools/sync-common.py       # 改过 _common/ 才需要：分发共享件到各节点目录
python3 sync-flowx-json.py          # 按清单写 image / executor.bundled
python3 check-bundle.py             # 发布门槛（串跑 gate J/L/M 等 + 共享件漂移）
#    只改 widget（_common/widget-base.js 或某个 ui/widget-def.js）时：
python3 _tools/build-widget.py --all   # 重建全部 bundle（不重建 gate G 会拦）
# 3. bump 版本（镜像 tag 写在每个 flowx.json 里）
echo -n <新版本> > BUNDLE_VERSION && python3 sync-flowx-json.py && python3 check-bundle.py
# 4. 构建镜像（本机有 docker CLI 直接跑；远端 daemon 见下）
SKIP_PUSH=1 ./build-image.sh
# 5. 镜像内启动探针（可选但推荐）
python3 probe-image-nodes.py
# 6. Studio 侧全量重导节点包（同名同版本原地更新，流水线里的 name@version 引用无需改）
flowx-studio node import --type folder --path <本仓路径>/nodes/<分类>/<节点> --overwrite
```

- 只改 `_common/server_ops/<族>.py` 后，**该族的所有成员节点都必须重新 import**（否则旧节点包里的
  旧 `server_op.py` 会把旧插件重新上传）。
- 远端 daemon 构建：`python3 _tools/build-remote.py --host tcp://<daemon>:2375`。
- 发布顺序漏掉「全量重导」⇒ docker 执行器按旧 tag 拉旧镜像（详见 [docs/pitfalls.md](docs/pitfalls.md)）。

## 执行器分类（谁能进镜像 / 谁能跑 docker）

| 类 | 声明 | 说明 |
| --- | --- | --- |
| A 推理服务客户端 | `[local, docker]`、`preferredType: docker`、`bundled: true` + `image` | 只经 HTTP 调推理服务，镜像内 `python main.py` 即可跑（纯 stdlib） |
| B Studio 侧图像/蒙版/滤镜（PIL） | 同上 | 图片经对象仓库传递（`/images` 取/存），不碰本地文件；进镜像 + 离线 wheel 安装 |
| C 读写宿主文件 | `[local]`，无 `image`/`bundled` | `save-image` / `save-video` / `save-mesh` / `load-image` / `load-video` / `mask-paint` / `image-batch-*` 等；容器内看不到宿主文件 ⇒ **只能 local**；本地路径字段可声明画布上传控件（`kind:'file'`） |
| 非节点目录 | — | `_common` / `_tools` / `_widget-template` 不进镜像 |

C 的名单即 `sync-flowx-json.py` / `check-bundle.py` 里的 `LOCAL_ONLY` 常量，改分类时两处一起改。

## docker 节点的服务地址必须用内网

容器内**访问不了公网隧道地址**，所以：

- docker 节点的 `service_url` 绑 `{{ Param.service_url_internal }}`（docker bridge 网关，如 `http://172.17.0.1:8100`）；
- local 节点绑 `{{ Param.service_url }}`（Studio 所在网络的隧道地址）；
- **`service_url_host`** 是画布侧读取（模型下拉、预览帧、▶预览重放）需要的第三地址：
  docker 节点填 Studio 视角的地址（`{{ Param.service_url }}`），留空则回退 `service_url`；
  节点侧用 `flowx_client.host_base(url)` 构造预览帧 URL。`check-bundle.py` 校验 I 守住这条。

## 单一事实源与门禁

| 文件 / 工具 | 角色 |
| --- | --- |
| `Dockerfile` | 镜像构建：`COPY . /opt/flowx-nodes/`（单层）+ 清理（避免经典 builder 127 层上限） |
| `BUNDLE_VERSION` | 镜像 tag（构建与同步都读它） |
| `sync-flowx-json.py` | 按清单把 `image` / `executor.bundled` 写进各 `flowx.json`；清单外或 local-only 节点清掉这两字段 |
| `check-bundle.py` | **发布门槛**：清单一致 + 共享件漂移 + gate G/H/I/J/K/L/M/N/O/P 串跑 |
| `_tools/check-ops.py` | gate J：算子族文件与成员节点 `main.py` 算子一一对应、无孤儿、无跨文件重名；版本戳 == 内容 hash、`OP_FAMILY` == 文件 stem |
| `_tools/check-node-params.py` | gate M：`main.py`/`mock.py` 引用的参数名必须在 `flowx.json` 的 `parameters` 里 |
| `_tools/test-widget-ui.mjs` | gate L：DOM stub 真跑 `ui/node-widget.js`（上传控件、只读态、弹层关闭、widget 渲染） |
| `_tools/test-main-smoke.py` | 桩跑每个节点 `main()`（gate N，已挂进 check-bundle） |
| `test-op-versioning.py` | F1 版本化单测（新旧版本并存、旧版顶不掉新版、幂等、基名自动翻译） |
| `_tools/purge-plugin-versions.py` | 清掉服务端 `plugins.d` 里被取代的旧族版本文件（默认 dry-run） |

机制详解见 [docs/internals.md](docs/internals.md)（widget 系统、算子族 F1 版本化、共享件分发、取消语义、构建镜像）。
权重清单见 [docs/weights.md](docs/weights.md)。踩坑与长期抖动见 [docs/pitfalls.md](docs/pitfalls.md)。

## 「改完必跑」清单

改**任何**节点/共享件后按顺序跑（全部退出码 0 才算完）：

```bash
python3 _tools/sync-common.py            # 1) 分发共享件（改过 _common/ 才需要）
python3 check-bundle.py                  # 2) 发布门槛：清单 + 共享件漂移 + gate 串跑
python3 _tools/test-main-smoke.py        # 3) 每个节点真跑一遍 main()（桩）
node _tools/test-widget-ui.mjs           # 4) 画布控件交互回归
python3 _tools/reimport-nodes.py --check # 5) Studio 快照巡检（版本/镜像 tag/执行器）
```

常用运维脚本：`_tools/reimport-nodes.py`（节流重导/巡检）、`_tools/build-remote.py`（无 docker CLI 时经 Engine API 构建）、
`_tools/stub-inference.py`（推理服务离线桩）。

提交纪律：并行开发时用**显式路径** `git add <file> …`，不要 `git add -A`。
超时三层：`节点 timeout ≥ job_timeout ≥ 排队+计算`（gate P 硬校验）。

## Contributing

欢迎提交 Pull Request。首次贡献请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)（含 CLA 签署说明）。

## 引用与致谢

如果你的项目参考、借鉴或基于本项目构建，请在你的 README 或文档中放上本项目链接：

[PixelForge 节点包](https://github.com/LerkoX/flowx-pixelforge-nodes)

这是对我们工作的支持，也是我们持续维护的动力。

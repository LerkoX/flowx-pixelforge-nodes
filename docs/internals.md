# 机制详解

## 画布侧 widget（`ui/node-widget.js`）

每个节点包的画布控件是**预编译单文件 bundle**，由 `_common/widget-base.js`（通用渲染器）
`+ ui/widget-def.js`（本节点声明）+ 页脚拼接而成（`_tools/build-widget.py`）。

- **能力共享、展示声明制**：控件形态由 `widget-def.js` 的 `kind` 声明，渲染器只提供实现。
  现支持 `text` / `slider` / `select` / `model`（模型下拉，需 `service_url_host`）/ `curves`
  / `paint`（蒙版手绘）/ `file`（本机文件上传）；**未声明的节点界面上不会出现该入口**
  （不做“看到 `*_path` 就自动加上传按钮”这类猜测——`save-image.output_dir` 会被误伤）。
- `kind:'file'` 落地上传：跟 Studio 同源 `POST /api/v1/media/upload`（multipart、流式落盘、
  扩展名白名单、图片 32MB/视频 512MB），返回本机路径写回参数。**因此只能用在 local-only 节点**
  （gate K）：路径在 FlowX 那台机器上，docker/远端执行器看不见。上传目录 = Studio `media.roots`
  里名为 `flowx-input` 的根下面的 `uploads/`（默认 `~/flowx-input/uploads/`）。
- 预览/结果区直读本机文件（同源媒体端点 `/api/v1/media/file`），点击进可缩放弹层；
  弹层生命周期集中在 `mount` 顶部共用（`setLightbox/closeLightbox`），**三条关闭途径
  （✕ / 点遮罩空白 / Esc）必须全部可用**——1.3.0 因为漏传 `onClose` 且 Esc 监听挂在
  `mediaImageParam` 分支里，出过“预览图放大后关不掉”的事故，现由 gate L 守住。
- 改了 `widget-base.js` 或任一 `widget-def.js` ⇒ **必须重建全部 bundle**（`--all`），
  否则 gate G 拦；重建后重导受影响节点（`?v=<updatedAt>` 变化，画布刷新即取新 bundle）。

```bash
python3 _tools/build-widget.py --all --check   # 只校验产物是否最新
node _tools/test-widget-ui.mjs                  # 交互回归（自动扫描声明 kind:'file'/media*Output 的节点）
```

## 算子族文件与 F1 版本化（算子身份 = 实现内容）

族文件（`_common/server_ops/<族>.py`，由 `_tools/sync-common.py` 分发为成员节点的
`server_op.py`）顶部有 F1 合同，**改族文件时必须遵守**：

```python
OP_VERSION = "42636b08e915"   # 由 sync-common.py 依本文件内容自动改写（幂等），禁止手改
OP_FAMILY = "preprocess_g7"   # 必须等于文件名 stem（gate J 校验）

def register(registry):
    registry = _VersionedRegistry(registry, OP_VERSION)   # ← 必须；注册名变 <基名>@<版本>
```

- **版本 = 族文件内容 hash 前 12 位**（计算时把 stamp 行归零，避免自引用）。改一行实现 ⇒
  换版本 ⇒ 换算子名（`preprocess.anyline@42636b08e915`）⇒ 换落盘文件
  （`preprocess_g7_42636b08e915.py`）。**没改的族跨版本同名**，不产生新条目。
- **落盘名内容寻址**：同内容 = 同文件 = 幂等（并发自注册不再撞 409）；不同内容 = 不同文件 =
  **新旧版本在服务端并存、互不顶替**（旧版跑多少次也顶不掉新版）。
- **节点侧不用写版本**：`ensure_plugin` 返回服务端确认的实际算子名，`flowx_client` 内部把
  基名翻译成实际名（`call_op`/`submit_job` 自动翻译）——节点 `main.py` 照旧写
  `run_op("preprocess.anyline", …)` / `call_op(url, "sd.sample", …)` 即可。
- **老 bundle 兼容**：未版本化的历史算子（如 `sd.sample`、`preprocess.canny` 所在的旧插件文件）
  继续按基名工作；两种命名并存，无需停机或强制重导。
- **清理**：`plugins.d` 会随发版累积版本文件，用
  `python3 _tools/purge-plugin-versions.py [--apply]` 只删被取代的旧版本（默认 dry-run）。
- **例外**：`inference-op`（手工逃生舱）不走 `ensure_plugin`，其 `op_name` 参数要填
  `/ops` 里的**实际名**（含版本后缀）。

## 共享件单一事实源（`_common/` → 各节点目录）

`flowx_client.py` 曾分裂成 **3 个变体**（有无 `ensure_plugin`、`emit_preview` 新旧签名），
改一次协议字段要逐目录改、极易漂移。现在：

- 唯一事实源 = `_common/flowx_client.py`（超集：含 `ensure_plugin` + 新版
  `emit_preview(url, progress, tok, base, job_id)`）与 `_common/executor_base.py`；
- 各节点目录里的副本由 `_tools/sync-common.py` 生成（`--check` 只校验不改）；
- `check-bundle.py` 把"副本 == _common"作为**发布门槛**（漂移即非 0 退出），
  与 Dockerfile 清单校验收在同一道关卡里。

```bash
python3 _tools/sync-common.py          # 分发共享件
python3 _tools/sync-common.py --check  # 只校验漂移
python3 check-bundle.py                # 清单 + 共享件双重校验（发布门槛）
```

## 取消语义（两条路径 + 幂等）

节点被取消时，**两条路同时**保证远程任务不孤儿，实测两次都命中同一 job 属正常（`/interrupt`
按 job_id 幂等）：

1. **节点自清**：`flowx_client._register_inflight` 接管 SIGTERM/SIGHUP ⇒ `POST /interrupt`；
2. **Studio 兜底**：`interruptRemoteJobs` 按节点上报的 **job 标记**（`FLOWX_PREVIEW` 的
   `base`+`job_id`）转发中断 —— 所以**凡是提交 job 的节点都必须上报标记**（7 个 loader/vae
   节点本轮补齐；否则节点信号一旦输给执行器杀进程，任务就变孤儿）。

注意：中止一个**正在跑**的远程算子，服务端在**下一个检查点**（通常是步边界）才响应
`check_cancelled()`——中途看到的 `running` 是设计，不是失败。

## 构建镜像：两种等价方式

| 方式 | 命令 | 适用 |
| --- | --- | --- |
| CLI（原路径） | `./build-image.sh`（`SKIP_PUSH=1` 只构建不推送） | 有 docker CLI 的机器 |
| **Engine API**（无 CLI 环境） | `python3 _tools/build-remote.py --host tcp://<daemon>:2375` | Termux / 只能连通 daemon 的场合 |

两者镜像内容一致（上下文同按 `.dockerignore` 裁剪）。`build-remote.py` 的要点：
默认 **gzip 压缩上下文**（24MB → 14MB；cpolar 隧道对大 POST 不稳定，压缩后成功率高得多）
+ 失败重试 + 构建后自动校验 tag 落地。daemon 地址也可用环境变量
`FLOWX_DOCKER_HOST` / `DOCKER_HOST` 指定；`--dry-run` 只看会传什么。

⚠️ API 构建落在**远端 daemon 本地**，不推 Docker Hub —— 多机器要用时另跑 `docker push`。

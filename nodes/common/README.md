# flowx-common-nodes

FlowX 通用公共节点合集（流程控制 / 人机交互 / 系统辅助类，与 AI 媒体处理节点
[flowx-pixelforge-nodes](https://github.com/LerkoX/flowx-pixelforge-nodes) 分仓）。

每个节点是一个自包含目录（`flowx.json` + `main.py` + `flowx_client.py`），
`node import --type folder --path <节点目录>` 即可导入 Studio。节点包规范见
flowx-studio 仓库 `docs/11-node-package.md`。

## 节点清单

| 节点 | 说明 |
|---|---|
| [human-confirm](human-confirm/) | 🚦 人工确认门（human-in-the-loop）：流水线在此暂停等待人工 通过/拒绝，决策结果输出供下游分支 |

## human-confirm：人工确认门

**纯本地文件信箱协议，零服务依赖**（不碰推理服务 / 不改 Studio / 无网络交互）——
等待期间 GPU 机器可以关机，确认数据全在本地。

```
~/.flowx-confirm/
├── 1421_SwGate.json               # 待确认单（节点写：title/message/status=pending）
└── 1421_SwGate.decision.json      # 决策（人写：存在且 JSON 合法 = 决策完成）
```

流水线跑到本节点：写待确认单 → 每 `poll_seconds`（默认 5s）检查决策文件 →
读到决策后输出 `approved`（1/0）/`decision`/`comment`/`waited_seconds` 并清理
信箱，流水线继续。`approved` 可接下游条件分支：拒绝走替代路径（重试/降级/
人工介入），通过走主线。

### 人工决策

节点执行日志会打印现成命令。三种方式等价：

```bash
# 0. 画布节点按钮（推荐；需 flowx-studio server 含信箱桥端点——
#    internal/service/confirm.go 引入的版本起）：执行中节点上点 ✅通过/❌拒绝
# 1. 自带 CLI（装到 PATH：ln -s <仓库>/tools/flowx-confirm ~/.local/bin/）
flowx-confirm list                                   # 看有哪些在等
flowx-confirm decide 1421_SwGate approved "画质OK"   # 决策

# 2. echo 写决策文件（写一半会被节点容忍，下一轮重读）
echo '{"decision":"approved","comment":"ok"}' > ~/.flowx-confirm/1421_SwGate.decision.json

# 3. 任意编辑器改/建决策文件
```

决策值：`approved` / `rejected`，意见可选。

### 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `title` | 等待人工确认 | 待确认单标题 |
| `message` | （空） | 说明文本，支持 `{{ 上游.输出 }}` 模板——把待验收产物信息带进待确认单 |
| `timeout_minutes` | 0 | 0=无限等待；>0 到点按 `on_timeout` 自动决策 |
| `on_timeout` | reject | approve=自动通过 / reject=自动拒绝（下游走拒绝分支）/ fail=节点报错 |
| `poll_seconds` | 5 | 轮询决策文件间隔（秒） |

### 设计要点

- **重跑幂等**：节点启动时清掉旧决策文件、重写待确认单（重置 pending）——
  ResetFromNode / continue 重跑不留悬挂状态；
- **半截写入容忍**：决策文件 JSON 解析失败视为「还没写完」，下轮重读；
- **超时兜底**：`timeout_minutes=0` 无限等待（人工验收场景），>0 时按
  `on_timeout` 收尾；
- **只支持 local 执行器**（`supportedTypes: ["local"]`）：docker 容器文件系统
  与宿主不通，信箱文件写进容器人就看不到了——此节点天然只能本地跑；
- **信箱目录固化 `~/.flowx-confirm`**（平台约定）：画布按钮经 Studio 信箱桥端点
  （`internal/service/confirm.go`）写同一信箱——目录若做成节点参数，参数与
  Studio 配置分叉会让 widget 按钮和节点轮询看的是两个信箱。两端同读
  `FLOWX_CONFIRM_DIR` env 覆盖；
- **决策留痕**：决策后信箱清理，`decision/comment/waited_seconds` 留在节点
  输出与执行记录里。

### 流水线用法示例

```yaml
- id: HumanGate
  nodeRef: human-confirm@1.0.0
  config:
    params:
      title: "分镜画质验收"
      message: "第 {{ GenShot.shot_no }} 镜已生成（{{ GenShot.video }}），请验收后决策"
```

决策后接条件分支：`{{ HumanGate.approved }}` 为 `1` 走主线，`0` 走重试/替代分支。

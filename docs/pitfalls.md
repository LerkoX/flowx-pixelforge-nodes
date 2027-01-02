# 踩坑与长期抖动

## 已知的长期抖动（未修，记录在案）

`flowx_client.py` 由各节点目录各持一份副本，目前有 3 个变体（按功能子集裁剪：
带/不带 `ensure_plugin`、`emit_preview` 是否带 `base`/`job_id`）。调用 `ensure_plugin`
的节点都自带该函数，不影响运行；但若后续要统一升级客户端（如新增协议字段），
需要按目录逐个同步，或改为构建期注入单一副本。

## 发布顺序坑（镜像 tag 写在每个 flowx.json 里，这条最容易踩）

```
改节点 → bump BUNDLE_VERSION → sync-flowx-json.py → build-image.sh
       → reimport-nodes.py（全量！所有 flowx.json 的镜像 tag 都变了）
```

漏掉最后一步 ⇒ docker 执行器按快照里的旧 tag 拉**旧镜像**（实测 exec 721/728 都栽在这，
traceback 直接指出来）。

## 构建镜像的层数上限

Docker 经典 builder 有 127 层硬上限。v1.20.0 之前按节点逐条 `COPY <name>/*.py`
实测报 `max depth exceeded`，故 Dockerfile 已改为 `COPY . /opt/flowx-nodes/`（1 层）
+ 两条 RUN 清理；**新增节点无需再改 Dockerfile**（`check-bundle.py` 的清单门禁按
「所有含 flowx.json 的目录」判定）。

## 联调环境的三条坑

- **对象仓库有 TTL**：临时工作流别硬编码历史对象 id（现取句柄或用 `load-image` 现传）；
- **Studio 限流 100 req/min**：重导/翻页核对都要节流（`reimport-nodes.py` 已内置 1.25s，核对要退避）；
- **模型租约**：失败/中断的执行会留 30 分钟租约且其常驻条目不被驱逐 ⇒ 后续冷加载等 300s 后失败。
  排查入口 `vram-ops`（`action=leases`）或 `GET /leases`；清理 `action=unload`（可带 `lease`）。

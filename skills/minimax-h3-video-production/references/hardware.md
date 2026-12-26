# 硬件预算 · 部署 · 1080p 路线细节

> 配套 `SKILL.md`。

## 1. 时序 token 预算（决定能不能跑）

```
token/帧 = (W/16) × (H/16)
总 token ≈ token/帧 × 帧数
```
H3 的注意力是时序全连接的，token 与显存近似线性。

| 分辨率 | token/帧 | 124 帧 | 141 帧 | 158 帧 | 243 帧 | 12GB 卡 | 24GB 卡 |
|---|---|---|---|---|---|---|---|
| 640×384 | 960 | 119k | 135k | 152k | 233k | ✗ | ✓ |
| 832×480 | 1560 | 193k | 220k | 246k | 379k | ✗ | ✓ |
| 896×512 | 1792 | 222k | 253k | 283k | 435k | ✗ | ✓（≤158） |
| 960×544 | 2040 | 253k | 288k | 322k | 496k | ✗ | ✓（≤158） |
| 1152×648 | 2916 | 361k | 411k | 461k | 709k | ✗ | ✗ |
| 1344×768 | 4032 | 500k | 568k | 637k | 980k | ✗ | ✗ |
| 1920×1088 | 8160 | 1011k | 1152k | 1290k | 1983k | ✗ | ✗ |

实测（3090 24GB，torch 2.13/cu13.2，pruned int8 + sequential offload）：
- 832×480×124 → 采样 5m43s；832×480×158 → 约 9 分钟；896×512×141 → 约 10 分钟
- 采样期显存贴顶（7980~8020 / 8192 MB）
- 12GB 卡：832×480×124 直接 OOM（"CUDA out of memory … 已淘汰全部可淘汰的非在用模型仍不足"）

**结论**：24GB 卡甜点区 = 832×480 ~ 960×544 × 124~158 帧；**1080p 一律走超分**。

## 2. 新 24GB 卡部署（compshare native）

```bash
# 1) 代码（tar 管道比 scp 稳，scp 会断且不完整）
tar cf - --exclude=__pycache__ -C inference-server . | ssh root@HOST 'mkdir -p /root/work/inference-server && tar xf - -C /root/work/inference-server'

# 2) 安装（native：micromamba 自包含 Python 3.12 + torch 2.13/cu13.2）
cd /root/work/inference-server && bash install.sh --mode native

# 3) 无 systemd → 手写守护脚本
cat > /root/start-inference.sh <<'EOF'
#!/bin/bash
set -a; source /etc/flowx-inference/env; set +a
cd /root/work/inference-server
while true; do
  /opt/flowx-inference/py/bin/uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8100} >> /root/inference.log 2>&1
  sleep 5
done
EOF
chmod +x /root/start-inference.sh
cd /root && setsid bash /root/start-inference.sh > /tmp/inf.log 2>&1 < /dev/null &

# 4) 共享盘权重软链（先查 /model，逐字节比对大小）
M=/var/lib/flowx-inference/models
CO=/model/ModelScope/Comfy-Org/MiniMax-H3
MM=/model/ModelScope/MiniMax/MiniMax-H3
ln -sfn $MM/vae $M/minimax-h3/vae-diffusers
ln -sf  $MM/FL2VA/audio_vae/model.safetensors $M/minimax-h3/vae/minimax_h3_audio_vae_official.safetensors
ln -sf  $CO/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors $M/minimax-h3/diffusion_models/
ln -sf  $CO/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors $M/minimax-h3/text_encoders/
ln -sf  /model/ModelScope/lightx2v/Minimax-h3-Turbo/minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16.safetensors $M/minimax-h3/loras/
# config 目录要"拼"（共享盘 FL2VA 缺 scheduler → 只能本地建目录逐项软链）
mkdir -p $M/minimax-h3-config/FL2VA
for d in transformer video_vae audio_vae text_encoder tokenizer processor; do ln -sfn $MM/FL2VA/$d $M/minimax-h3-config/FL2VA/$d; done
ln -sfn $MM/scheduler $M/minimax-h3-config/FL2VA/scheduler     # scheduler 在仓库顶层，不在 FL2VA 里
ln -sfn $M /models                                              # 服务内路径

# 5) H3-Image（可选，用于生成配套首末帧）
ln -sf $CO_IMAGE/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors $M/minimax-h3-image/diffusion_models/
ln -sf $CO_IMAGE/vae/minimax_h3_image_vae_fp16.safetensors $M/minimax-h3-image/vae/
ln -sfn $MM_IMAGE/processor $M/minimax-h3-image/processor
ln -sfn $MM_IMAGE/tokenizer $M/minimax-h3-image/tokenizer
# transformer config：用 inspect.signature 取默认参数（绝不实例化模型，否则 OOM rc=137）
# scheduler config：文件名必须是 config.json

# 6) 超分权重
mkdir -p $M/upscale
ln -sf /model/HuggingFace/ai-forever/Real-ESRGAN/RealESRGAN_x2.pth $M/upscale/RealESRGAN_x2.pth
```

## 3. 服务端策略与对象

| 项 | 值 / 动作 |
|---|---|
| `VRAM_STRICT` | env 默认 1 → H3 被显存闸门误拒 → `POST /model/policy {"vram_strict":0}` |
| `OBJECT_TTL_ORPHAN_SECONDS` | 默认 1800 → 无人引用的组件对象被回收 → 失败后从第一个 loader 重跑整链 |
| 对象磁盘缓存 | `POST /objects/disk-cache {"enabled":true}` → 媒体对象（COND/LATENT/IMAGE）落盘可回载 |
| 组件加载 | 必须串行（TrLoad→LoraLoad→TeLoad→VaeLoad→Pipe），并发会 OOM 杀服务（job 404） |
| 插件版本守卫 | 同族已有更大版本戳时拒绝旧版上传（409）→ 部署新版前 `DELETE /admin/plugins/<族>_<旧戳>.py` |
| 显存判定 | `pgrep -f "uvicorn app.main"` 会匹配自身命令行 → 用 `curl /health` 判定 |

## 4. 1080p 交付路线（完整）

```
① H3 采样 896×512×141（≈10 分钟，显存贴顶）
② Decode → 1792×1024（video-enhance 内含 RealESRGAN x2）
③ 本地 ffmpeg lanczos → 1920×1080（1.07× 放大，肉眼几乎无损）
   或：采样 960×544 → x2 = 1920×1088 → 裁 8px = 原生 1080p，无二次放大
```
- `video-enhance`：`face_model="none"`（空串会被当默认值，仍去找 GFPGAN 权重而报错）；`upscale_model="RealESRGAN_x2"`；`tile=512` 分块省显存
- x4 在 24GB 卡会 OOM（结构性），要更高倍率就两次 x2 串联
- 多段拼接：先各自统一到 1920×1080/24fps，再 `ffmpeg -f concat -safe 0 -i list.txt -c copy`

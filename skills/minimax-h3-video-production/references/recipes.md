# 工作流模板 · prompt 骨架 · 常用命令

> 配套 `SKILL.md`。节点 ID 以 Studio 当前节点库为准（h3img-* 440~444、minimax-h3-* 331~439、video-enhance、save-video/save-image）。

## 1. H3 视频 FL2VA 工作流骨架

```yaml
Name: h3-<scene>-<action>
Param:
  service_url: "http://127.0.0.1:<tunnel_port>"
  service_url_host: "http://127.0.0.1:<tunnel_port>"
  service_token: "<INFERENCE_TOKEN>"
  width: "896"
  height: "512"
  num_frames: "141"          # 17n+5；≥124（5s 下限）；显存按 §hardware 预算
  steps: "5"                # turbo-4step LoRA → steps=5（diffusers 差 1）
  guidance: "0.0"           # schnell/蒸馏 LoRA 用 0；dev 蒸馏系列按需
  seed: "<固定，便于复用好构图>"
Graph: |
  stateDiagram-v2
    [*] --> LoadFirst
    [*] --> LoadLast
    [*] --> TrLoad
    TrLoad --> LoraLoad
    LoraLoad --> TeLoad
    TeLoad --> VaeLoad
    VaeLoad --> Pipe
    LoadFirst --> TextEncode
    LoadLast --> TextEncode
    Pipe --> TextEncode
    Pipe --> Sample
    TextEncode --> Sample
    Sample --> Decode
    Pipe --> Decode
    Decode --> Enhance
    Enhance --> SaveVideo
Nodes:
  LoadFirst:   # load-image@1.4.0  → image_path = 配套首帧（或上一段尾帧）
  LoadLast:    # load-image@1.4.0  → image_path = 配套末帧（背后干净）
  TrLoad:      # minimax-h3-transformer-load@1.0.0
                #   transformer: minimax_h3_fl2va_pruned_int8_convrot.safetensors
                #   offload: sequential
  LoraLoad:    # minimax-h3-lora-load@2.0.0
                #   lora: minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16.safetensors
                #   lora_scale: 1.0        （Ref2VA 改用 minimax_h3_ref2v_turbo_4step_v0.1_…）
  TeLoad:      # minimax-h3-te-load@1.0.0
                #   text_encoder: qwen3vl_32b_minimax_h3_int8_convrot.safetensors
                #   offload: sequential
  VaeLoad:     # minimax-h3-vae-load@1.0.0
                #   video_vae: vae-diffusers        （官方 diffusers 三分片）
                #   audio_vae: minimax_h3_audio_vae_official.safetensors
  Pipe:        # minimax-h3-pipe@1.0.0  shift_video 12.0 / shift_audio 3.0
  TextEncode:  # h3-text-encode@1.1.0
                #   image: "{{ LoadFirst.image }}"
                #   last_image: "{{ LoadLast.image }}"     # FL2VA 必填
  Sample:      # minimax-h3-sample@1.6.0
                #   cond: "{{ TextEncode.cond }}"
                #   image: "{{ LoadFirst.image }}"            # ← 与 encode 同时接！
                #   last_image: "{{ LoadLast.image }}"       # ← 与 encode 同时接！
  Decode:      # minimax-h3-decode@1.0.0
  Enhance:     # video-enhance@1.0.0
                #   face_model: "none"                      # 空串会被当默认值而报缺 GFPGAN
                #   upscale_model: "RealESRGAN_x2"
                #   tile: 512
  SaveVideo:   # save-video@1.2.0  → video: "{{ Enhance.video }}"
```

**Ref2VA 变体**：TextEncode 与 Sample 的 `references` 同时接
`'[{"type":"image","id":"{{ LoadFirst.image }}"},{"type":"video","id":"{{ LoadSeg.video }}"}]'`，
且 transformer 换 `minimax_h3_ref2va_pruned_int8_convrot.safetensors`、LoRA 换 ref2v turbo。
**视频参考下限 13 帧 @24fps**（2fps 采样 + 2 帧合并一组，12 帧会被服务端拒）。

## 2. FL2VA prompt 骨架（对齐句 + 三段 + 顺序锁）

```
How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second
mark of the target video; Picture 2 (from Shot 1) aligns with the <帧数/24> -second mark of the target video.

integrated_multimodal_description: [Shot 1] <状态> … FIRST, … THEN, … the whole mecha keeping the same size,
the same proportions and the same upright stance in every frame, never warping, never stretching and never
changing shape …

overall_soundscape: <环境音；事件按时间排序：断裂声在前、液压声后>

non_diegestic_music: <弦乐渐进 → 出井一记重击 → 长音收尾>
```
对齐句里的小数 = 帧数/24（141 帧 → 5.88；158 帧 → 6.58；124 帧 → 5.17）。

## 3. 配套首末帧（H3-Image）prompt 骨架

同一 seed、同一骨架，只换 `<场景段>` 与「背后是否干净」：

```
Photorealistic live-action film still, low-angle wide view looking up: the colossal matte gunmetal-grey
armored combat mecha with a glowing cyan visor stands full height at a moderate distance, occupying about
one third of the frame height with generous empty space above it, its entire body from head to armored feet
visible, seen from a front three-quarter view, legs planted apart, both arms hanging at its sides,
its back completely bare with no cables, no pipes, no hoses, no wires and no umbilical lines attached anywhere,
carrying only its own armor panels and shoulder equipment pods, <场景段：井内混凝土壁与黄色栈桥 / 地面与井口
圆环与晨光>, tiny orange-vested engineers for scale, the machine towering over the launch site
```

## 4. 常用命令

```bash
# 抽尾帧（续拍首帧）
ffmpeg -v error -sseof -0.05 -i 第一段.mp4 -frames:v 1 -q:v 2 tail_first.png -y

# 抽帧看运动（诊断形变/出画）
for t in 0 0.4 0.8 1.2 1.6 2.0 2.4 2.8 3.2 3.6 4.0; do ffmpeg -v error -ss $t -i v.mp4 -frames:v 1 -q:v 3 fr_${t}.jpg -y; done

# 统一到 1080p + 拼接（Termux 下 /tmp 不可写，写当前目录）
ffmpeg -v error -i A.mp4 -vf "scale=1920:1080:flags=lanczos" -c:v libx264 -preset slow -crf 17 \
  -pix_fmt yuv420p -c:a aac -b:a 160k -ar 48000 a_1080p.mp4 -y
printf "file '%s'\nfile '%s'\n" "$PWD/a_1080p.mp4" "$PWD/b_1080p.mp4" > cat.txt
ffmpeg -v error -f concat -safe 0 -i cat.txt -c copy -movflags +faststart out.mp4 -y

# 推理服务侧
curl -H "Authorization: Bearer $TOKEN" http://HOST:8100/health
curl -X POST -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"vram_strict":0}' http://HOST:8100/model/policy      # H3 必做（闸门会误拒）
curl -X POST -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"enabled":true}' http://HOST:8100/objects/disk-cache # 媒体对象保命
curl -X DELETE -H "Authorization: Bearer $TOKEN" http://HOST:8100/admin/plugins/flux_<旧戳>.py  # 传新版前先删旧族

# 工作流
flowx-studio workflow run --id <wf> --json
flowx-studio execution watch --id <exec>            # 首选监控
flowx-studio execution continue --id <exec> --from <节点> --file <yaml>
flowx-studio execution logs --id <exec> --limit 300
```

## 5. compshare 24GB 卡闭环

```bash
python3 -m compshare_cli instance start <id> --wait --timeout 540   # 售罄则循环重试
# … 部署（native install.sh + 手写守护脚本 + 软链权重 + 起隧道 + 跑）…
python3 -m compshare_cli instance stop <id> --yes                  # 结束必停（按小时计费）
python3 -m compshare_cli instance show <id> --json | grep -o '"State":"[^"]*"'
```

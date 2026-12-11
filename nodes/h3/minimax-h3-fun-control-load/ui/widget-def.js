const WIDGET_SPEC = {
  icon: '🧠',
  title: 'H3 Fun ControlNet 加载',
  fields: [
    { key: 'service_url', label: '推理服务 service_url', kind: 'text', mono: true, advanced: true },
    { key: 'controlnet', label: '控制网权重（model_patches/ 下）', kind: 'text', mono: true, default: 'minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors' },
    { key: 'dtype', label: 'dtype', kind: 'select', options: ['bf16', 'fp16'], default: 'bf16' },
    { key: 'offload', label: 'offload', kind: 'select', options: ['sequential', 'none'], default: 'sequential' },
    { key: 'service_url_host', label: 'service_url_host（可空）', kind: 'text', mono: true, advanced: true },
    { key: 'service_token', label: 'service_token（可空）', kind: 'text', mono: true, advanced: true },
    { key: 'job_timeout', label: '任务超时 job_timeout（秒）', kind: 'text', mono: true, advanced: true },
    { key: 'poll_interval', label: '轮询间隔 poll_interval（秒）', kind: 'text', mono: true, advanced: true },
  ],
  note: 'MiniMax-H3 Fun ControlNet-Union（curve-form pruned int8 convrot）。Depth/Canny/Pose/HED/MLSD/Scribble/Layout/Gray 8 种控制视频；2.0 注入 10 层（[0,5,...,45]）贴合优于 1.0。输出 CONTROL_NET → fun-control-apply',
}

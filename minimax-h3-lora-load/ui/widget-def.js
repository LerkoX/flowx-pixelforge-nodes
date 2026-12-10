const WIDGET_SPEC = {
  icon: '🧩',
  title: 'H3 LoRA 挂载（真·合并）',
  fields: [
    { key: 'service_url', label: '推理服务 service_url', kind: 'text', mono: true, advanced: true },
    { key: 'transformer', label: '上游 TRANSFORMER（边绑定）', kind: 'text', mono: true },
    { key: 'lora', label: 'LoRA 列表（逗号分隔，name@强度）', kind: 'text', mono: true, default: '' },
    { key: 'lora_scale', label: '默认强度', kind: 'slider', min: 0.1, max: 1.5, step: 0.05, default: 1.0 },
    { key: 'service_token', label: 'service_token（可空）', kind: 'text', mono: true, advanced: true },
    { key: 'job_timeout', label: '任务超时 job_timeout（秒）', kind: 'text', mono: true, advanced: true },
    { key: 'poll_interval', label: '轮询间隔 poll_interval（秒）', kind: 'text', mono: true, advanced: true },
  ],
  note: '真·合并节点：TrLoad → 本节点 → Pipe。原地挂 LoRA 旁路（随 offload 上下卡），幂等防重复挂载。合并不可逆——换组合需先驱逐组件。akatz 配方：h3_character_swap_v1.5.safetensors@1.0 + minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors@1.0',
}

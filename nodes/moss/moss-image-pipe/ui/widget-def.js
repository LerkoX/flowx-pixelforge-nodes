const WIDGET_SPEC = {
  icon: '🔧',
  title: 'MOSS-Image 管道组装',
  fields: [
    { key: 'service_url', label: '推理服务 service_url', kind: 'text', mono: true, advanced: true },
    { key: 'model', label: '官方仓库目录名', kind: 'text', mono: true, advanced: true },
    { key: 'lora', label: 'LoRA（name@strength；edit 用 moss_image_edit_lora_rank_64_bf16.safetensors）', kind: 'text', mono: true, advanced: false },
    { key: 'lora_scale', label: 'LoRA 默认强度', kind: 'number', advanced: true },
  ],
  note: '组件 → MOSSImagePipeline（挂 edit LoRA 后 gen 给图走指令编辑）',
}

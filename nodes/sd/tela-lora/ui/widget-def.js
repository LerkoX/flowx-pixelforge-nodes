const WIDGET_SPEC = {
  icon: '🧩',
  title: 'tela LoRA 编排',
  fields: [
    { key: 'lora_1', label: 'LoRA 1（file[:强度[:fold|branch|ref]]，可逗号多个）', kind: 'text', mono: true, default: '' },
    { key: 'lora_2', label: 'LoRA 2（可空）', kind: 'text', mono: true, default: '' },
    { key: 'lora_3', label: 'LoRA 3（可空）', kind: 'text', mono: true, default: '' },
    { key: 'lora_4', label: 'LoRA 4（可空）', kind: 'text', mono: true, default: '' },
  ],
  note: '输出 lora 逗号串 → 接 tela-load 的 lora_spec 参数。INT8 建议 :fold；INT4/NVFP4 用 :branch；CodecOPSD 用 :ref。改 LoRA 会让 tela-load 重启 sidecar',
}

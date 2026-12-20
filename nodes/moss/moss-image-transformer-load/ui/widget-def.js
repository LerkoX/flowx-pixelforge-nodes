const WIDGET_SPEC = {
  icon: '🧱',
  title: 'MOSS-Image Transformer 加载',
  fields: [
    { key: 'service_url', label: '推理服务 service_url', kind: 'text', mono: true, advanced: true },
    { key: 'model', label: '官方仓库目录名', kind: 'text', mono: true, advanced: true },
    { key: 'transformer', label: 'transformer 子目录（留空=目录）', kind: 'text', mono: true, advanced: true },
    { key: 'dtype', label: '精度（bf16/fp16/fp32）', kind: 'text', mono: true, advanced: false },
    { key: 'offload', label: 'offload（sequential/cuda/none）', kind: 'text', mono: true, advanced: false },
  ],
  note: 'MOSS-Image transformer 加载（5B 单流 DiT，bf16 ≈10GB，逐层 offload）',
}

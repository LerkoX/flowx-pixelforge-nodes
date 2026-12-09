const WIDGET_SPEC = {
  icon: '🎬',
  title: 'tela 引擎装载',
  fields: [
    { key: 'service_url', label: '推理服务 service_url', kind: 'text', mono: true, advanced: true },
    { key: 'service_url_host', label: '画布可达地址 service_url_host', kind: 'text', mono: true, advanced: true },
    { key: 'checkpoint', label: 'checkpoint（ref2va/fl2va/image -int4）', kind: 'text', mono: true, default: 'minimax-h3-ref2va-int4.safetensors' },
    { key: 'quant', label: 'quant（dit=w4a8,多段逗号）', kind: 'text', mono: true, default: 'dit=w4a8' },
    { key: 'vram_budget', label: '显存硬顶 vram_budget（auto/6/8/12/16gb）', kind: 'text', default: 'auto' },
    { key: 'lora', label: 'LoRA file:strength[:fold|branch|ref]（逗号）', kind: 'text', mono: true, default: '' },
    { key: 'spark', label: 'Spark 稀疏注意力（1开0关）', kind: 'text', default: 1 },
    { key: 'extra_flags', label: '追加 CLI flags（如 --ref-tokens codec）', kind: 'text', mono: true, default: '' },
    { key: 'port', label: '监听端口 port', kind: 'text', default: 8765 },
    { key: 'load_timeout', label: 'ready 等待秒数 load_timeout', kind: 'text', default: 600 },
    { key: 'job_timeout', label: 'job_timeout（秒）', kind: 'text', default: 900 },
    { key: 'service_token', label: 'service_token（可空）', kind: 'text', mono: true, advanced: true },
  ],
  note: '幂等 sidecar：alive+ready+指纹一致→复用。权重布局 diffusion_models/text_encoders/vae/loras（HF sfumato-ai/MiniMax-H3-INT4 11.8GB + Comfy-Org TE/VAE）',
}

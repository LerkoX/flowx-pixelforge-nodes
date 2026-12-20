const WIDGET_SPEC = {
  icon: '🎛️',
  title: 'MOSS-Image VAE 加载',
  fields: [
    { key: 'service_url', label: '推理服务 service_url', kind: 'text', mono: true, advanced: true },
    { key: 'model', label: '官方仓库目录名', kind: 'text', mono: true, advanced: true },
    { key: 'vae', label: 'vae 子目录（留空=目录）', kind: 'text', mono: true, advanced: true },
    { key: 'device', label: '设备（cuda/cpu）', kind: 'text', mono: true, advanced: false },
    { key: 'dtype', label: '精度（官方 fp32）', kind: 'text', mono: true, advanced: false },
  ],
  note: 'MOSS-Image VAE 加载（AutoencoderKLFlux2，32 通道小 VAE）',
}

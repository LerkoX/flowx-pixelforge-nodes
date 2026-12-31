const WIDGET_SPEC = {
  icon: '💾',
  title: 'MAGI-2 显存/性能',
  fields: [
    { key: 'vram_preset', label: '显存预设 vram_preset', kind: 'select', options: ['Auto (Detect GPU)', '8-12 GB (Ultra Low VRAM)', '16 GB (Low VRAM)', '24 GB (Balanced)', '32 GB (Fast)', 'Manual'], default: 'Auto (Detect GPU)' },
    { key: 'ram_cache_gb', label: 'ram_cache_gb（0=自动用空闲 RAM）', kind: 'text', default: 0 },
    { key: 'tile_size', label: 'VAE 解码分块 tile_size（-1=自动）', kind: 'text', default: -1 },
    { key: 'vram_cache_gb', label: 'vram_cache_gb（Manual 生效）', kind: 'text', default: 0, advanced: true },
    { key: 'experts_per_batch', label: 'experts_per_batch', kind: 'text', default: 64, advanced: true },
    { key: 'token_chunk', label: 'token_chunk', kind: 'text', default: 1024, advanced: true },
  ],
  note: '输出绑到 magi2-gen；12GB 卡用 8-12 GB 档或 Auto',
}

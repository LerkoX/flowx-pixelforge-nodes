const WIDGET_SPEC = {
  icon: '🎛️',
  title: 'MAGI-2 采样参数',
  fields: [
    { key: 'steps', label: '去噪步数 steps（16 全量；<4 必糊；DMD2 4~6）', kind: 'slider', min: 1, max: 32, step: 1, default: 16 },
    { key: 'seed', label: '随机种子 seed（-1 随机）', kind: 'text', default: -1 },
    { key: 'cache_mode', label: '步间缓存 cache_mode', kind: 'select', options: ['Off (Exact)', 'Fast (1.5x)', 'Turbo (1.9x)'], default: 'Off (Exact)' },
    { key: 'sampler', label: '采样器 sampler', kind: 'text', mono: true, default: 'euler', advanced: true },
    { key: 'scheduler', label: '调度器 scheduler', kind: 'text', mono: true, default: 'magi2_shifted', advanced: true },
    { key: 'video_shift', label: '视频 shift', kind: 'text', default: 7.0, advanced: true },
    { key: 'audio_shift', label: '音频 shift', kind: 'text', default: 3.0, advanced: true },
    { key: 'top_k', label: 'MoE top_k', kind: 'text', default: 8, advanced: true },
    { key: 'attention_backend', label: '注意力后端 attention_backend', kind: 'text', mono: true, default: 'Default', advanced: true },
  ],
  note: '输出绑到 magi2-gen 对应采样参数；步数 1~2 仅供冒烟（画面必糊），正式 16 步',
}

const WIDGET_SPEC = {
  icon: '🔊',
  title: '音轨替换/混音',
  fields: [
    { key: 'service_url', label: '推理服务 service_url', kind: 'text', mono: true, advanced: true },
    { key: 'video', label: '源视频对象 ID（或留空用 path）', kind: 'text', mono: true },
    { key: 'path', label: '本地视频路径（优先于对象 ID）', kind: 'text', mono: true, advanced: true },
    { key: 'audio_files', label: '本地音频路径（逗号分隔，如 TTS mp3）', kind: 'text', mono: true },
    { key: 'delays', label: '各音频起始秒（逗号，默认 0；说话区间对齐）', kind: 'text', mono: true },
    { key: 'volumes', label: '各音频音量（逗号，默认 1.0）', kind: 'text', mono: true },
    { key: 'keep_original', label: 'keep_original（1=保留原音轨压低混入）', kind: 'select', options: [
      { value: 0, label: '0 · 完全替换原音轨' },
      { value: 1, label: '1 · 保留原音轨并压低混入' }], default: 0 },
    { key: 'original_volume', label: '原音轨音量（keep_original=1 时，默认 0.25）', kind: 'text', default: '0.25', advanced: true },
    { key: 'output_dir', label: '输出目录', kind: 'text', mono: true, default: '~/flowx-output' },
    { key: 'service_token', label: 'service_token（可空）', kind: 'text', mono: true, advanced: true },
  ],
  note: 'v1.1.0：源视频无音轨自动生成静音底；混音后音轨补齐/截到视频时长（apad+atrim）',
}

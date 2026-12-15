const WIDGET_SPEC = {
  icon: '🧩',
  title: '视频拼接',
  fields: [
    { key: 'service_url', label: '推理服务 service_url', kind: 'text', mono: true, advanced: true },
    { key: 'videos', label: '视频 ID 列表（逗号分隔，按序拼接）', kind: 'text', mono: true },
    { key: 'crossfade', label: '音频交叉淡化秒数（0=硬切，仅 auto 且全有音轨）', kind: 'slider', min: 0, max: 2, step: 0.1, default: 0.5 },
    { key: 'trim_starts', label: '每段起始裁帧（逗号，如 0,2）', kind: 'text', mono: true, default: '' },
    { key: 'match_frames', label: '匹配帧硬切 match_frames（1=自动选最佳切点）', kind: 'select', options: [
      { value: 0, label: '关闭（固定切点/trim_starts）' },
      { value: 1, label: '开启（自动匹配帧：姿态+运动速度连续）' }], default: 0 },
    { key: 'match_search', label: '匹配帧搜索窗口（帧，默认 8）', kind: 'text', default: 8 },
    { key: 'color_match', label: '相邻段色彩匹配 color_match（1=开）', kind: 'select', options: [
      { value: 0, label: '关闭' },
      { value: 1, label: '开启（后段 RGB 增益对齐前段末帧）' }], default: 0 },
    { key: 'audio_mode', label: '音频模式 audio_mode', kind: 'select', options: [
      { value: 'auto', label: 'auto · 全部有音轨才拼（旧行为）' },
      { value: 'first', label: 'first · 只保留第一段音轨（补静音）' },
      { value: 'none', label: 'none · 纯视频' }], default: 'auto' },
    { key: 'filename_prefix', label: '文件名前缀', kind: 'text', default: 'flowx-long' },
    { key: 'output_dir', label: '输出目录', kind: 'text', mono: true, default: '~/flowx-output' },
    { key: 'service_token', label: 'service_token（可空）', kind: 'text', mono: true, advanced: true },
  ],
  mediaVideoOutput: 'file_path',
  note: '多段拼接：视频 concat 硬切 + 可选匹配帧自动切点（姿态+运动速度评分）/色彩匹配/音频模式；TTS 混音交给 audio-replace',
}

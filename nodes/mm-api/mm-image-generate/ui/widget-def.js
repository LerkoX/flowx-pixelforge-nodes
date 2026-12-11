const WIDGET_SPEC = {
  icon: '🖼️',
  title: 'MM 文生图（MiniMax 云端）',
  fields: [
    { key: 'prompt', label: '画面描述（prompt）', kind: 'textarea', placeholder: '描述主体/风格/构图/光线…' },
    { key: 'model', label: '模型（model）', kind: 'select', options: ['MiniMax-H3-Image', 'image-01'], default: 'MiniMax-H3-Image' },
    { key: 'aspect_ratio', label: '宽高比（aspect_ratio，X:Y 或 auto）', kind: 'select', options: ['1:1', '16:9', '9:16', '4:3', '3:4', '3:2', '2:3', '21:9', 'auto'], default: '1:1' },
    { key: 'area', label: '输出面积（area，仅 H3-Image）', kind: 'select', options: ['1K', '2K', '4K'], default: '2K' },
    { key: 'n', label: '张数（n）', kind: 'slider', min: 1, max: 10, step: 1, default: 1 },
    { key: 'prompt_optimizer', label: '云端 prompt 增强', kind: 'check', default: 'true' },
    { key: 'size', label: '精确尺寸 WIDTHxHEIGHT（与比例/面积互斥）', kind: 'text', mono: true, placeholder: '1024x1024', advanced: true },
    { key: 'region', label: 'API 区域', kind: 'select', options: ['cn', 'global', 'auto'], default: 'cn', advanced: true },
    { key: 'api_key', label: 'API key（留空回退 env）', kind: 'text', mono: true, advanced: true },
    { key: 'filename_prefix', label: '文件名前缀', kind: 'text', mono: true, default: 'mm-image', advanced: true },
    { key: 'output_dir', label: '落盘目录', kind: 'text', mono: true, default: '~/flowx-output', advanced: true },
  ],
  mediaImageOutput: 'file_path',
  note: 'H3-Image 默认 4K 面积；接口同步长轮询最长 ~610s（timeout 900s）。prompt 增强会改写 prompt，关闭时需明确比例或尺寸。',
}

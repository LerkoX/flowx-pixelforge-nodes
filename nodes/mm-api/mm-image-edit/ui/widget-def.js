const WIDGET_SPEC = {
  icon: '🎨',
  title: 'MM 图像编辑（MiniMax 云端）',
  fields: [
    { key: 'prompt', label: '编辑指令（用 <Picture 1> 引用参考图）', kind: 'textarea', placeholder: '<Picture 1> 的人物穿上 <Picture 2> 的衣服，保持姿势不变' },
    { key: 'images', label: '参考图（1~16 张，顺序=Picture 编号）', kind: 'files', accept: '.jpg,.jpeg,.png,.webp' },
    { key: 'aspect_ratio', label: '输出宽高比', kind: 'select', options: ['1:1', '16:9', '9:16', '4:3', '3:4', '3:2', '2:3', '21:9', 'auto'], default: '1:1' },
    { key: 'area', label: '输出面积', kind: 'select', options: ['1K', '2K', '4K'], default: '2K' },
    { key: 'n', label: '张数（n）', kind: 'slider', min: 1, max: 10, step: 1, default: 1 },
    { key: 'size', label: '精确尺寸 WIDTHxHEIGHT（互斥）', kind: 'text', mono: true, placeholder: '1024x1024', advanced: true },
    { key: 'region', label: 'API 区域', kind: 'select', options: ['cn', 'global', 'auto'], default: 'cn', advanced: true },
    { key: 'api_key', label: 'API key（留空回退 env）', kind: 'text', mono: true, advanced: true },
    { key: 'filename_prefix', label: '文件名前缀', kind: 'text', mono: true, default: 'mm-edit', advanced: true },
    { key: 'output_dir', label: '落盘目录', kind: 'text', mono: true, default: '~/flowx-output', advanced: true },
  ],
  mediaImageOutput: 'file_path',
  note: '编辑时云端 prompt 增强恒开（不可关）。参考图顺序即 <Picture N> 编号。适合角色卡/换装/多图融合。',
}

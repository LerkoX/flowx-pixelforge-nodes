const WIDGET_SPEC = {
  icon: '🗂️',
  title: 'Seedream 图层拆分（火山方舟）',
  fields: [
    { key: 'image', label: '待拆分图（必填，只能 1 张）', kind: 'file', accept: 'image/*', mono: true, placeholder: '~/flowx-input/xxx.png' },
    { key: 'prompt', label: '拆分意图（留空=自动识别所有主要元素）', kind: 'textarea', placeholder: '例如：把人物、衣服、背景分别拆成图层' },
    { key: 'model', label: '模型', kind: 'select', default: 'doubao-seedream-5-5-261028', options: [
      'doubao-seedream-5-5-261028', 'doubao-seedream-5-0-pro-260628', 'doubao-seedream-5-0-flash-260915'] },
    { key: 'size', label: '输出档位（仅档位）', kind: 'select', default: '(默认)', options: ['(默认)', 'auto', '1K', '1.5K', '2K'] },
    { key: 'layer_max_images', label: '最多输出图片数（仅 5.5，2~100，含底图）', kind: 'text', mono: true, advanced: true },
    { key: 'text_recognition', label: '富文本 OCR（仅 5.5）', kind: 'select', default: '(不传)', options: ['(不传)', 'true', 'false'], advanced: true },
    { key: 'output_format', label: '底图格式（图层恒为 png）', kind: 'select', default: '(默认)', options: ['(默认)', 'png', 'jpeg'], advanced: true },
    { key: 'watermark', label: '水印', kind: 'select', default: '(不传)', options: ['(不传)', 'true', 'false'], advanced: true },
    { key: 'timeout', label: '同步请求超时（秒）', kind: 'text', mono: true, default: '900', advanced: true },
    { key: 'base_url', label: 'API 基地址', kind: 'text', mono: true, advanced: true },
    { key: 'api_key', label: 'API key（留空回退 env）', kind: 'text', mono: true, advanced: true },
    { key: 'filename_prefix', label: '文件名前缀', kind: 'text', mono: true, default: 'seedream-layers', advanced: true },
    { key: 'output_dir', label: '落盘目录', kind: 'text', mono: true, default: '~/flowx-output', advanced: true },
  ],
  mediaImageOutput: 'base_path',
  note: '把单张图拆成 1 张底图（z_index=0）+ 多个带透明通道的 PNG 图层（5.5 最多 99 层 + OCR，5.0 最多 16 层）。'
    + '每层的 z_index / name / description / bounding_box / text_recognition 见返回区 layers JSON。'
    + '⚠️ 只能输入 1 张图；任一图层失败则整体报错（不支持部分成功）；图层场景不支持 background。',
}

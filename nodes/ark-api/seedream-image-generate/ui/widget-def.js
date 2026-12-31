const WIDGET_SPEC = {
  icon: '🖼️',
  title: 'Seedream 图片生成（火山方舟）',
  fields: [
    { key: 'prompt', label: '提示词（中文 ≤300 字 / 英文 ≤600 词）', kind: 'textarea', placeholder: '描述画面；用自然语言说明宽高比/形状/用途，模型据此决定尺寸' },
    { key: 'model', label: '模型', kind: 'select', default: 'doubao-seedream-5-5-261028', options: [
      'doubao-seedream-5-5-261028', 'doubao-seedream-5-0-pro-260628',
      'doubao-seedream-5-0-flash-260915', 'doubao-seedream-4-0-20260415'] },
    { key: 'images', label: '参考图列表（5.5/5.0 ≤10 张，4.0 ≤14 张）', kind: 'files', accept: 'image/*' },
    { key: 'size', label: '尺寸：档位或 <宽>x<高>（两种不可混用）', kind: 'text', mono: true, placeholder: '2K / 1.5K / 2048x2048（留空用默认）' },
    { key: 'output_format', label: '输出格式（5.5/5.0）', kind: 'select', default: '(默认)', options: ['(默认)', 'png', 'jpeg'] },
    { key: 'background', label: '透明通道（5.5/5.0）', kind: 'select', default: '(默认)', options: ['(默认)', 'auto', 'transparent', 'opaque'] },
    { key: 'sequential', label: '组图模式（仅 4.0）', kind: 'select', default: '(不传)', options: ['(不传)', 'true', 'false'] },
    { key: 'max_images', label: '组图最大张数（仅 4.0，1~15）', kind: 'text', mono: true, advanced: true },
    { key: 'watermark', label: '水印（服务端默认 true）', kind: 'select', default: '(不传)', options: ['(不传)', 'true', 'false'], advanced: true },
    { key: 'optimize_mode', label: '提示词优化', kind: 'select', default: '(不传)', options: ['(不传)', 'standard', 'fast'], advanced: true },
    { key: 'response_format', label: '返回方式', kind: 'select', default: 'url', options: ['url', 'b64_json'], advanced: true },
    { key: 'safety_identifier', label: '终端用户标识（5.5/5.0）', kind: 'text', mono: true, advanced: true },
    { key: 'timeout', label: '同步请求超时（秒）', kind: 'text', mono: true, default: '900', advanced: true },
    { key: 'base_url', label: 'API 基地址', kind: 'text', mono: true, advanced: true },
    { key: 'api_key', label: 'API key（留空回退 env）', kind: 'text', mono: true, advanced: true },
    { key: 'filename_prefix', label: '文件名前缀', kind: 'text', mono: true, default: 'seedream', advanced: true },
    { key: 'output_dir', label: '落盘目录', kind: 'text', mono: true, default: '~/flowx-output', advanced: true },
  ],
  mediaImageOutput: 'file_path',
  note: '同步接口：一次请求返回全部图片，节点立即落盘（URL 仅 24h 有效）。多张产物见返回区 file_paths。'
    + '⚠️ 同步接口无法中途取消（请求已在服务端计算）。'
    + '透明底（background=transparent）不能与 output_format=jpeg 同用；4.0 不支持透明通道与 output_format。',
}

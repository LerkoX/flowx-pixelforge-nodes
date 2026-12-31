const WIDGET_SPEC = {
  icon: '🔊',
  title: 'Seed Audio 音频生成（火山方舟）',
  fields: [
    { key: 'prompt', label: '音频描述（⚠️ 时长写在这里：「请生成一段 10 秒钟的…」）', kind: 'textarea', placeholder: '例如：请生成一段 10 秒钟的森林清晨环境音：鸟鸣、风吹树叶、远处溪流' },
    { key: 'model', label: '模型', kind: 'select', default: 'doubao-seed-audio-1-5-261128', options: ['doubao-seed-audio-1-5-261128'] },
    { key: 'images', label: '参考图列表（可选）', kind: 'files', accept: 'image/*' },
    { key: 'videos', label: '参考视频（每行一个，**仅公网 URL / asset://**）', kind: 'textarea', placeholder: 'https://example.com/a.mp4' },
    { key: 'audios', label: '参考音频列表（可选）', kind: 'files', accept: 'audio/*' },
    { key: 'watermark', label: '水印', kind: 'select', default: '(不传)', options: ['(不传)', 'true', 'false'], advanced: true },
    { key: 'duration', label: 'duration（⚠️ 实验性：仅 music 请求支持，text_to_audio 会报错，建议留空）', kind: 'text', mono: true, advanced: true },
    { key: 'output_format', label: '输出格式（取值未确认，建议留空；实测返回 wav）', kind: 'text', mono: true, advanced: true },
    { key: 'timeout', label: '同步请求超时（秒）', kind: 'text', mono: true, default: '900', advanced: true },
    { key: 'base_url', label: 'API 基地址', kind: 'text', mono: true, advanced: true },
    { key: 'api_key', label: 'API key（留空回退 env）', kind: 'text', mono: true, advanced: true },
    { key: 'filename_prefix', label: '文件名前缀', kind: 'text', mono: true, default: 'seed-audio', advanced: true },
    { key: 'output_dir', label: '落盘目录', kind: 'text', mono: true, default: '~/flowx-output', advanced: true },
  ],
  note: '同步接口 POST /contents/generations（不是 /tasks），响应 content.audios[].url，节点立即落盘。'
    + '⚠️ 实测时长由 prompt 自然语言控制：写明「10 秒钟」→ 10.000s；不写时长 → 仅 0.48s。'
    + '⚠️ 节点只发送已验证存在的参数（model/content/duration/watermark/output_format）——方舟对未知参数静默忽略并照常执行（真实计费）。'
    + '同步接口无法中途取消。产物路径见返回区 file_paths。',
}

const WIDGET_SPEC = {
  icon: '📝',
  title: 'MM 语音识别（MiniMax 云端）',
  fields: [
    { key: 'audio_file', label: '音频文件（mp3/wav）', kind: 'file', accept: '.mp3,.wav', noPreview: true },
    { key: 'response_format', label: '输出格式', kind: 'select', options: ['json', 'verbose_json', 'srt', 'vtt'], default: 'json' },
    { key: 'timestamp_level', label: '时间戳粒度（srt/vtt/verbose_json）', kind: 'select', options: ['(默认)', 'sentence', 'word'], default: '(默认)' },
    { key: 'language', label: '语种提示（BCP-47，如 zh/en）', kind: 'text', placeholder: '留空自动', advanced: true },
    { key: 'model', label: 'STT 模型', kind: 'text', mono: true, default: 'speech-02-stt', advanced: true },
    { key: 'region', label: 'API 区域', kind: 'select', options: ['cn', 'global', 'auto'], default: 'cn', advanced: true },
    { key: 'api_key', label: 'API key（留空回退 env）', kind: 'text', mono: true, advanced: true },
    { key: 'output_dir', label: 'srt/vtt 落盘目录', kind: 'text', mono: true, default: '~/flowx-output', advanced: true },
  ],
  note: '识别文本/srt 全文在节点返回区查看；srt/vtt 直接落盘可接字幕流水线。',
}

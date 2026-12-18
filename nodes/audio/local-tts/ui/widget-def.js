const WIDGET_SPEC = {
  icon: '🗣️',
  title: '本地 TTS（CosyVoice3）',
  fields: [
    { key: 'service_url', label: '推理服务 service_url', kind: 'text', mono: true, advanced: true },
    { key: 'text', label: '要合成的文本（对白/旁白）', kind: 'text' },
    { key: 'prompt_text', label: 'zero_shot 音色提示（<|endofprompt|> 后写风格）', kind: 'text', default: 'You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。' },
    { key: 'reference_audio', label: '参考音色本地路径（可空用内置）', kind: 'text', mono: true },
    { key: 'mode', label: '合成模式 mode', kind: 'select', options: [
      { value: 'zero_shot', label: 'zero_shot · 参考音色（默认）' },
      { value: 'cross_lingual', label: 'cross_lingual · 跨语种克隆' },
      { value: 'instruct2', label: 'instruct2 · 指令控制' }], default: 'zero_shot' },
    { key: 'speed', label: '语速 speed（0.5~2.0）', kind: 'slider', min: 0.5, max: 2.0, step: 0.05, default: 1.0 },
    { key: 'seed', label: '随机种子（-1=随机）', kind: 'text', default: -1 },
    { key: 'filename_prefix', label: '文件名前缀', kind: 'text', default: 'tts_' },
    { key: 'service_token', label: 'service_token（可空）', kind: 'text', mono: true, advanced: true },
  ],
  note: '全本地 CosyVoice3（零云 API）；输出 wav 落盘 file_path 可直接接 audio-replace',
}

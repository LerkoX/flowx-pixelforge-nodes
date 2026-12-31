const WIDGET_SPEC = {
  icon: '🎬',
  title: 'MAGI-2 生成（T2V / I2V / R2V）',
  fields: [
    { key: 'image', label: 'I2V 首帧图对象 ID（LoadImage.image）', kind: 'text', mono: true, default: '' },
    { key: 'reference_images', label: 'R2V 参考图对象 ID（逗号分隔多个）', kind: 'text', mono: true, default: '' },
    { key: 'reference_video', label: 'R2V 参考视频对象 ID（LoadVideo.video）', kind: 'text', mono: true, default: '' },
    { key: 'reference_audio', label: 'R2V 参考音频对象 ID（LoadAudio.audio）', kind: 'text', mono: true, default: '' },
    { key: 'port', label: 'sidecar 端口 port（0=last_port）', kind: 'text', mono: true, default: 0 },
    { key: 'render_timeout', label: 'render_timeout（秒）', kind: 'text', default: 3600 },
    { key: 'service_url', label: '推理服务 service_url', kind: 'text', mono: true, advanced: true },
    { key: 'service_url_host', label: '画布可达地址 service_url_host', kind: 'text', mono: true, advanced: true },
    { key: 'service_token', label: 'service_token（可空）', kind: 'text', mono: true, advanced: true },
    { key: 'job_timeout', label: 'job_timeout（秒）', kind: 'text', default: 4200, advanced: true },
    { key: 'poll_interval', label: 'poll_interval（秒）', kind: 'text', default: 5, advanced: true },
  ],
  note: '参数由上游小节点绑定：prompt←Magi2Prompt · 尺寸/帧率/时长←Magi2Size · 采样←Magi2Sampling · 显存性能←Magi2Perf；此处只留媒体输入与连接/超时。需先 magi2-load（模型资产接 Magi2Assets）',
}

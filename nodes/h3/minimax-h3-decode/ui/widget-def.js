const WIDGET_SPEC = {
  icon: '🧩',
  title: 'MiniMax H3 解码',
  fields: [
    { key: 'service_url', label: '推理服务 service_url', kind: 'text', mono: true, advanced: true },
    { key: 'model_ref', label: 'MiniMax H3 MODEL 引用 ID（model_ref）', kind: 'text', mono: true },
    { key: 'latent', label: 'LATENT 对象 ID（必填，接 h3-sample）', kind: 'text', mono: true },
    { key: 'silent', label: '静音（1=不生成音轨，输出纯视频 mp4）', kind: 'select', options: [{ value: 1, label: '1 静音（无音轨）' }, { value: 0, label: '0 带音频（默认）' }], default: 0 },
    { key: 'job_timeout', label: 'job_timeout（秒）', kind: 'text', default: 1800, advanced: true },
    { key: 'service_token', label: 'service_token（可空）', kind: 'text', mono: true, advanced: true },
  ],
  note: '联合 LATENT → VIDEO（双 VAE 解码 + 32kHz 立体声 mux）· model 取 vae/audio_vae 组件',
}

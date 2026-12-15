const WIDGET_SPEC = {
  icon: '🔍',
  title: 'tela 超分（RelayVSR / SeedVR2）',
  fields: [
    { key: 'service_url', label: '推理服务 service_url', kind: 'text', mono: true, advanced: true },
    { key: 'service_url_host', label: '画布可达地址 service_url_host', kind: 'text', mono: true, advanced: true },
    { key: 'video', label: '待超分视频对象 ID（与 image 二选一）', kind: 'text', mono: true, default: '' },
    { key: 'image', label: '待超分图片对象 ID（与 video 二选一）', kind: 'text', mono: true, default: '' },
    { key: 'upscaler', label: '超分规格 upscaler', kind: 'text', mono: true, default: 'relayvsr:x2' },
    { key: 'crf', label: 'CRF（视频输出）', kind: 'text', default: 16 },
    { key: 'extra_options', label: '追加 options key=value（逗号）', kind: 'text', mono: true, default: '' },
    { key: 'render_timeout', label: 'render 超时（秒）', kind: 'text', default: 1800 },
    { key: 'job_timeout', label: 'job_timeout（秒）', kind: 'text', default: 1800 },
    { key: 'service_token', label: 'service_token（可空）', kind: 'text', mono: true, advanced: true },
  ],
  note: 'standalone 超分：relayvsr:x2/:x4（快）/ seedvr2 / seedvr2-7b（高质）。需 tela-load 已就绪且 upscale_models/ 权重存在',
}

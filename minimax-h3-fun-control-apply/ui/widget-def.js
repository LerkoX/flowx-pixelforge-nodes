const WIDGET_SPEC = {
  icon: '🎛️',
  title: 'H3 Fun ControlNet 应用',
  fields: [
    { key: 'service_url', label: '推理服务 service_url', kind: 'text', mono: true, advanced: true },
    { key: 'strength', label: '控制强度 strength', kind: 'slider', min: 0.1, max: 2.0, step: 0.05, default: 1.0 },
    { key: 'start_percent', label: 'start_percent（sigma 窗口起点）', kind: 'slider', min: 0.0, max: 1.0, step: 0.05, default: 0.0 },
    { key: 'end_percent', label: 'end_percent（sigma 窗口终点）', kind: 'slider', min: 0.0, max: 1.0, step: 0.05, default: 1.0 },
    { key: 'service_url_host', label: 'service_url_host（可空）', kind: 'text', mono: true, advanced: true },
    { key: 'service_token', label: 'service_token（可空）', kind: 'text', mono: true, advanced: true },
    { key: 'job_timeout', label: '任务超时 job_timeout（秒）', kind: 'text', mono: true, advanced: true },
    { key: 'poll_interval', label: '轮询间隔 poll_interval（秒）', kind: 'text', mono: true, advanced: true },
  ],
  note: 'H3 Fun ControlNet 应用：CONTROL_NET + MODEL + 控制视频 → MODEL。控制视频（Depth/Canny/Pose 等灰度序列）须与生成帧数/画布严格一致（17n+5 帧、同 H×W）；end_percent 调低让控制在中后期退出，保留纹理',
}

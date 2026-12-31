const WIDGET_SPEC = {
  icon: '🧠',
  title: 'MAGI-2 加载（sidecar）',
  fields: [
    { key: 'port', label: '端口 port', kind: 'text', mono: true, default: 8766 },
    { key: 'load_timeout', label: 'load_timeout（秒）', kind: 'text', default: 300 },
    { key: 'service_url', label: '推理服务 service_url', kind: 'text', mono: true, advanced: true },
    { key: 'service_url_host', label: '画布可达地址 service_url_host', kind: 'text', mono: true, advanced: true },
    { key: 'service_token', label: 'service_token（可空）', kind: 'text', mono: true, advanced: true },
    { key: 'job_timeout', label: 'job_timeout（秒）', kind: 'text', default: 600, advanced: true },
    { key: 'poll_interval', label: 'poll_interval（秒）', kind: 'text', default: 5, advanced: true },
  ],
  note: '模型/编码器/解码器路径由 Magi2Assets 节点绑定（不接则用 /opt/magi2/models 默认资产）；load 后登记外部引擎 magi2@port',
}

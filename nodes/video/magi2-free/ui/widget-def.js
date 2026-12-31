const WIDGET_SPEC = {
  icon: '🧹',
  title: 'MAGI-2 显存释放',
  fields: [
    { key: 'port', label: '端口（0=全部实例）', kind: 'text', mono: true, default: 0 },
    { key: 'service_url', label: '推理服务 service_url', kind: 'text', mono: true, advanced: true },
    { key: 'service_url_host', label: '画布可达地址 service_url_host', kind: 'text', mono: true, advanced: true },
    { key: 'service_token', label: 'service_token（可空）', kind: 'text', mono: true, advanced: true },
    { key: 'job_timeout', label: 'job_timeout（秒）', kind: 'text', default: 300, advanced: true },
    { key: 'poll_interval', label: 'poll_interval（秒）', kind: 'text', default: 5, advanced: true },
  ],
  note: 'POST /free：gc + empty_cache 回收显存（保留 sidecar 进程；下次 gen 自动重新加载）',
}

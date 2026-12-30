const WIDGET_SPEC = {
  icon: '⏹️',
  title: 'tela 停止服务',
  fields: [
    { key: 'service_url', label: '推理服务 service_url', kind: 'text', mono: true, advanced: true },
    { key: 'service_url_host', label: '画布可达地址 service_url_host', kind: 'text', mono: true, advanced: true },
    { key: 'service_token', label: 'service_token（可空）', kind: 'text', mono: true, advanced: true },
    { key: 'port', label: '端口（0=全部实例）', kind: 'text', mono: true, advanced: true },
  ],
  note: '停止 tela serve sidecar 进程并清 state（/free 只回收显存；stop 释放进程内存与端口）',
}

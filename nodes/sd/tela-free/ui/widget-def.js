const WIDGET_SPEC = {
  icon: '🧹',
  title: 'tela 显存释放',
  fields: [
    { key: 'service_url', label: '推理服务 service_url', kind: 'text', mono: true, advanced: true },
    { key: 'service_url_host', label: '画布可达地址 service_url_host', kind: 'text', mono: true, advanced: true },
    { key: 'service_token', label: 'service_token（可空）', kind: 'text', mono: true, advanced: true },
    { key: 'port', label: '端口（0=全部实例）', kind: 'text', mono: true, advanced: true },
  ],
  note: 'POST /free 回收 DiT/codec 显存（~12.7GiB）；下次 render 自动恢复 ~473ms',
}

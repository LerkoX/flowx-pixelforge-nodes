const WIDGET_SPEC = {
  icon: '🆚',
  title: '视频对比',
  fields: [
    { key: 'video_a', label: '左侧视频对象 ID（video_a）', kind: 'text', mono: true },
    { key: 'video_b', label: '右侧视频对象 ID（video_b）', kind: 'text', mono: true },
    { key: 'service_url', label: '推理服务 service_url', kind: 'text', mono: true, advanced: true },
    { key: 'service_url_host', label: '宿主机侧服务地址（service_url_host，可空）', kind: 'text', mono: true, advanced: true },
    { key: 'service_token', label: 'service_token（可空）', kind: 'text', mono: true, advanced: true },
    { key: 'job_timeout', label: '任务超时（秒）', kind: 'text', mono: true, advanced: true },
  ],
  videoCompare: ['video_a', 'video_b'],
  note: '两路视频同步对比：拖分割线、▶/⏸联动、单帧步进、帧号显示',
}

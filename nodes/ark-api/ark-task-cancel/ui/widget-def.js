const WIDGET_SPEC = {
  icon: '🛑',
  title: '方舟任务取消/删除',
  fields: [
    { key: 'task_id', label: '任务 ID（cgt-...）', kind: 'text', mono: true, placeholder: '来自 seedance-video-generate / ark-task-query' },
    { key: 'base_url', label: 'API 基地址', kind: 'text', mono: true, advanced: true },
    { key: 'api_key', label: 'API key（留空回退 env）', kind: 'text', mono: true, advanced: true },
  ],
  note: '方舟**只支持取消 queued（排队中）任务**；running 无法取消——节点会返回 result=not_cancellable 而不是报错。'
    + '对已结束任务（succeeded/failed/cancelled/expired）执行 DELETE 是删除任务记录，不影响已下载到本地的产物。'
    + '取消后的任务记录 24h 自动删除。',
}

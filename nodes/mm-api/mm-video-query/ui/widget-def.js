const WIDGET_SPEC = {
  icon: '🔎',
  title: 'MM 视频任务查询',
  fields: [
    { key: 'task_id', label: '云端任务 ID（task_id）', kind: 'text', mono: true },
    { key: 'model', label: '提交时模型（决定查询端点）', kind: 'select', options: ['MiniMax-H3', 'MiniMax-Hailuo-2.3', 'MiniMax-Hailuo-02', 'T2V-01', 'I2V-01', 'I2V-01-live'], default: 'MiniMax-H3', advanced: true },
    { key: 'auto_download', label: '完成后自动下载', kind: 'check', default: 'true' },
    { key: 'wait_finish', label: '阻塞等待终态（否则只查一次）', kind: 'check', default: 'false' },
    { key: 'poll_interval', label: '轮询间隔秒', kind: 'text', default: '10', advanced: true },
    { key: 'region', label: 'API 区域', kind: 'select', options: ['cn', 'global', 'auto'], default: 'cn', advanced: true },
    { key: 'api_key', label: 'API key（留空回退 env）', kind: 'text', mono: true, advanced: true },
    { key: 'filename_prefix', label: '文件名前缀', kind: 'text', mono: true, default: 'mm-video', advanced: true },
    { key: 'output_dir', label: '落盘目录', kind: 'text', mono: true, default: '~/flowx-output', advanced: true },
  ],
  mediaVideoOutput: 'file_path',
  note: '状态 lifecycle：queued → running → succeeded/failed/cancelled/expired（v2）。轮询纪律 ≥10s。',
}

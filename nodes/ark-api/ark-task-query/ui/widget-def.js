const WIDGET_SPEC = {
  icon: '📥',
  title: '方舟任务查询/取回',
  fields: [
    { key: 'task_id', label: '任务 ID（cgt-...）', kind: 'text', mono: true, placeholder: '来自 seedance-video-generate 或 .ark_tasks.jsonl' },
    { key: 'wait_finish', label: '等待完成', kind: 'select', default: 'true', options: ['true', 'false'] },
    { key: 'auto_download', label: '成功后下载产物', kind: 'select', default: 'true', options: ['true', 'false'] },
    { key: 'poll_interval', label: '轮询间隔（秒，≥10）', kind: 'text', mono: true, default: '10', advanced: true },
    { key: 'timeout', label: '等待超时（秒）', kind: 'text', mono: true, default: '1800', advanced: true },
    { key: 'base_url', label: 'API 基地址', kind: 'text', mono: true, advanced: true },
    { key: 'api_key', label: 'API key（留空回退 env）', kind: 'text', mono: true, advanced: true },
    { key: 'filename_prefix', label: '文件名前缀', kind: 'text', mono: true, default: 'ark-task', advanced: true },
    { key: 'output_dir', label: '落盘目录', kind: 'text', mono: true, default: '~/flowx-output', advanced: true },
  ],
  mediaVideoOutput: 'file_path',
  note: '取回被终止/超时/下载失败的任务，或配合 submit_only 异步取货。任务 ID 7 天有效（Draft 14 天）；'
    + '视频 URL 24h 有效、2.5/2.6 下载上限 100 次 → 查到 succeeded 请尽快下载。'
    + '自适应取 content.video_url / audio_url / last_frame_url。',
}

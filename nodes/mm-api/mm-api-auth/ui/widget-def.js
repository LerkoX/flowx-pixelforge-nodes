const WIDGET_SPEC = {
  icon: '🔑',
  title: 'MM 云端凭证与执行设置',
  fields: [
    { key: 'api_key', label: 'API key（留空回退 env MINIMAX_API_KEY）', kind: 'text', mono: true },
    { key: 'region', label: '区域（region）', kind: 'select', options: ['cn', 'global', 'auto'], default: 'cn' },
    { key: 'model', label: '模型（model）', kind: 'select', options: ['MiniMax-H3', 'MiniMax-Hailuo-2.3', 'MiniMax-Hailuo-02', 'T2V-01', 'T2V-01-Director', 'I2V-01', 'I2V-01-live'], default: 'MiniMax-H3' },
    { key: 'wait_mode', label: '执行方式（wait_mode）', kind: 'select', options: ['submit_wait', 'submit_only'], default: 'submit_wait' },
    { key: 'poll_interval', label: '轮询间隔秒（≥10）', kind: 'text', default: 10, advanced: true },
    { key: 'filename_prefix', label: '文件名前缀', kind: 'text', mono: true, default: 'mm-video', advanced: true },
    { key: 'output_dir', label: '落盘目录', kind: 'text', mono: true, default: '~/flowx-output', advanced: true },
  ],
  note: '输出各字段绑到 mm-video-generate；model 另可绑到 mm-video-size / mm-video-prompt。key 与 region 必须匹配（国内 key → cn）。',
}

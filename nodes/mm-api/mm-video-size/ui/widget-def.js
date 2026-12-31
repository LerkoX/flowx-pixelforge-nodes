const WIDGET_SPEC = {
  icon: '📐',
  title: 'MM 视频规格',
  fields: [
    { key: 'model', label: '模型（model，可绑 mm-api-auth.model）', kind: 'select', options: ['MiniMax-H3', 'MiniMax-Hailuo-2.3', 'MiniMax-Hailuo-02', 'T2V-01', 'T2V-01-Director', 'I2V-01', 'I2V-01-live'], default: 'MiniMax-H3' },
    { key: 'resolution', label: '分辨率（resolution）', kind: 'select', options: ['768P', '2K', '1080P'], default: '768P' },
    { key: 'ratio', label: '画面比例（ratio，仅 H3）', kind: 'select', options: ['16:9', '9:16', '4:3', '3:4', '1:1', '21:9', 'adaptive'], default: '16:9' },
    { key: 'duration', label: '时长秒（duration，H3: 4~15）', kind: 'slider', min: 4, max: 15, step: 1, default: 5 },
  ],
  note: '输出 resolution/ratio/duration 绑到 mm-video-generate。H3：768P|2K + 4~15s；Hailuo-02：768P|1080P + 6|10s；T2V-01 系固定 5s。adaptive 仅帧/参考模式可用。',
}

const WIDGET_SPEC = {
  icon: '📐',
  title: 'MAGI-2 视频规格',
  fields: [
    { key: 'resolution', label: '分辨率档 resolution', kind: 'select', options: ['352p', '540p', '720p'], default: '540p' },
    { key: 'aspect_ratio', label: '画幅 aspect_ratio', kind: 'select', options: ['16:9', '9:16', '4:3', '3:4', '1:1', '21:9'], default: '16:9' },
    { key: 'width', label: '显式宽 width（0=按预设，16 倍数）', kind: 'text', default: 0 },
    { key: 'height', label: '显式高 height（0=按预设，16 倍数）', kind: 'text', default: 0 },
    { key: 'fps', label: '帧率 fps', kind: 'select', options: ['12.5', '25'], default: '12.5' },
    { key: 'seconds', label: '时长 seconds', kind: 'slider', min: 0.5, max: 10, step: 0.5, default: 5 },
  ],
  note: '输出 width/height/fps/seconds 绑到 magi2-gen；352p=640×352 / 540p=896×512 / 720p=1280×720（16:9）',
}

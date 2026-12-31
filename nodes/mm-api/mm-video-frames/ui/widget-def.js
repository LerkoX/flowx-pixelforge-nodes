const WIDGET_SPEC = {
  icon: '🎞️',
  title: 'MM 视频首尾帧',
  fields: [
    { key: 'first_frame', label: '首帧图（first_frame）', kind: 'file', accept: '.jpg,.jpeg,.png,.webp' },
    { key: 'last_frame', label: '尾帧图（last_frame）', kind: 'file', accept: '.jpg,.jpeg,.png,.webp' },
  ],
  mediaImageParam: 'first_frame',
  mediaImageOutput: 'first_frame',
  note: '首尾帧模式与参考媒体模式（mm-video-refs）互斥，不要同时接 mm-video-generate。',
}

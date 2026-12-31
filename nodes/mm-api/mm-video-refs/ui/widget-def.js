const WIDGET_SPEC = {
  icon: '🎛️',
  title: 'MM 视频参考媒体',
  fields: [
    { key: 'image_1', label: '参考图 1（Picture 1，接 mm-image-load.path）', kind: 'text', mono: true },
    { key: 'image_2', label: '参考图 2（Picture 2）', kind: 'text', mono: true },
    { key: 'image_3', label: '参考图 3（Picture 3）', kind: 'text', mono: true },
    { key: 'image_4', label: '参考图 4（Picture 4）', kind: 'text', mono: true },
    { key: 'image_5', label: '参考图 5（Picture 5）', kind: 'text', mono: true },
    { key: 'image_6', label: '参考图 6（Picture 6）', kind: 'text', mono: true },
    { key: 'image_7', label: '参考图 7（Picture 7）', kind: 'text', mono: true },
    { key: 'image_8', label: '参考图 8（Picture 8）', kind: 'text', mono: true },
    { key: 'image_9', label: '参考图 9（Picture 9）', kind: 'text', mono: true },
    { key: 'videos', label: '参考视频（≤3，各 2~15.08s，≤50MiB）', kind: 'files', accept: '.mp4,.mov' },
    { key: 'audios', label: '参考音频（≤3，须搭配图/视频）', kind: 'files', accept: '.mp3,.wav' },
  ],
  note: '图片逐张接 mm-image-load.path（每张画布可见）；参考编号顺序 = Picture N 顺序，prompt 里用 <Picture N> 点名。与 mm-video-frames 互斥。',
}

const WIDGET_SPEC = {
  icon: '🖼️',
  title: 'MM 图片加载（云端素材）',
  fields: [
    { key: 'image_path', label: '图片（image_path，jpg/png/webp ≤30MiB）', kind: 'file', accept: '.jpg,.jpeg,.png,.webp' },
  ],
  mediaImageParam: 'image_path',
  mediaImageOutput: 'path',
  note: '纯本地预检，不调 API。校验：格式 / ≤30MiB / 边长 256~5760 / 宽高比 0.4~2.5。输出 path 绑到 mm-video-refs.image_N 或 mm-video-frames.first_frame|last_frame。',
}

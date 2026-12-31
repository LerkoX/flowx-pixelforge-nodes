const WIDGET_SPEC = {
  icon: '🎬',
  title: 'MM 视频生成（MiniMax 云端）',
  fields: [
    { key: 'prompt', label: '提示词（接 mm-video-prompt.prompt）', kind: 'text', mono: true },
    { key: 'first_frame', label: '首帧（接 mm-video-frames.first_frame）', kind: 'text', mono: true },
    { key: 'last_frame', label: '尾帧（接 mm-video-frames.last_frame）', kind: 'text', mono: true },
    { key: 'ref_images', label: '参考图（接 mm-video-refs.ref_images）', kind: 'text', mono: true },
    { key: 'ref_videos', label: '参考视频（接 mm-video-refs.ref_videos）', kind: 'text', mono: true },
    { key: 'ref_audio', label: '参考音频（接 mm-video-refs.ref_audio）', kind: 'text', mono: true },
  ],
  mediaVideoOutput: 'file_path',
  note: '1.1.0 只做「提交 + 轮询 + 落盘」：prompt / 规格 / 参考媒体 / 凭证全部由上游编排节点绑定，本节点不再内置默认值（缺参数会点名该接哪个节点）。首尾帧与参考媒体互斥。',
}

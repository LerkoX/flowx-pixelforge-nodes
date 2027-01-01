const WIDGET_SPEC = {
  icon: '🎬',
  title: 'Seedance 视频生成（火山方舟）',
  fields: [
    {"key": "first_frame", "label": "首帧（接 seedance-refs.first_frame）", "kind": "text", "mono": true},
    {"key": "last_frame", "label": "尾帧（接 seedance-refs.last_frame）", "kind": "text", "mono": true},
    {"key": "ref_images", "label": "参考图（接 seedance-refs.ref_images）", "kind": "text", "mono": true},
    {"key": "ref_videos", "label": "参考视频（接 seedance-refs.ref_videos）", "kind": "text", "mono": true},
    {"key": "ref_audio", "label": "参考音频（接 seedance-refs.ref_audio）", "kind": "text", "mono": true},
  ],
  mediaVideoOutput: 'file_path',
  note: "1.1.0 只做提交+轮询+落盘：prompt / 规格 / 参考 / 凭证 / 高级参数全部由上游编排节点绑定，核心参数无默认值。",
}

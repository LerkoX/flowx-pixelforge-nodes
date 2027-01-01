const WIDGET_SPEC = {
  icon: '🎞️',
  title: 'tela 长视频/续接',
  fields: [
    {"key": "window_frames", "label": "时间窗长度（window_frames，0=单趟）", "kind": "text", "default": "0"},
    {"key": "window_overlap", "label": "窗口重叠帧（window_overlap）", "kind": "text", "default": "0"},
    {"key": "window_blend", "label": "接缝混合（window_blend）", "kind": "select", "options": ["(默认)", "auto", "average", "pin"], "default": "(默认)"},
    {"key": "extend_video", "label": "续接源视频（extend_video 对象 id）", "kind": "text", "mono": true},
    {"key": "extend_spec", "label": "续接修饰（extend_spec）", "kind": "text", "mono": true},
    {"key": "dub_video", "label": "待配音视频（dub_video 对象 id）", "kind": "text", "mono": true},
  ],
  note: "窗口 / 续接 / 配音三者互斥（同时给会被云端拒绝）。窗口帧数须 17n+5。",
}

const WIDGET_SPEC = {
  icon: '🕺',
  title: 'Wan Animate2 姿态控制',
  fields: [
    {"key": "pose_strength", "label": "姿态强度（pose_strength）", "kind": "text", "default": "1.0"},
    {"key": "reference_image_strength", "label": "参考图强度（reference_image_strength）", "kind": "text", "default": "1.0"},
    {"key": "pose_start_percent", "label": "姿态窗口起点（pose_start_percent）", "kind": "text", "default": "0.0"},
    {"key": "pose_end_percent", "label": "姿态窗口终点（pose_end_percent）", "kind": "text", "default": "1.0"},
    {"key": "segment_frame_length", "label": "分段帧长（segment_frame_length）", "kind": "text", "default": "81"},
  ],
  note: "pose_start/end_percent 与 H3 inpaint 的 soft 调度同源——用采样进度窗口控制条件强度。",
}

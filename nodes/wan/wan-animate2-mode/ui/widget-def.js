const WIDGET_SPEC = {
  icon: '🎭',
  title: 'Wan Animate2 模式',
  fields: [
    {"key": "mode", "label": "模式（mode）", "kind": "select", "options": ["auto", "animate", "replace"], "default": "auto"},
    {"key": "face_from_ref", "label": "脸部取自参考图（face_from_ref）", "kind": "select", "options": ["1", "0"], "default": "1"},
  ],
  note: "replace 模式需要 background_video + mask_video（接在 wan-animate2 上）。",
}

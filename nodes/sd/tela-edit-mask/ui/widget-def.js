const WIDGET_SPEC = {
  icon: '🎭',
  title: 'tela 遮罩参数',
  fields: [
    {"key": "denoise", "label": "重绘强度（denoise，0~1）", "kind": "text", "default": "1.0"},
    {"key": "mask_invert", "label": "反转遮罩（mask_invert）", "kind": "select", "options": ["0", "1"], "default": "0"},
    {"key": "mask_grow", "label": "遮罩外扩（mask_grow，px）", "kind": "text", "default": "0"},
    {"key": "mask_feather", "label": "遮罩羽化（mask_feather，px）", "kind": "text", "default": "0"},
    {"key": "diff_diffusion", "label": "差异扩散（diff_diffusion）", "kind": "text", "default": "0"},
    {"key": "facefix", "label": "修脸（facefix）", "kind": "select", "options": ["0", "1"], "default": "0"},
  ],
  note: "遮罩媒体本身（mask_video / mask_image）接在 tela-edit 上；本节点只管遮罩处理参数。",
}

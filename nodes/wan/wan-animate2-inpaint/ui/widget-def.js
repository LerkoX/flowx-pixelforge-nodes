const WIDGET_SPEC = {
  icon: '🩹',
  title: 'Wan Animate2 遮罩/重绘',
  fields: [
    {"key": "inpaint_fill", "label": "填充方式（inpaint_fill）", "kind": "select", "options": ["black", "blur"], "default": "black"},
    {"key": "inpaint_erode", "label": "合成遮罩收缩（inpaint_erode，px）", "kind": "text", "default": "0"},
    {"key": "inpaint_expand", "label": "遮罩外扩（inpaint_expand，px）", "kind": "text", "default": "0"},
    {"key": "inpaint_telea_radius", "label": "telea 半径（inpaint_telea_radius）", "kind": "text", "default": "5", "advanced": true},
    {"key": "inpaint_ring_width", "label": "环宽（inpaint_ring_width）", "kind": "text", "default": "10", "advanced": true},
    {"key": "mask_invert", "label": "反转遮罩（mask_invert）", "kind": "select", "options": ["0", "1"], "default": "0"},
    {"key": "latent_inpaint", "label": "潜空间重绘（latent_inpaint）", "kind": "select", "options": ["0", "1"], "default": "0", "advanced": true},
    {"key": "inpaint_dim", "label": "压暗比例（inpaint_dim）", "kind": "text", "default": "0.38", "advanced": true},
    {"key": "dim_shrink", "label": "压暗收缩（dim_shrink，px）", "kind": "text", "default": "0", "advanced": true},
    {"key": "dim_feather", "label": "压暗羽化（dim_feather）", "kind": "text", "default": "5.0", "advanced": true},
  ],
  note: "黑边治理定版：inpaint_fill=black + 外扩 + 羽化；erode>6 会让 replace 失效。",
}

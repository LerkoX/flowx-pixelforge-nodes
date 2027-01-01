const WIDGET_SPEC = {
  icon: '🧬',
  title: 'Wan Animate2 输出合成',
  fields: [
    {"key": "composite", "label": "启用合成（composite）", "kind": "select", "options": ["0", "1"], "default": "0"},
    {"key": "composite_expand", "label": "软遮罩外扩（composite_expand，px）", "kind": "text", "default": "6"},
    {"key": "composite_feather", "label": "软遮罩羽化（composite_feather，px）", "kind": "text", "default": "20"},
    {"key": "composite_gain", "label": "合成增益（composite_gain）", "kind": "text", "default": "1.25", "advanced": true},
    {"key": "composite_dehaze", "label": "去雾（composite_dehaze）", "kind": "select", "options": ["0", "1"], "default": "0", "advanced": true},
    {"key": "composite_dehaze_strength", "label": "去雾强度（composite_dehaze_strength）", "kind": "text", "default": "0.95", "advanced": true},
    {"key": "composite_fill_black", "label": "填黑阈值（composite_fill_black）", "kind": "text", "default": "25.0", "advanced": true},
    {"key": "composite_edge_clean", "label": "边缘清理（composite_edge_clean）", "kind": "text", "default": "0", "advanced": true},
    {"key": "composite_unpremul", "label": "反预乘（composite_unpremul）", "kind": "text", "default": "0.0", "advanced": true},
  ],
  note: "合成必须用未抹除的原始背景（用抹黑版会把黑洞混进输出）。",
}

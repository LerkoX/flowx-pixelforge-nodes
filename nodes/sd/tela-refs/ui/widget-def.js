const WIDGET_SPEC = {
  icon: '🎯',
  title: 'tela 参考作用域',
  fields: [
    {"key": "ref_mp", "label": "参考图目标分辨率（ref_mp，mp）", "kind": "text", "default": "0.92"},
    {"key": "ref_size", "label": "参考图分辨率覆盖（ref_size）", "kind": "text", "placeholder": "空=用 ref_mp"},
    {"key": "ref_window", "label": "参考图窗口作用域（ref_window）", "kind": "text", "placeholder": "如 0,2"},
    {"key": "prompt_only", "label": "仅语义参考（prompt_only）", "kind": "select", "options": ["0", "1"], "default": "0"},
    {"key": "guide_size", "label": "引导视频分辨率（guide_size）", "kind": "text", "placeholder": "如 0.28mp"},
    {"key": "guide_window", "label": "引导视频窗口作用域（guide_window）", "kind": "text", "placeholder": "如 0,2"},
    {"key": "refmod", "label": "预编码 RefMod（refmod）", "kind": "text", "mono": true},
  ],
  note: "参考编号顺序 = <Picture N> 顺序。ref_window/guide_window 只在长视频分窗（tela-longvideo）时有意义。",
}

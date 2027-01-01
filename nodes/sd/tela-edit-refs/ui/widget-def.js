const WIDGET_SPEC = {
  icon: '🧩',
  title: 'tela 局部重绘参考',
  fields: [
    {"key": "refmod", "label": "预编码 RefMod（refmod）", "kind": "text", "mono": true},
    {"key": "ref_mp", "label": "参考图目标分辨率（ref_mp，mp）", "kind": "text", "default": "0.92"},
  ],
  note: "参考图媒体本身（ref_image）接在 tela-edit 上；本节点只管 RefMod 与参考分辨率。",
}

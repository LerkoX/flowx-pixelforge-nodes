const WIDGET_SPEC = {
  icon: '📐',
  title: 'tela 画面规格',
  fields: [
    {"key": "size", "label": "分辨率（size，WxH 或 Xmp）", "kind": "text"},
    {"key": "frames", "label": "帧数（frames，17n+5；0=自动）", "kind": "text", "default": "0"},
  ],
  note: "H3 帧数契约 17n+5：73/124/141/158/175/192/209/226/243/362…；124 帧≈5.17s、243≈10.1s、362≈15.1s。",
}

const WIDGET_SPEC = {
  "icon": "🧱",
  "title": "H3-Image Transformer 加载",
  "fields": [
    {
      "key": "transformer",
      "label": "Comfy 单文件名",
      "kind": "text",
      "mono": true,
      "advanced": true
    },
    {
      "key": "offload",
      "label": "offload（sequential/none）",
      "kind": "text",
      "mono": true,
      "advanced": false
    }
  ],
  "note": "H3-Image DiT 33.1B（int8_convrot ≈21GB 逐层 offload）"
}

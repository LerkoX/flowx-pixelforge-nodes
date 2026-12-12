const WIDGET_SPEC = {
  "icon": "📝",
  "title": "H3-Image 文本编码器加载",
  "fields": [
    {
      "key": "text_encoder",
      "label": "TE 单文件名",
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
  "note": "Qwen3-VL-32B 截断版（int8 ≈27GB，与 H3 视频同文件）"
}

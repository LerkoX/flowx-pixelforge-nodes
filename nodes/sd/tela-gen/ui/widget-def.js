const WIDGET_SPEC = {
  icon: '🎬',
  title: 'tela 生成（H3）',
  fields: [
    {"key": "image", "label": "image（对象 id）", "kind": "text", "mono": true},
    {"key": "image_refs", "label": "image_refs（对象 id）", "kind": "text", "mono": true},
    {"key": "guide", "label": "guide（对象 id）", "kind": "text", "mono": true},
    {"key": "audio", "label": "audio（对象 id）", "kind": "text", "mono": true},
  ],
  note: "1.1.0 只做提交+轮询+取结果：prompt/规格/采样/参考/长视频/控制/超分全部由上游编排节点绑定（tela-prompt / tela-size / tela-sampling / tela-refs / tela-longvideo / tela-control / tela-upscale），核心参数无默认值。",
}

const WIDGET_SPEC = {
  icon: '🎭',
  title: 'Wan Animate 2',
  fields: [
    {"key": "image", "label": "image（对象 id）", "kind": "text", "mono": true},
    {"key": "pose_video", "label": "pose_video（对象 id）", "kind": "text", "mono": true},
    {"key": "face_video", "label": "face_video（对象 id）", "kind": "text", "mono": true},
    {"key": "background_video", "label": "background_video（对象 id）", "kind": "text", "mono": true},
    {"key": "mask_video", "label": "mask_video（对象 id）", "kind": "text", "mono": true},
    {"key": "pullback_mask", "label": "pullback_mask（对象 id）", "kind": "text", "mono": true},
    {"key": "model", "label": "model（对象 id）", "kind": "text", "mono": true},
    {"key": "service_url", "label": "推理服务 service_url", "kind": "text", "mono": true, "advanced": true},
    {"key": "service_url_host", "label": "画布可达地址 service_url_host", "kind": "text", "mono": true, "advanced": true},
    {"key": "service_token", "label": "service_token（可空）", "kind": "text", "mono": true, "advanced": true},
  ],
  note: "1.1.0 只做提交+轮询+取结果：模式/提示词/姿态/遮罩/合成/采样/LoRA 全部由上游编排节点绑定，核心参数无默认值。",
}

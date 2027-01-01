const WIDGET_SPEC = {
  icon: '🕹️',
  title: 'tela 控制与引导',
  fields: [
    {"key": "control_video", "label": "控制视频（control_video 对象 id）", "kind": "text", "mono": true},
    {"key": "control_image", "label": "控制图片（control_image 对象 id）", "kind": "text", "mono": true},
    {"key": "controlnet", "label": "ControlNet 规格（controlnet）", "kind": "text", "mono": true},
    {"key": "guidance", "label": "可组合 guidance", "kind": "text", "mono": true},
    {"key": "slg", "label": "SLG 跳层引导（slg）", "kind": "text", "mono": true},
  ],
  note: "controlnet 必须搭配 control_video 或 control_image（二者互斥）。guidance 需 cfg>1.0 且不能与时间窗同用。",
}

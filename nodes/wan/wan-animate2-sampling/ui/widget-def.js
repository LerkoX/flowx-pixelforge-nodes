const WIDGET_SPEC = {
  icon: '🎲',
  title: 'Wan Animate2 采样',
  fields: [
    {"key": "width", "label": "宽（width，0=跟随骨架）", "kind": "text", "default": "0"},
    {"key": "height", "label": "高（height，0=跟随骨架）", "kind": "text", "default": "0"},
    {"key": "fps", "label": "帧率（fps，0=自动）", "kind": "text", "default": "0"},
    {"key": "steps", "label": "步数（steps）", "kind": "text", "default": "20"},
    {"key": "guidance_scale", "label": "CFG（guidance_scale）", "kind": "text", "default": "1.0"},
    {"key": "seed", "label": "种子（seed，-1=随机）", "kind": "text", "default": "-1"},
    {"key": "scheduler", "label": "调度器（scheduler）", "kind": "text", "mono": true, "advanced": true},
    {"key": "flow_shift", "label": "flow_shift", "kind": "text", "default": "3.0", "advanced": true},
    {"key": "fbc_threshold", "label": "fbc_threshold", "kind": "text", "default": "0.0", "advanced": true},
  ],
  note: "宽高 0 = 跟随骨架视频画幅（画幅与动作永远跟随源视频）。",
}

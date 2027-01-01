const WIDGET_SPEC = {
  icon: '🎲',
  title: 'tela 采样参数',
  fields: [
    {"key": "sampler", "label": "采样器（sampler）", "kind": "select", "options": ["lcm", "euler", "piflow"], "default": "lcm"},
    {"key": "steps", "label": "步数（steps，0=调度表默认）", "kind": "text", "default": "0"},
    {"key": "cfg", "label": "CFG（cfg，1.0=无 CFG）", "kind": "text", "default": "1.0"},
    {"key": "shift", "label": "流偏移（shift，V/A）", "kind": "text", "placeholder": "如 12/3"},
    {"key": "seed", "label": "随机种子（seed，-1=随机）", "kind": "text", "default": "-1"},
    {"key": "audio_mode", "label": "音频模式（audio_mode）", "kind": "select", "options": ["(跟随 guide)", "forced", "generate", "none"], "default": "(跟随 guide)"},
    {"key": "crf", "label": "H.264 CRF（0 无损~51）", "kind": "text", "default": "16"},
  ],
  note: "audio_mode=generate 且无音频参考时，tela 历史上有嘶声问题（0.5.21 已大幅改善）；要精确控制声音用 forced + 音频参考。",
}

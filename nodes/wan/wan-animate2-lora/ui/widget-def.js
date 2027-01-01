const WIDGET_SPEC = {
  icon: '🎨',
  title: 'Wan Animate2 LoRA',
  fields: [
    {"key": "lora", "label": "LoRA（lora，可逗号多挂）", "kind": "text", "mono": true},
    {"key": "relight_lora", "label": "打光 LoRA（relight_lora）", "kind": "text", "mono": true},
    {"key": "relight_scale", "label": "打光强度（relight_scale）", "kind": "text", "default": "1.0"},
  ],
  note: "Relighting LoRA 已实证有效（merge 480 项后肤色与环境灯光协调）。",
}

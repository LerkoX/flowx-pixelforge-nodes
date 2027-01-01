const WIDGET_SPEC = {
  icon: '🔍',
  title: 'tela 超分',
  fields: [
    {"key": "upscaler", "label": "链式像素超分（upscaler）", "kind": "text", "mono": true, "placeholder": "如 relayvsr:x2"},
    {"key": "latent_upscaler", "label": "Latent 空间提升（latent_upscaler）", "kind": "text", "mono": true},
  ],
  note: "两者互斥。latent_upscaler 的 split 模式需 steps=S1+S2（与 tela-sampling 的 steps 保持一致）。",
}

const WIDGET_SPEC = {
  icon: '✍️',
  title: 'tela 提示词',
  fields: [
    {"key": "prompt", "label": "正向提示词（prompt）", "kind": "textarea", "placeholder": "分镜/六段式结构靠换行保留…"},
    {"key": "prompt_neg", "label": "负向提示词（prompt_neg，仅 cfg>1 生效）", "kind": "textarea"},
  ],
  note: "输出 prompt / prompt_neg 绑到 tela-gen。tela 是无 CFG 蒸馏模型（cfg=1.0），负向提示词不生效。",
}

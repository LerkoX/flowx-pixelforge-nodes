const WIDGET_SPEC = {
  icon: '✍️',
  title: 'Wan Animate2 提示词',
  fields: [
    {"key": "prompt", "label": "正向提示词（prompt）", "kind": "textarea"},
    {"key": "negative_prompt", "label": "负向提示词（negative_prompt）", "kind": "textarea"},
    {"key": "prompt_embeds_path", "label": "预计算正向向量（prompt_embeds_path）", "kind": "text", "mono": true, "advanced": true},
    {"key": "negative_embeds_path", "label": "预计算负向向量（negative_embeds_path）", "kind": "text", "mono": true, "advanced": true},
  ],
  note: "Wan 有 CFG（guidance_scale>1 时负向生效）；H3 那套「无 CFG」写法不适用。",
}

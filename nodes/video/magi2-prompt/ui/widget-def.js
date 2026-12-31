const WIDGET_SPEC = {
  icon: '✍️',
  title: 'MAGI-2 提示词',
  fields: [
    { key: 'prompt', label: '提示词 prompt', kind: 'textarea', rows: 6 },
    { key: 'sound', label: '声音/配乐描述 sound（可选，追加为 Sound 段）', kind: 'textarea', rows: 3 },
  ],
  note: '输出 prompt 绑到 magi2-gen.prompt；R2V 用 ref_1/ref_2... 或 @Image1/@Video1/@Audio1 引用参考',
}

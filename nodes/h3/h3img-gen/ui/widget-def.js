const WIDGET_SPEC = {
  icon: '🖼️',
  title: 'H3-Image 生成',
  fields: [
    { key: 'prompt', label: '提示词（详细英文最佳；编辑用 <Picture N> 引用）', kind: 'textarea' },
    { key: 'width', label: '宽（32 倍数，0=自动）', kind: 'number' },
    { key: 'height', label: '高（32 倍数，0=自动）', kind: 'number' },
    { key: 'seed', label: '种子（-1=随机）', kind: 'number' },
    { key: 'image', label: '参考图（可选）', kind: 'text', mono: true, advanced: true },
    { key: 'images', label: '参考图 id JSON（可选）', kind: 'text', mono: true, advanced: true },
    { key: 'min_generation_area', label: '最小画布面积（0=默认 4MP）', kind: 'number', advanced: true },
  ],
  note: 'MiniMax-H3-Image：6 步 PDD 蒸馏 / 无 CFG / T2I + 最多 16 图编辑',
}

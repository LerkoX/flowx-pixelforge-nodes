const WIDGET_SPEC = {
  icon: '🧩',
  title: 'H3 提示词构造器',
  fields: [
    { key: 'scene', label: '场景配方', kind: 'select', options: [
      { value: 't2v', label: 't2v · 文生（全结构）' },
      { value: 'i2v', label: 'i2v · 首帧图生' },
      { value: 'flf2v', label: 'flf2v · 首尾帧过渡' },
      { value: 'ref2va', label: 'ref2va · 参考图换人（极简+身份锚）' },
      { value: 'inpaint', label: 'inpaint · 遮罩局部重绘' },
      { value: 'viggle', label: 'viggle · 驱动视频（一句话极简）' },
      { value: 'continuation', label: 'continuation · 多轮接力续接' }], default: 't2v' },
    { key: 'shot', label: '镜头语言（可空）', kind: 'text' },
    { key: 'subject', label: '主体与外观（材质+颜色锚）', kind: 'textarea', rows: 2 },
    { key: 'action', label: '动作节拍（≤3 个，逗号分隔）', kind: 'textarea', rows: 2 },
    { key: 'environment', label: '环境与光（可空）', kind: 'text' },
    { key: 'style', label: '风格词（可空）', kind: 'text' },
    { key: 'sound', label: '声音描述（可空）', kind: 'text' },
    { key: 'identity_anchor', label: '身份锚（仅 ref2va，如 red gown）', kind: 'text' },
    { key: 'picture_refs', label: '参考图个数（0=the picture 泛指）', kind: 'text', default: 0 },
    { key: 'custom', label: '自定义追加段（可空）', kind: 'textarea', rows: 2 },
  ],
  note: '输出 prompt 接 h3-text-encode / minimax-h3-gen。护栏警告见 warnings 输出（否定词/过曝材质/动作>3/中文）',
}

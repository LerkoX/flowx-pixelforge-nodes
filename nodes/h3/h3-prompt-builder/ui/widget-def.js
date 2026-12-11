const WIDGET_SPEC = {
  icon: '🧩',
  title: 'H3 提示词',
  fields: [
    { key: 'raw', label: '提示词（英文；语序：镜头 + 主体+身份锚 as in <Picture N> + 动作 + 环境 + 风格）', kind: 'textarea', rows: 8 },
  ],
  note: '护栏警告见 warnings 输出（否定词/过曝材质词/中文——H3 无 CFG，否定词会被当正向描述）',
}

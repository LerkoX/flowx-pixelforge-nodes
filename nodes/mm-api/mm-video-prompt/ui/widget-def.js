const WIDGET_SPEC = {
  icon: '✍️',
  title: 'MM 视频提示词',
  fields: [
    { key: 'prompt', label: '视频描述（prompt，H3 ≤7000 字符）', kind: 'textarea', placeholder: '分镜/六段式结构靠换行保留…' },
    { key: 'model', label: '模型（model，可绑 mm-api-auth.model）', kind: 'select', options: ['MiniMax-H3', 'MiniMax-Hailuo-2.3', 'MiniMax-Hailuo-02', 'T2V-01', 'T2V-01-Director', 'I2V-01', 'I2V-01-live'], default: 'MiniMax-H3' },
  ],
  note: '输出 prompt 绑到 mm-video-generate.prompt。参考媒体模式用 <Picture N>/<Video N>/<Audio N> 点名；H3 会自行生成音轨，建议写明环境音/配乐。',
}

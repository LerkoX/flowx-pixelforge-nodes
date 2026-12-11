const WIDGET_SPEC = {
  icon: '📤',
  title: 'MM 文件上传（MiniMax 云端）',
  fields: [
    { key: 'file_path', label: '本地文件', kind: 'file', accept: '*/*', noPreview: true },
    { key: 'purpose', label: '上传用途（purpose）', kind: 'text', mono: true, default: 'file_input', advanced: true },
    { key: 'region', label: 'API 区域', kind: 'select', options: ['cn', 'global', 'auto'], default: 'cn', advanced: true },
    { key: 'api_key', label: 'API key（留空回退 env）', kind: 'text', mono: true, advanced: true },
  ],
  note: '返回 file_id；在视频/图像参考媒体处填 mm_file://<file_id> 引用（超大文件免 base64）。',
}

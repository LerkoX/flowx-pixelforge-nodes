const WIDGET_SPEC = {
  icon: '📋',
  title: '方舟任务列表',
  fields: [
    { key: 'page_num', label: '页码（从 1 开始）', kind: 'text', mono: true, default: '1' },
    { key: 'page_size', label: '每页条数', kind: 'text', mono: true, default: '20' },
    { key: 'status', label: '状态过滤（留空不过滤）', kind: 'select', default: '(全部)', options: ['(全部)', 'queued', 'running', 'succeeded', 'failed', 'cancelled', 'expired'] },
    { key: 'model', label: '模型过滤（留空不过滤）', kind: 'text', mono: true, placeholder: 'doubao-seedance-2-6-261215' },
    { key: 'base_url', label: 'API 基地址', kind: 'text', mono: true, advanced: true },
    { key: 'api_key', label: 'API key（留空回退 env）', kind: 'text', mono: true, advanced: true },
  ],
  note: '找回丢失的 task_id（进程被强杀、忘了记录时）——与 <output_dir>/.ark_tasks.jsonl 互为兜底。'
    + '任务摘要在节点返回区（tasks JSON：id/model/status/created_at/duration/resolution/是否有 video_url/error）。',
}

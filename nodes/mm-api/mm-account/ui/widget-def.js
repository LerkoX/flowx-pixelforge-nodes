const WIDGET_SPEC = {
  icon: '💰',
  title: 'MM 账户查询（MiniMax 云端）',
  fields: [
    { key: 'region', label: 'API 区域', kind: 'select', options: ['cn', 'global', 'auto'], default: 'cn' },
    { key: 'api_key', label: 'API key（留空回退 env）', kind: 'text', mono: true, advanced: true },
  ],
  note: '余额/配额 JSON 在节点返回区查看。鉴权排查：1004=key 与区域不匹配。',
}

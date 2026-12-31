const WIDGET_SPEC = {
  icon: '🪪',
  title: '方舟账号自检（模型/开通状态）',
  fields: [
    { key: 'probe_models', label: '要探测开通状态的模型（逗号/换行分隔；留空=自动挑 seedance/seedream/seed-audio/seed3d）', kind: 'textarea', placeholder: '留空自动探测' },
    { key: 'base_url', label: 'API 基地址', kind: 'text', mono: true, advanced: true },
    { key: 'api_key', label: 'API key（留空回退 env）', kind: 'text', mono: true, advanced: true },
  ],
  note: 'key 能 GET /models 看到模型 **≠ 已开通**：未开通的模型调用时统一报 ModelNotOpen。'
    + '本节点逐模型发零成本探测请求（必然被参数校验拒绝，不创建任务、不计费）判断开通状态。'
    + '结果看返回区：opened / not_opened / notes。未开通请到方舟控制台「模型开通」开通（开通免费，按量计费）。',
}

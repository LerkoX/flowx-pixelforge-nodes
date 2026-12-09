const WIDGET_SPEC = {
  icon: '📐',
  title: 'H3 Latent 放大',
  fields: [
    { key: 'latent', label: '一采 latent（Sample.latent）', kind: 'text', mono: true },
    { key: 'target_width', label: '目标像素宽（0=按 scale；≤768）', kind: 'text', default: 0 },
    { key: 'target_height', label: '目标像素高（0=按 scale；≤1344）', kind: 'text', default: 0 },
    { key: 'scale', label: '放大倍率（target 为 0 时生效）', kind: 'slider', min: 1, max: 4, step: 0.1, default: 1.6 },
    { key: 'tier', label: '锐度档位（1 最忠实 ~ 6 最锐）', kind: 'slider', min: 1, max: 6, step: 1, default: 2 },
    { key: 'precision', label: '精度', kind: 'select', options: [{ value: 'fp16', label: 'fp16（推荐）' }, { value: 'bf16', label: 'bf16' }, { value: 'fp32', label: 'fp32' }], default: 'fp16', advanced: true },
    { key: 'chunk_frames', label: '时间分块帧数（省显存）', kind: 'text', default: 64, advanced: true },
    { key: 'force_unload', label: '推理后卸载模型', kind: 'select', options: [{ value: 1, label: '1 开' }, { value: 0, label: '0 关' }], default: 1, advanced: true },
    { key: 'model_name', label: '权重文件名（空=2d fp16）', kind: 'text', mono: true, advanced: true },
    { key: 'service_url', label: '推理服务 service_url', kind: 'text', mono: true, advanced: true },
    { key: 'service_token', label: 'service_token（可空）', kind: 'text', mono: true, advanced: true },
  ],
  note: '社区 H3 二采实践的 Latent Upscale 环节（LBH-123 2D v1）·输出接 minimax-h3-sample 的 inpaint_latent（latent 直连二采）',
}

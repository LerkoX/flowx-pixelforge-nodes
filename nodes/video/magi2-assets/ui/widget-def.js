const WIDGET_SPEC = {
  icon: '📦',
  title: 'MAGI-2 模型资产',
  fields: [
    { key: 'models_dir', label: '模型根目录 models_dir（空=/opt/magi2/models）', kind: 'text', mono: true, default: '' },
    { key: 'model', label: '扩散模型 model', kind: 'text', mono: true, default: 'qtip_2bit_sharded' },
    { key: 'text_encoder', label: '文本编码器 text_encoder', kind: 'text', mono: true, default: 'qwen3.5_27b_w4a8_int.safetensors' },
    { key: 'video_decoder', label: '视频解码器 video_decoder', kind: 'text', mono: true, default: 'turbo_vae' },
    { key: 'audio_decoder', label: '音频解码器 audio_decoder', kind: 'text', mono: true, default: 'ear_vae' },
    { key: 'vae', label: 'Wan2.2 VAE（I2V/R2V）', kind: 'text', mono: true, default: 'Wan2.2_VAE.pth' },
    { key: 'tokenizer', label: 'tokenizer 目录', kind: 'text', mono: true, default: 'Qwen3.5-27B' },
  ],
  note: '输出绑到 magi2-load 各路径参数；默认资产在 /opt/magi2/models（共享盘软链）',
}

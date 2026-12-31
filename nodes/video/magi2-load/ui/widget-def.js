const WIDGET_SPEC = {
  icon: '🧠',
  title: 'MAGI-2 加载（sidecar）',
  fields: [
    { key: 'service_url', label: '推理服务 service_url', kind: 'text', mono: true, advanced: true },
    { key: 'service_url_host', label: '画布可达地址 service_url_host', kind: 'text', mono: true, advanced: true },
    { key: 'model', label: '扩散模型 model（qtip_2bit_sharded）', kind: 'text', mono: true, default: 'qtip_2bit_sharded' },
    { key: 'text_encoder', label: '文本编码器 text_encoder', kind: 'text', mono: true, default: 'qwen3.5_27b_w4a8_int.safetensors' },
    { key: 'video_decoder', label: '视频解码器 video_decoder', kind: 'text', mono: true, default: 'turbo_vae' },
    { key: 'audio_decoder', label: '音频解码器 audio_decoder', kind: 'text', mono: true, default: 'ear_vae' },
    { key: 'vae', label: 'Wan2.2 VAE（I2V/R2V）', kind: 'text', mono: true, default: 'Wan2.2_VAE.pth' },
    { key: 'tokenizer', label: 'tokenizer 目录', kind: 'text', mono: true, default: 'Qwen3.5-27B' },
    { key: 'models_dir', label: 'models_dir（空=/opt/magi2/models）', kind: 'text', mono: true, advanced: true },
    { key: 'port', label: '端口 port', kind: 'text', mono: true, default: 8766 },
    { key: 'load_timeout', label: 'load_timeout（秒）', kind: 'text', default: 300 },
    { key: 'service_token', label: 'service_token（可空）', kind: 'text', mono: true, advanced: true },
  ],
  note: 'sidecar 独立 venv（/opt/magi2-venv）跑 MAGI-2-ComfyUI backend；load 后登记外部引擎 magi2@port',
}

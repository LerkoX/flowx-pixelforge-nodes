const WIDGET_SPEC = {
  icon: '⚙️',
  title: 'Seedance 高级参数',
  fields: [
    {"key": "model", "label": "模型（model，接 seedance-auth.model）", "kind": "select", "options": ["doubao-seedance-2-6-261215", "doubao-seedance-2-6-flash-261215", "doubao-seedance-2-5-260628", "doubao-seedance-2-5-flash-261115", "doubao-seedance-2-0-260128", "doubao-seedance-2-0-fast-260128", "doubao-seedance-2-0-mini-260615"], "default": "doubao-seedance-2-6-261215"},
    {"key": "draft", "label": "草稿模式（draft）", "kind": "select", "options": ["0", "1"], "default": "0"},
    {"key": "draft_task_id", "label": "草稿任务 ID（draft_task_id）", "kind": "text", "mono": true},
    {"key": "generate_audio", "label": "生成音轨（generate_audio）", "kind": "select", "options": ["-1", "0", "1"], "default": "-1"},
    {"key": "watermark", "label": "水印（watermark）", "kind": "select", "options": ["-1", "0", "1"], "default": "-1"},
    {"key": "return_last_frame", "label": "返回末帧（return_last_frame）", "kind": "select", "options": ["0", "1"], "default": "0"},
    {"key": "output_format", "label": "输出格式（output_format）", "kind": "select", "options": ["(不传)", "mp4", "mov"], "default": "(不传)"},
    {"key": "priority", "label": "优先级（priority）", "kind": "text", "advanced": true},
    {"key": "execution_expires_after", "label": "任务过期（execution_expires_after）", "kind": "text", "advanced": true},
    {"key": "callback_url", "label": "回调 URL（callback_url）", "kind": "text", "mono": true, "advanced": true},
    {"key": "safety_identifier", "label": "安全标识（safety_identifier）", "kind": "text", "mono": true, "advanced": true},
  ],
  note: "draft / return_last_frame / output_format 仅 2.5/2.6 新 API 支持（2.0/1.0 会被云端拒）。",
}

const WIDGET_SPEC = {
  icon: '🔑',
  title: 'Seedance 凭证与执行',
  fields: [
    {"key": "api_key", "label": "API key（留空回退 env ARK_API_KEY）", "kind": "text", "mono": true},
    {"key": "base_url", "label": "base_url（留空=默认）", "kind": "text", "mono": true, "advanced": true},
    {"key": "model", "label": "模型（model）", "kind": "select", "options": ["doubao-seedance-2-6-261215", "doubao-seedance-2-6-flash-261215", "doubao-seedance-2-5-260628", "doubao-seedance-2-5-flash-261115", "doubao-seedance-2-0-260128", "doubao-seedance-2-0-fast-260128", "doubao-seedance-2-0-mini-260615"], "default": "doubao-seedance-2-6-261215"},
    {"key": "wait_mode", "label": "执行方式（wait_mode）", "kind": "select", "options": ["submit_wait", "submit_only"], "default": "submit_wait"},
    {"key": "poll_interval", "label": "轮询间隔秒", "kind": "text", "default": "10", "advanced": true},
    {"key": "timeout", "label": "等待超时秒", "kind": "text", "default": "1800", "advanced": true},
    {"key": "cancel_on_abort", "label": "终止时取消排队任务", "kind": "select", "options": ["1", "0"], "default": "1", "advanced": true},
    {"key": "filename_prefix", "label": "文件名前缀", "kind": "text", "mono": true, "default": "seedance", "advanced": true},
    {"key": "output_dir", "label": "落盘目录", "kind": "text", "mono": true, "default": "~/flowx-output", "advanced": true},
  ],
  note: "model 另可绑到 seedance-size / seedance-refs（查能力表）。方舟只支持取消 queued 任务，running 无法取消。",
}

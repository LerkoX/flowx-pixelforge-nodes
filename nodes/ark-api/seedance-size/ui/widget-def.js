const WIDGET_SPEC = {
  icon: '📐',
  title: 'Seedance 画面规格',
  fields: [
    {"key": "model", "label": "模型（model，接 seedance-auth.model）", "kind": "select", "options": ["doubao-seedance-2-6-261215", "doubao-seedance-2-6-flash-261215", "doubao-seedance-2-5-260628", "doubao-seedance-2-5-flash-261115", "doubao-seedance-2-0-260128", "doubao-seedance-2-0-fast-260128", "doubao-seedance-2-0-mini-260615"], "default": "doubao-seedance-2-6-261215"},
    {"key": "ratio", "label": "画面比例（ratio）", "kind": "select", "options": ["16:9", "4:3", "1:1", "3:4", "9:16", "21:9", "adaptive"], "default": "16:9"},
    {"key": "duration", "label": "时长秒（duration，-1=智能）", "kind": "text", "default": "5"},
    {"key": "resolution", "label": "分辨率（resolution）", "kind": "select", "options": ["480p", "720p", "1080p", "4k"], "default": "720p"},
    {"key": "task_type", "label": "任务类型（task_type，2.5/2.6 专属）", "kind": "select", "options": ["(不传)", "auto", "reference", "edit", "extend"], "default": "(不传)"},
  ],
  note: "能力表按模型系列查（ark_api.SEEDANCE_SERIES）；接了参考媒体时建议 task_type=reference。",
}

const WIDGET_SPEC = {
  icon: '🎛️',
  title: 'Seedance 参考媒体',
  fields: [
    {"key": "model", "label": "模型（model，接 seedance-auth.model）", "kind": "select", "options": ["doubao-seedance-2-6-261215", "doubao-seedance-2-6-flash-261215", "doubao-seedance-2-5-260628", "doubao-seedance-2-5-flash-261115", "doubao-seedance-2-0-260128", "doubao-seedance-2-0-fast-260128", "doubao-seedance-2-0-mini-260615"], "default": "doubao-seedance-2-6-261215"},
    {"key": "first_frame", "label": "首帧（first_frame，本地路径/URL）", "kind": "file", "accept": ".jpg,.jpeg,.png,.webp"},
    {"key": "last_frame", "label": "尾帧（last_frame）", "kind": "file", "accept": ".jpg,.jpeg,.png,.webp"},
    {"key": "ref_images", "label": "参考图（ref_images，逗号/换行分隔）", "kind": "files", "accept": ".jpg,.jpeg,.png,.webp"},
    {"key": "ref_videos", "label": "参考视频（ref_videos）", "kind": "files", "accept": ".mp4,.mov"},
    {"key": "ref_audio", "label": "参考音频（ref_audio）", "kind": "files", "accept": ".mp3,.wav"},
  ],
  note: "首帧/尾帧与全模态参考互斥（云端硬约束）。数量上限随模型系列：2.6/2.5 图 30/视频 10/音频 10；2.0 系列 9/3/3；1.0 不支持参考。",
}

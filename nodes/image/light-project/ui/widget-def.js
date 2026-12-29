const WIDGET_SPEC = {
  icon: '🔦',
  title: '光斑投影（Gobo）',
  fields: [
    { key: 'service_url', label: '推理服务 service_url', kind: 'text', mono: true, advanced: true },
    { key: 'service_token', label: 'service_token（可空）', kind: 'text', mono: true, advanced: true },

    { key: 'image', label: '底图对象 ID（image，有上游时用）', kind: 'text', mono: true },
    { key: 'image_path', label: '本地底图（无上游时上传）', kind: 'file', accept: 'image/*', mono: true, placeholder: '~/flowx-input/xxx.png', noPreview: true },
    { key: 'region', label: '受光区对象 ID（region，有上游时用）', kind: 'text', mono: true },
    { key: 'region_path', label: '本地受光区蒙版 PNG', kind: 'file', accept: 'image/*', mono: true, noPreview: true },
    { key: 'pattern', label: '图案对象 ID（pattern，白=透光孔；可空）', kind: 'text', mono: true, advanced: true },

    { key: 'grid', label: '图案来源 grid', kind: 'select', options: ['none', 'grid'], default: 'grid' },
    { key: 'grid_period', label: '菱形网格周期（px，越小越密）', kind: 'slider', min: 10, max: 160, step: 2, default: 46 },
    { key: 'grid_gap', label: '菱形孔占空比（0~1）', kind: 'slider', min: 0.1, max: 0.9, step: 0.05, default: 0.45 },
    { key: 'grid_angle', label: '网格角度（45°=菱形）', kind: 'slider', min: 0, max: 90, step: 1, default: 45 },

    { key: 'color', label: '光色（HEX 或 warm/sunset/moon/fire/green/white）', kind: 'text', mono: true, default: 'warm' },
    { key: 'opacity', label: '光强 opacity（0~1）', kind: 'slider', min: 0, max: 1, step: 0.05, default: 0.6 },
    { key: 'blur', label: '柔边 blur（px）', kind: 'slider', min: 0, max: 30, step: 0.5, default: 2.5 },
    { key: 'mode', label: '混合 mode', kind: 'select', options: ['screen', 'add', 'softlight'], default: 'screen' },

    { key: 'angle', label: '图案旋转 angle（度）', kind: 'slider', min: -90, max: 90, step: 1, default: 0 },
    { key: 'scale', label: '图案密度 scale（>1 更密）', kind: 'slider', min: 0.2, max: 3, step: 0.1, default: 1 },
    { key: 'offset_x', label: '水平偏移 offset_x（px）', kind: 'slider', min: -400, max: 400, step: 5, default: 0 },
    { key: 'offset_y', label: '垂直偏移 offset_y（px）', kind: 'slider', min: -400, max: 400, step: 5, default: 0 },
    { key: 'perspective', label: '投影梯形 perspective（斜射感）', kind: 'slider', min: 0, max: 1, step: 0.05, default: 0.45 },
    { key: 'falloff', label: '径向衰减 falloff', kind: 'slider', min: 0, max: 1, step: 0.05, default: 0.5 },
    { key: 'region_blur', label: '受光区羽化 region_blur（px）', kind: 'slider', min: 0, max: 40, step: 1, default: 8 },
    { key: 'luminance_weight', label: '亮度加权 luminance_weight（去贴纸感）', kind: 'slider', min: 0, max: 1, step: 0.05, default: 0.5 },
    { key: 'invert_region', label: '受光区反相', kind: 'check', default: false },
  ],
  paint: { strokesKey: 'strokes_json', strokesRefKey: 'strokes_ref', imageInput: 'image', imagePathKey: 'image_path' },
  compareInput: 'image',
  note: '把「光源图案」按受光区投影到底图上（白=被照亮）。'
    + '① 底图：接上游 image，或上传本地图；'
    + '② 受光区：接上游 region / 上传蒙版 PNG，或直接点缩略图「✏️ 编辑蒙版」手绘圈出脸/手/桌面；'
    + '③ 图案：grid=grid 程序生成菱形网眼（斗笠网眼，45° 才是菱形），或上传 pattern 图。'
    + '光斑只落在被照亮的面上（luminance_weight 调高更贴合），前景遮挡物请在蒙版里挖掉。',
}

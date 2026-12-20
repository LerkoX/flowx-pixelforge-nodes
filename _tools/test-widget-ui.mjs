#!/usr/bin/env node
/**
 * test-widget-ui.mjs：画布侧节点 widget（ui/node-widget.js）交互回归。
 *
 * 覆盖的是「用 DOM stub + 假 XHR 在 node 里真跑一遍 bundle」的可测部分——
 * 按钮是否渲染、上传是否写回参数、弹层能不能关。这些都不是 python 门槛
 * （check-bundle.py）能看见的：产物字节完全合法、语法也没问题，但用户点下去
 * 关不掉弹窗。
 *
 * 已入网的回归点（每条都对应一次真实事故）：
 *   1. kind:'file' 上传控件：选文件 → POST /api/v1/media/upload → 返回路径写回参数
 *   2. 绑定态（{{ }}）/ 回放态（无 onParamsChange）不得出现可写上传入口
 *   3. 未声明 kind:'file' 的处理类节点不得出现任何上传入口（能力共享、展示声明制）
 *   4. 预览图放大弹层的三条关闭途径（✕ / 点遮罩空白 / Esc）——1.3.0 事故：
 *      fileControl 调 buildImageLightbox 漏传 onClose ⇒ 弹窗关不掉；且 Esc 监听
 *      原先挂在 mediaImageParam 分支里，load-image@1.3.0 正好去掉该声明 ⇒ Esc 也失效
 *   5. 落盘结果媒体区（mediaImageOutput/mediaVideoOutput）的弹层同源同修
 *
 * 节点清单是**扫出来的**（谁声明 kind:'file' / media*Output 就测谁），
 * 新增加载类节点自动纳入，不用改本文件。
 *
 * 用法：node nodes/_tools/test-widget-ui.mjs [节点目录名...]   （退出码 0=通过）
 */
import fs from 'fs'
import path from 'path'
import { fileURLToPath } from 'url'

const NODES = path.dirname(path.dirname(fileURLToPath(import.meta.url)))
const only = process.argv.slice(2)

// ---------- DOM / 浏览器 API stub ----------
// 够 widget-base 跑通渲染与事件：cssText 要拆成逐条声明（遮罩靠 style.position
// 判定）、append/remove 要真维护父子关系（弹层靠 overlay.remove() 关）。
// ctx2d：Proxy 兜底（未实现的方法一律 noop，绝不让 widget 抛异常），但 drawImage
// 要真记录参数——胶片条缩略图的 object-fit: cover 裁剪全靠它，「有没有硬拉伸」只有
// 比对源矩形/目标矩形的比例才能断出来。
const drawImageCalls = []
const ctx2d = new Proxy({}, {
  get: (t, k) => {
    if (k === 'canvas') return {}
    if (k === 'drawImage') return (...args) => { drawImageCalls.push(args) }
    return () => {}
  },
})
// 记录型真 2d context（8.2 段 canvas stub 用：既要数「画了几格」，也要看怎么画的）
const mkRecordingCtx = (onDraw) => ({
  drawImage(...args) { drawImageCalls.push(args); if (onDraw) onDraw(args) },
  clearRect() {},
})
// 容器实测尺寸 stub：默认 10×10（「测不到」的小尺寸，胶片条会走回退常量路径）；
// 8.2c 自适应断言把 defaultRect 改成真实容器宽度（如 320×34）。
let defaultRect = { width: 10, height: 10, left: 0, top: 0 }
const setDefaultRect = (r) => { defaultRect = r || { width: 10, height: 10, left: 0, top: 0 } }
function mkEl(tag) {
  return {
    tagName: tag, children: [], dataset: {}, _text: '', _h: {},
    style: new Proxy({}, {
      set: (t, k, v) => {
        if (k === 'cssText') {
          for (const d of String(v).split(';')) {
            const i = d.indexOf(':')
            if (i > 0) t[d.slice(0, i).trim()] = d.slice(i + 1).trim()
          }
        }
        t[k] = v
        return true
      },
      get: (t, k) => t[k] || '',
    }),
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    append(...n) { n.forEach((c) => { if (c && typeof c === 'object') c.parent = this }); this.children.push(...n) },
    appendChild(n) { if (n) n.parent = this; this.children.push(n); return n },
    insertBefore(n) { if (n) n.parent = this; this.children.push(n); return n },
    removeChild(c) { const i = this.children.indexOf(c); if (i >= 0) this.children.splice(i, 1) },
    remove() { if (this.parent) this.parent.removeChild(this) },
    addEventListener(ev, fn) { (this._h[ev] = this._h[ev] || []).push(fn) },
    removeEventListener(ev, fn) {
      const l = this._h[ev] || []; const i = l.indexOf(fn); if (i >= 0) l.splice(i, 1)
    },
    setAttribute() {}, getAttribute: () => null, removeAttribute() {},
    querySelector: () => null, querySelectorAll: () => [],
    getContext: () => ctx2d,
    getBoundingClientRect() {
      return this._rect || defaultRect
    },
    focus() {}, blur() {}, click() {}, setPointerCapture() {}, releasePointerCapture() {},
    play: () => Promise.resolve(), pause() {}, requestFullscreen: () => Promise.resolve(),
    get textContent() { return this._text }, set textContent(v) { this._text = v; this.children = [] },
    get innerHTML() { return '' }, set innerHTML(v) {},
  }
}
const docHandlers = {}
global.document = {
  createElement: mkEl, createTextNode: (t) => ({ textContent: t }),
  body: mkEl('body'), activeElement: null,
  addEventListener(ev, fn) { (docHandlers[ev] = docHandlers[ev] || []).push(fn) },
  removeEventListener(ev, fn) {
    const l = docHandlers[ev] || []; const i = l.indexOf(fn); if (i >= 0) l.splice(i, 1)
  },
  querySelector: () => null,
}
// window 监听记录（胶片条的 resize 重测靠它）
const winHandlers = {}
global.window = {
  addEventListener(ev, fn) { (winHandlers[ev] = winHandlers[ev] || []).push(fn) },
  removeEventListener(ev, fn) {
    const l = winHandlers[ev] || []; const i = l.indexOf(fn); if (i >= 0) l.splice(i, 1)
  },
  devicePixelRatio: 1,
}
const fireWin = (ev) => (winHandlers[ev] || []).slice().forEach((fn) => fn({ type: ev }))
global.Image = class { set src(v) {} }
global.URL = { createObjectURL: () => 'blob:x' }
global.fetch = async () => ({ ok: true, status: 200, json: async () => ({}), text: async () => '' })
let lastSentForm = null
let lastUploadUrl = ''
global.XMLHttpRequest = class {
  constructor() { this.upload = {}; this.status = 0 }
  open(_m, url) { this.url = url }
  setRequestHeader() {}
  send(fd) {
    lastSentForm = fd
    lastUploadUrl = String(this.url || '')
    // 按落点返回不同文件名：paint 笔画走 subdir=strokes，加载类节点上传图片
    const strokes = lastUploadUrl.includes('subdir=strokes')
    this.status = 200
    this.responseText = JSON.stringify({ code: 200, data: strokes
      ? { path: '~/flowx-input/uploads/strokes/T_x.json', name: 'T_x.json' }
      : { path: '~/flowx-input/uploads/T_x.png', name: 'T_x.png' } })
    this.onload && this.onload()
  }
}
global.FormData = class { constructor() { this.entries = [] } append(k, v) { this.entries.push([k, v]) } }

// ---------- 断言小工具 ----------
let fails = 0
const check = (label, cond) => { console.log((cond ? 'PASS ' : 'FAIL ') + label); if (!cond) fails++ }
const stubEvent = () => ({ stopPropagation() {}, preventDefault() {}, target: { closest: () => null } })
const fire = (el, ev, arg) => { if (el) (el._h[ev] || []).forEach((fn) => fn(arg === undefined ? stubEvent() : arg)) }
const esc = () => (docHandlers.keydown || []).forEach((fn) => fn({ key: 'Escape' }))
const overlays = () => document.body.children.filter((c) => String(c.style.position) === 'fixed')
function findAllByTag(el, tag, out = []) {
  if (el && el.tagName === tag) out.push(el)
  for (const c of (el && el.children) || []) findAllByTag(c, tag, out)
  return out
}
function findAllByData(el, key, val, out = []) {
  if (el && el.dataset && el.dataset[key] === val) out.push(el)
  for (const c of (el && el.children) || []) findAllByData(c, key, val, out)
  return out
}
function findByText(el, txt) {
  if (!el) return null
  if (el._text === txt) return el
  for (const c of el.children || []) { const r = findByText(c, txt); if (r) return r }
  return null
}

// ---------- 载入 bundle（去掉 export 语句后当普通脚本跑）----------
function bundle(node) {
  const file = path.join(NODES, dirOf[node] || node, 'ui', 'node-widget.js')
  const src = fs.readFileSync(file, 'utf8').replace(/^export default .*$/m, '')
  return { ...new Function(src + '\nreturn { createNodeWidget, WIDGET_SPEC };')(), file }
}
function mount(node, props) {
  const { createNodeWidget, WIDGET_SPEC } = bundle(node)
  const el = mkEl('div')
  createNodeWidget(WIDGET_SPEC)(el, {
    nodeId: 'T1', nodeRef: node, status: 'idle', inputs: [], outputs: {},
    params: {}, paramSources: {}, execution: null, preview: null,
    theme: 'dark', locale: 'zh', ...props,
  })
  return el
}

// ---------- 扫节点：谁声明什么，就测什么 ----------
const defs = {}
const dirOf = {}
// nodes/<分类>/<节点>/ 两层结构（2026-12 拆分）：按目录名索引，目录名全局唯一
for (const cat of fs.readdirSync(path.join(NODES, 'nodes'))) {
  for (const d of fs.readdirSync(path.join(NODES, 'nodes', cat))) {
    const wd = path.join(NODES, 'nodes', cat, d, 'ui', 'widget-def.js')
    if (fs.existsSync(wd)) { defs[d] = fs.readFileSync(wd, 'utf8'); dirOf[d] = path.join('nodes', cat, d) }
  }
}
// 字段块 = 一对不含嵌套对象的花括号；在其中找声明 kind:'file' 的那个块
const fileNodes = Object.keys(defs).filter((d) => /kind:\s*'file'/.test(defs[d]))
const fileKey = (d) => {
  for (const block of defs[d].match(/\{[^{}]*\}/g) || []) {
    if (/kind:\s*'file'/.test(block)) return (block.match(/key:\s*'([^']+)'/) || [])[1]
  }
  return undefined
}
// 节点的全部 kind:'file'/'files' 字段名（mm-video-generate 有 first_frame/last_frame
// 两个单文件 + ref_images/ref_videos/ref_audio 三个多文件上传字段；全部绑定后
// 「绑上游不出现上传入口」的断言才成立）
const allFileKeys = (d) => {
  const out = []
  for (const block of defs[d].match(/\{[^{}]*\}/g) || []) {
    if (/kind:\s*'files?'/.test(block)) {
      const k = (block.match(/key:\s*'([^']+)'/) || [])[1]
      if (k) out.push(k)
    }
  }
  return out
}
// 该节点的 kind:'file' 字段是否声明 noPreview（图已在别处展示，不再单独贴预览）
const fileFieldNoPreview = (d) => {
  for (const block of defs[d].match(/\{[^{}]*\}/g) || []) {
    if (/kind:\s*'file'/.test(block)) return /noPreview:\s*true/.test(block)
  }
  return false
}
const mediaNodes = Object.keys(defs)
  .map((d) => {
    const img = (defs[d].match(/mediaImageOutput:\s*'([^']+)'/) || [])[1]
    const vid = (defs[d].match(/mediaVideoOutput:\s*'([^']+)'/) || [])[1]
    return img ? [d, img, false] : vid ? [d, vid, true] : null
  })
  .filter(Boolean)
const plainNode = Object.keys(defs).find((d) => !/kind:\s*'files?'/.test(defs[d]))

const all = [...fileNodes, ...mediaNodes.map(([d]) => d), plainNode].filter(Boolean)
const targets = only.length ? all.filter((d) => only.includes(d)) : all
console.log(`节点：file=${fileNodes.join(',') || '-'} media=${mediaNodes.map((m) => m[0]).join(',') || '-'}`
  + ` plain=${plainNode || '-'}\n`)

// ---------- 1/2. kind:'file' 上传控件 ----------
for (const node of fileNodes.filter((d) => targets.includes(d))) {
  const key = fileKey(node)
  if (!key) { check(`${node}: widget-def 能解析出 file 字段名`, false); continue }

  // A. 空值时：上传入口在、选文件 → 上传 → 写回
  let written = null
  const el = mount(node, { params: { [key]: '' }, onParamsChange: (p) => { written = p } })
  const picker = findAllByTag(el, 'input').find((i) => i.type === 'file')
  check(`${node}: 渲染出 file input 且带 accept`, !!picker && !!picker.accept)
  check(`${node}: 有「📁 选择文件」按钮`, !!findByText(el, '📁 选择文件'))
  if (picker) {
    lastSentForm = null
    picker.files = [{ name: 'x.png', size: 2048 }]
    fire(picker, 'change')
    check(`${node}: 上传请求带上了文件`, !!lastSentForm && lastSentForm.entries[0][0] === 'file')
    check(`${node}: 上传成功把返回路径写回 ${key}`,
      !!written && written[key] === '~/flowx-input/uploads/T_x.png')
    check(`${node}: 上传后状态显示 ✅`, !!findByText(el, '✅ T_x.png'))
  }

  // B. 绑**上游节点输出**（paramSources.kind='node'）：只读来源标注，不出现上传入口
  //    节点若有多个 kind:'file' 字段（mm-video-generate 的首/尾帧）必须全部绑定，
  //    否则未绑定字段的上传入口仍渲染，误报。
  const bKeys = allFileKeys(node)
  const elW = mount(node, {
    params: Object.fromEntries(bKeys.map((k) => [k, '{{ SomeNode.file }}'])),
    paramSources: Object.fromEntries(bKeys.map((k) => [k, { kind: 'node', nodeId: 'SomeNode', nodeName: 'SomeNode', field: 'file' }])),
    onParamsChange: () => {},
  })
  check(`${node}: 绑上游节点输出时不出现上传入口（只读）`,
    !findByText(elW, '📁 选择文件') && !findAllByTag(elW, 'input').some((i) => i.type === 'file'))

  // B2. 绑**流水线参数**（paramSources.kind='workflow'）：仍要有上传入口 + 用参数当前值出预览
  //     （模板普遍写 image_path: "{{ Param.xxx }}"；一律只读会让用户没法换图 —— wf157 反馈）
  let writtenP = null
  const elP = mount(node, {
    params: { [key]: '{{ Param.src }}' },
    paramSources: { [key]: { kind: 'workflow', paramName: 'src', paramValue: '~/flowx-input/ecom/prod.png' } },
    onParamsChange: (pp) => { writtenP = pp },
  })
  const pickP = findAllByTag(elP, 'input').find((i) => i.type === 'file')
  check(`${node}: 绑流水线参数时仍有上传入口`, !!pickP && !!findByText(elP, '📁 选择文件'))
  check(`${node}: 绑流水线参数时提示参数名`,
    !!findByText(elP, '↳ 来自流水线参数 src（上传或直接填写将解除绑定，改为本节点直填路径）'))
  const prevP = findAllByTag(elP, 'img').find((i) => i.dataset.path)
  if (fileFieldNoPreview(node)) {
    // 声明 noPreview 的字段（如 mask-paint 的本地底图）：只留上传入口，不再单独贴图
    check(`${node}: noPreview 字段不出单独预览图`, !prevP)
  } else {
    check(`${node}: 绑流水线参数时按参数当前值出预览图`, !!prevP)
  }
  if (pickP) {
    lastSentForm = null
    pickP.files = [{ name: 'y.png', size: 1024 }]
    fire(pickP, 'change')
    check(`${node}: 绑流水线参数时上传可写回（解除绑定改为直填）`,
      !!writtenP && writtenP[key] === '~/flowx-input/uploads/T_x.png')
  }

  // C. 回放态（onParamsChange 缺省）：入口仍在但必须禁用
  const elR = mount(node, { params: { [key]: '~/flowx-input/a.png' } })
  const btnR = findByText(elR, '📁 选择文件')
  check(`${node}: 回放态上传按钮禁用（只读）`, !!btnR && btnR.disabled === true)
}

// ---------- 3. 未声明 kind:'file' 的节点不得出现上传入口 ----------
if (plainNode && targets.includes(plainNode)) {
  const elP = mount(plainNode, { params: {} })
  check(`${plainNode}（未声明 kind:'file'）无上传入口`,
    !findByText(elP, '📁 选择文件') && !findAllByTag(elP, 'input').some((i) => i.type === 'file'))
}

// ---------- 4. 弹层关闭：✕ / 点遮罩空白 / Esc ----------
function shot(node, prevFn, how) {
  const lb = prevFn()
  check(`${node}: ${how} 能打开放大弹窗`, !!lb)
  if (!lb) return
  if (how === '✕ 按钮') fire(findByText(lb, '✕'), 'click')
  else if (how === '点遮罩空白') fire(lb, 'click')
  else esc()
  check(`${node}: ${how} 能关闭放大弹窗（遮罩已移除）`, overlays().length === 0)
}
for (const node of fileNodes.filter((d) => targets.includes(d))) {
  const key = fileKey(node)
  const el = mount(node, { status: 'success', params: { [key]: '~/flowx-input/uploads/T_x.png' } })
  // 预览图 = 设了 dataset.path 的那个（预览帧 img 同 tag 但无 path）
  const prev = findAllByTag(el, 'img').find((i) => i.dataset.path)
  if (fileFieldNoPreview(node)) {
    // noPreview 字段：有路径也不贴预览图（图已在别处展示）
    check(`${node}: noPreview 字段有本地路径也不出预览图`, !prev)
  } else {
    check(`${node}: 参数有本地路径时渲染出预览图`, !!prev && prev.style.display === 'block')
  }
  if (!prev) continue
  const open = () => { document.body.children.length = 0; fire(prev, 'click'); return overlays()[0] }
  shot(node, open, '✕ 按钮')
  shot(node, open, '点遮罩空白')
  shot(node, open, 'Esc')
  open(); const twice = open()
  check(`${node}: 重复打开不叠加弹层`, !!twice && overlays().length === 1)
  fire(findByText(twice, '✕'), 'click')
  check(`${node}: 关闭后无残留遮罩`, overlays().length === 0)
}

// ---------- 5. 落盘结果媒体区（media*Output）同源同修 ----------
for (const [node, outKey, isVideo] of mediaNodes) {
  if (!targets.includes(node)) continue
  const el = mount(node, { status: 'success', outputs: { [outKey]: '~/flowx-output/out.png' } })
  const media = findAllByTag(el, isVideo ? 'video' : 'img').find((i) => i.dataset.path)
  check(`${node}: 结果媒体区渲染出文件`, !!media)
  if (!media) continue
  if (isVideo) {
    const exp = findByText(el, '⛶')
    document.body.children.length = 0
    fire(exp, 'click')
    check(`${node}: ⛶ 能打开视频弹层`, overlays().length === 1)
    fire(findByText(overlays()[0], '✕'), 'click')
    check(`${node}: ✕ 能关闭视频弹层`, overlays().length === 0)
  } else {
    document.body.children.length = 0
    fire(media, 'click')
    check(`${node}: 结果图能打开弹层`, overlays().length === 1)
    esc()
    check(`${node}: Esc 能关闭结果图弹层`, overlays().length === 0)
  }
}

// ---------- 6. 自定义 widget 通用回归（声明即被测）----------
// 扫：凡是 ui/widget-def.js 声明了 fields 的节点，都按声明逐项验控件与交互。
// 每个 kind 的期望 DOM：slider→input[type=range]、check→checkbox、select→select、
// curves→canvas、textarea→textarea、text→input[type=text]；compareInput→有对比图；
// replay→有「▶ 预览」按钮，且点击后把 outputs.__op_name **原样**付给节点级代理的
// /op（F1：版本化算子名，dev-plan §47.9 A7 —— 名字带版本，重放不会被后来注册的
// 同基名算子顶掉；这里用假名 x.y@v1 验"原样传递"这层契约，与真实版本号无关）。
// ⚠️ 解析失败的 bundle 必须**报 FAIL**，不能静默跳过：曾因为 widget-def 的 label
// 里嵌了未转义的单引号（'文本提示（多类用 ' . ' 分隔）'），产物语法非法——Studio 侧
// `import(bundleUrl)` 直接抛 SyntaxError，画布上该节点显示「UI 加载失败」，而这里
// 的 try/catch 把它过滤掉后整条门槛仍然全绿（流水线 135 事故）。
const fieldNodes = []
for (const d of Object.keys(defs)) {
  try { bundleSpec(d) } catch (e) {
    check(`${d}: ui/node-widget.js 可解析（base+widget-def 拼接产物语法合法）`, false)
    console.log(`      ${e.message}（跑 _tools/gen-widget-def.py 或修 widget-def.js 的引号）`)
    continue
  }
  fieldNodes.push(d)
}
if (!fieldNodes.length) check('至少有一个节点 widget 可解析', false)
function bundleSpec(node) {
  const file = path.join(NODES, dirOf[node] || node, 'ui', 'node-widget.js')
  const src = fs.readFileSync(file, 'utf8').replace(/^export default .*$/m, '')
  return new Function(src + '\nreturn { createNodeWidget, WIDGET_SPEC };')()
}
const KIND_DOM = {
  // 自定义滑杆（防误触阈值版）无原生 range：以 data-kind="slider" 探针计数
  slider: (el) => findAllByData(el, 'kind', 'slider').length,
  check: (el) => findAllByTag(el, 'input').filter((i) => i.type === 'checkbox').length,
  select: (el) => findAllByTag(el, 'select').length,
  curves: (el) => findAllByTag(el, 'canvas').length,
  textarea: (el) => findAllByTag(el, 'textarea').length,
  text: (el) => findAllByTag(el, 'input').filter((i) => i.type === 'text').length,
}
let mounted = 0
for (const node of fieldNodes) {
  if (only.length && !only.includes(node)) continue
  const spec = bundleSpec(node).WIDGET_SPEC
  const fields = spec.fields || []
  let el = null
  try { el = mount(node, { outputs: { __op_name: 'x.y@v1', __inputs_resolved: '{"image":{"id":"OBJ"}}' }, execution: { id: 624 } }) } catch (e) {
    check(`${node}: widget 能挂载（mount 不抛错）`, false)
    continue
  }
  mounted++
  check(`${node}: widget 能挂载（mount 不抛错）`, !!el)
  // 声明了几项，就至少渲染出对应的几个控件（advanced 项默认折叠时只要求不报错）
  for (const kind of Object.keys(KIND_DOM)) {
    const n = fields.filter((f) => f.kind === kind).length
    if (!n) continue
    const got = KIND_DOM[kind](el)
    check(`${node}: 声明 ${n} 个 kind:'${kind}' → 渲染 ${got}`, got >= n)
  }
  // 参数写回：拖第一个滑杆（pointerdown→move 过阈值→up），必须触发 onParamsChange
  const firstSlider = fields.find((f) => f.kind === 'slider')
  if (firstSlider) {
    let written = null
    const el2 = mount(node, { params: {}, onParamsChange: (p) => { written = p } })
    const ctls = findAllByData(el2, 'kind', 'slider')
    // advanced 字段渲染在折叠区（DOM 顺序与 fields 声明顺序不同），按 key 定位声明里的首个滑杆
    const ctl = ctls.find((c) => c.dataset.key === firstSlider.key) || ctls[0]
    if (ctl) {
      const ev = (x) => ({ clientX: x, clientY: 0, pointerId: 1, pointerType: 'mouse',
                           preventDefault() {}, stopPropagation() {} })
      fire(ctl, 'pointerdown', ev(0))
      fire(ctl, 'pointermove', ev(9))  // 超过鼠标 3px 阈值 ⇒ 接管
      fire(ctl, 'pointerup', ev(9))
      check(`${node}: 滑杆拖拽写回参数（${firstSlider.key}）`, !!written && written[firstSlider.key] !== undefined)
    }
    // 防误触契约：未达阈值的点按（触屏）不得改值
    let written2 = null
    const el3 = mount(node, { params: {}, onParamsChange: (p) => { written2 = p } })
    const ctls3 = findAllByData(el3, 'kind', 'slider')
    const ctl3 = ctls3.find((c) => c.dataset.key === firstSlider.key) || ctls3[0]
    if (ctl3) {
      const tev = (x) => ({ clientX: x, clientY: 2, pointerId: 2, pointerType: 'touch',
                            preventDefault() {}, stopPropagation() {} })
      fire(ctl3, 'pointerdown', tev(0))
      fire(ctl3, 'pointerup', tev(2))
      check(`${node}: 滑杆触屏点按不跳值（防误触）`, written2 === null)
    }
  }
  // ▶预览重放（replay 声明）：按钮在 + 请求体原样带 __op_name + 走节点级代理 /op
  if (spec.replay && spec.replay.length) {
    const btn = findByText(el, '▶ 预览')
    check(`${node}: 声明 replay → 有「▶ 预览」按钮`, !!btn)
    if (btn) {
      let posted = null
      global.fetch = async (url, opt) => { posted = { url, body: JSON.parse(opt.body) }
        return { ok: true, status: 200, json: async () => ({ data: { outputs: { image: { id: 'NEW', type: 'IMAGE' } } } }) } }
      fire(btn, 'click')
      await new Promise((r) => setTimeout(r, 20))
      const dec = posted ? decodeURIComponent(String(posted.url)) : ''
      check(`${node}: 重放把 __op_name 原样打到 /op`, !!posted && posted.body.name === 'x.y@v1')
      check(`${node}: 重放走节点级代理（service-proxy&path=/op）`,
        dec.includes('service-proxy') && dec.includes('path=/op'))
      check(`${node}: 重放带解析后的上游输入`, !!posted && !!posted.body.inputs && !!posted.body.inputs.image)
      global.fetch = async () => ({ ok: true, status: 200, json: async () => ({}), text: async () => '' })
    }
  }
}
console.log(`自定义 widget 节点：${mounted}/${fieldNodes.length} 个完成通用回归\n`)

// ---------- 7. 蒙版手绘：笔画抽稀 + 外置存储（strokes_ref）----------
// 事故背景：手绘时 pointermove 每帧 push 一点，一笔可达数千点，一次 workflow 定义
// 100KB+（workflow 113 执行 641：6 笔 7476 点 / 104KB，还随每次执行再复制一份到快照）。
// 抽稀 + 外置后：参数里只留短路径。
const paintNodes = Object.keys(defs).filter((d) => /strokesRefKey/.test(defs[d]))
for (const node of paintNodes) {
  const refKey = (defs[node].match(/strokesRefKey:\s*'([^']+)'/) || [])[1]
  const jsonKey = (defs[node].match(/strokesKey:\s*'([^']+)'/) || [])[1]
  check(`${node}: widget-def 能解析出 strokesRefKey/strokesKey`, !!refKey && !!jsonKey)

  // A. 点密集折线 → RDP 抽稀后再存（保留首尾、去掉近似共线的点）
  const simplify = bundleSpec(node).createNodeWidget.simplifyStrokes
  check(`${node}: 暴露抽稀函数（测试出口）`, typeof simplify === 'function')
  if (typeof simplify === 'function') {
    const line = []
    for (let x = 0; x <= 500; x += 1) line.push([x, 0])          // 501 点共线
    const lineOut = simplify([{ type: 'brush', size: 40, points: line }])[0].points
    check(`${node}: 共线 501 点抽稀成 2 点（首尾）`, lineOut.length === 2)
    check(`${node}: 抽稀保留首尾坐标`,
      lineOut[0][0] === 0 && lineOut[0][1] === 0
      && lineOut[1][0] === 500 && lineOut[1][1] === 0)

    const spike = line.slice()
    spike[250] = [250, 12]                                       // 真拐点（远大于 ε=1.5）
    const spikeOut = simplify([{ type: 'brush', size: 40, points: spike }])[0].points
    check(`${node}: 保留真拐点且大幅降点（501 → ≤8）`,
      spikeOut.length <= 8 && spikeOut.some((p) => p[1] === 12))
    check(`${node}: 抽稀结果为整数坐标`,
      spikeOut.every((p) => Number.isInteger(p[0]) && Number.isInteger(p[1])))

    const dup = []
    for (let i = 0; i < 200; i++) dup.push([5, 5])
    check(`${node}: 完全重复的 200 点去重成 1 点`,
      simplify([{ type: 'erase', size: 20, points: dup }])[0].points.length === 1)

    const rect = simplify([{ type: 'rect', x: 1.4, y: 2.6, w: 10.2, h: -3.6 }])
    check(`${node}: rect 抽稀后仍为 rect 且取整`,
      rect.length === 1 && rect[0].type === 'rect' && rect[0].x === 1 && rect[0].h === -4)
    check(`${node}: 未知类型笔画原样保留`, simplify([{ type: 'polygon', points: [[1, 2]] }]).length === 1)
    check(`${node}: 空笔画数组不报错`, simplify([]).length === 0 && simplify(null).length === 0)
  }

  // B. 参数里是外置路径 → 异步读回文件并渲染（缩略图提示反映笔数）
  const payload = JSON.stringify({
    strokes: [{ type: 'brush', size: 40, points: [[10, 10], [20, 20]] }],
    image_size: [768, 1280],
  })
  let fetched = ''
  global.fetch = async (u) => {
    fetched = decodeURIComponent(String(u))
    return { ok: true, status: 200, text: async () => payload }
  }
  const elRef = mount(node, {
    params: { [refKey]: '~/flowx-input/uploads/strokes/x.json' },
    onParamsChange: () => {},
  })
  await new Promise((r) => setTimeout(r, 10))
  check(`${node}: 外置路径经 /media/file 读取`, fetched.includes('/api/v1/media/file?') && fetched.includes('x.json'))
  check(`${node}: 读回后提示“1 笔”`,
    findAllByTag(elRef, 'span').some((s) => /1 笔/.test(s._text)))
  check(`${node}: 读回后允许编辑`, findByText(elRef, '✏️ 编辑蒙版').disabled === false)

  // C. 外置笔画文件不存在（HTTP 404）→ 视为「尚无笔画」允许起手
  //    事故：流水线参数普遍指向一个还没人画过的 strokes_ref 路径（wf181 实测），
  //    把 404 当读取失败禁用编辑 ⇒ 用户第一次根本画不了
  global.fetch = async () => ({ ok: false, status: 404, text: async () => '' })
  const elNoFile = mount(node, {
    params: { [refKey]: '~/flowx-input/uploads/strokes/first-time.json' },
    onParamsChange: () => {},
  })
  await new Promise((r) => setTimeout(r, 10))
  check(`${node}: 404 不报读取失败`, !findAllByTag(elNoFile, 'span').some((s) => /读取失败/.test(s._text)))
  check(`${node}: 404 提示尚无笔画文件`, findAllByTag(elNoFile, 'span').some((s) => /尚无笔画文件/.test(s._text)))
  check(`${node}: 404 仍允许编辑（首次起手）`, findByText(elNoFile, '✏️ 编辑蒙版').disabled === false)

  // C2. 其他失败（网络/权限/5xx）→ 明确报错并禁用编辑（不得用空笔画覆盖用户内容）
  global.fetch = async () => ({ ok: false, status: 500, text: async () => '' })
  const elErr = mount(node, {
    params: { [refKey]: '~/flowx-input/uploads/strokes/gone.json' },
    onParamsChange: () => {},
  })
  await new Promise((r) => setTimeout(r, 10))
  check(`${node}: 读取失败提示 ❌`, findAllByTag(elErr, 'span').some((s) => /读取失败/.test(s._text)))
  check(`${node}: 读取失败时禁用编辑`, findByText(elErr, '✏️ 编辑蒙版').disabled === true)

  // C3. 参数绑**流水线参数**（模板主流写法 image_path/strokes_ref: "{{ Param.x }}"）：
  //     props.params 只有模板原文，真实值在 paramSources.paramValue ⇒ 必须解析，
  //     否则底图不加载、已保存笔画读不回来（wf181 事故：打开编辑器里没有底图）
  const pathKey = (defs[node].match(/imagePathKey:\s*'([^']+)'/) || [])[1]
  check(`${node}: widget-def 能解析出 imagePathKey`, !!pathKey)
  const boundProps = {
    params: { [pathKey]: '{{ Param.src }}', [refKey]: '{{ Param.strokes }}' },
    paramSources: {
      [pathKey]: { kind: 'workflow', paramName: 'src', paramValue: '~/flowx-input/model_832x1216.png' },
      [refKey]: { kind: 'workflow', paramName: 'strokes', paramValue: '~/flowx-input/uploads/strokes/sd-i2i.json' },
    },
    onParamsChange: () => {},
  }
  // 底图链③：拦 new Image() 看有没有真去请求 Studio 媒体端点
  const RealImage = global.Image
  const imgSrcs = []
  global.Image = class {
    constructor() { this._src = '' }
    set src(v) { this._src = String(v); imgSrcs.push(String(v)) }
    get src() { return this._src }
  }
  let boundFetched = ''
  global.fetch = async (u) => {
    boundFetched = decodeURIComponent(String(u))
    return { ok: true, status: 200, text: async () => payload }
  }
  const elBound = mount(node, boundProps)
  global.Image = RealImage
  await new Promise((r) => setTimeout(r, 10))
  check(`${node}: 绑流水线参数时底图按参数当前值加载（wf181 修复）`,
    imgSrcs.some((s) => s.includes('/api/v1/media/file?') && s.includes('model_832x1216.png')))
  check(`${node}: 绑流水线参数时笔画按参数当前值读回`,
    boundFetched.includes('/api/v1/media/file?') && boundFetched.includes('sd-i2i.json'))
  check(`${node}: 绑流水线参数时提示“1 笔”`,
    findAllByTag(elBound, 'span').some((s) => /1 笔/.test(s._text)))
  check(`${node}: 绑流水线参数时提示“保存后解除绑定”`,
    findAllByTag(elBound, 'div').some((d) => /保存后解除绑定/.test(d._text)))

  // E. 缩略图不得把底图压扁：画布宽高比 = 底图真实宽高比
  //    （事故：832×1216 的底图塞进 512×512 参照方框 ⇒ 竖向压扁，用户实测反馈）
  const RealImage2 = global.Image
  global.Image = class {
    constructor() {
      this._o = {}
      setTimeout(() => {
        this.naturalWidth = 832; this.naturalHeight = 1216
        if (this._o.onload) this._o.onload()
      }, 0)
    }
    set src(v) { this._src = v } get src() { return this._src }
    set onload(fn) { this._o.onload = fn } get onload() { return this._o.onload }
  }
  global.fetch = async () => ({ ok: true, status: 200, text: async () => payload })
  const elThumb = mount(node, {
    params: { [pathKey]: '~/flowx-input/model_832x1216.png' },
    onParamsChange: () => {},
  })
  await new Promise((r) => setTimeout(r, 30))
  global.Image = RealImage2
  const th = findAllByTag(elThumb, 'canvas')[0]
  check(`${node}: 缩略图画布按底图长宽比出（不压扁）`,
    !!th && !!th.width && Math.abs(th.height / th.width - 1216 / 832) < 0.02)
  check(`${node}: 缩略图画布长边不超 384（节点容器固定高）`,
    !!th && Math.max(th.width, th.height) <= 385)
  check(`${node}: 缩略图显示侧限高（CSS max-height）`,
    !!th && String(th.style['max-height']) === '260px')
  check(`${node}: 提示行按底图分辨率报尺寸`,
    findAllByTag(elThumb, 'span').some((s) => /底图 832×1216|832×1216/.test(s._text)))

  // D. 编辑器保存：画几笔 → ✔ 完成 → 抽稀后上传成 JSON，写回 ref 并清空内联
  let written = null
  const elSave = mount(node, { params: {}, onParamsChange: (p) => { written = p } })
  document.body.children.length = 0
  fire(findByText(elSave, '✏️ 编辑蒙版'), 'click')
  const overlay = overlays()[0]
  check(`${node}: 点「✏️ 编辑蒙版」打开全屏编辑器`, !!overlay)
  if (overlay) {
    const areaEl = findAllByTag(overlay, 'div').find((d) => d._h.pointerdown)
    const pev = (x, y) => ({
      pointerId: 1, clientX: x, clientY: y,
      preventDefault() {}, stopPropagation() {},
      target: { closest: () => null },
    })
    if (areaEl) {
      fire(areaEl, 'pointerdown', pev(10, 10))
      for (let x = 11; x <= 60; x += 1) fire(areaEl, 'pointermove', pev(x, 10))
      fire(areaEl, 'pointerup', pev(60, 10))
    }
    lastSentForm = null
    fire(findByText(overlay, '✔ 完成'), 'click')
    await new Promise((r) => setTimeout(r, 20))
    const up = lastSentForm && lastSentForm.entries[0]
    check(`${node}: 保存走 /media/upload?subdir=strokes`,
      !!lastUploadUrl && lastUploadUrl.includes('/api/v1/media/upload') && lastUploadUrl.includes('subdir=strokes'))
    check(`${node}: 上传体是 JSON 文件`, !!up && up[0] === 'file' && up[1] && String(up[1].type).includes('json'))
    if (up && up[1] && up[1].text) {
      const body = JSON.parse(await up[1].text())
      check(`${node}: 上传的笔画已抽稀（50 点共线 → ≤3 点）`,
        (body.strokes[0].points || []).length <= 3)
      check(`${node}: 上传体带 image_size`, Array.isArray(body.image_size) && body.image_size.length === 2)
    }
    check(`${node}: 写回外置路径 ${refKey}`, !!written && !!written[refKey])
    check(`${node}: 同时清空旧的内联 ${jsonKey}`, !!written && written[jsonKey] === '')
  }

  // D2. 原值是**流水线参数绑定**时保存：参数改为直填路径，且提示行明说已解绑
  //     （画布只有 onParamsChange 改节点参数，没有改 Param 的钩子；不明说会被当成
  //      “参数被改坏了”—— wf181 连带疑问）
  let writtenBound = null
  global.fetch = async () => ({ ok: true, status: 200, text: async () => payload })
  const elRebind = mount(node, {
    ...boundProps,
    onParamsChange: (p) => { writtenBound = p },
  })
  await new Promise((r) => setTimeout(r, 10))
  document.body.children.length = 0
  fire(findByText(elRebind, '✏️ 编辑蒙版'), 'click')
  const overlay2 = overlays()[0]
  check(`${node}: 绑流水线参数时编辑器能打开（不被只读短路）`, !!overlay2)
  if (overlay2) {
    fire(findByText(overlay2, '✔ 完成'), 'click')
    await new Promise((r) => setTimeout(r, 20))
    check(`${node}: 保存把绑定的 ${refKey} 改为直填路径`,
      !!writtenBound && String(writtenBound[refKey] || '').includes('T_x.json'))
    check(`${node}: 保存后提示已解除绑定`,
      findAllByTag(elRebind, 'div').some((d) => /已解除流水线参数绑定/.test(d._text)))
  }
  global.fetch = async () => ({ ok: true, status: 200, json: async () => ({}), text: async () => '' })
}
if (!paintNodes.length) console.log('! 未发现声明 strokesRefKey 的 paint 节点（跳过第 7 节）')

// ---------- 8. 视频胶片条（createVideoScrubber）与视频对比区（videoCompare）----------
// 背景：视频预览长期只有原生 <video>（看不到帧号、无法按帧定位），且后续
// video-compare 节点需要 A/B 叠加对比区。两条硬契约：
//   a) DOM stub 环境（无 requestVideoFrameCallback / 无真 canvas）里**绝不抛异常**，
//      必须静默退回原生 controls（降级路径可走）；
//   b) 声明 videoCompare 后必须真渲染出分割线与控制行（物化优先/代理降级两条链）。
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const RealCreate = global.document.createElement
function mountApi(node, spec, props) {
  const el = mkEl('div')
  const { createNodeWidget: create } = bundle(node)
  const api = create(spec)(el, {
    nodeId: 'T1', nodeRef: node, status: 'idle', inputs: [], outputs: {},
    params: {}, paramSources: {}, execution: null, preview: null,
    theme: 'dark', locale: 'zh', ...props,
  })
  return { el, api }
}

// 8.1 视频节点在 stub 环境下挂载/卸载不抛；节点内一律**轻预览**（无原生控件）
// 分层（2026-11-27 用户反馈「节点画布 UI 太复杂」）：节点内只有静音首帧，
// 胶片条/帧号/播放控制全部收进点击后的弹窗（buildVideoLightbox）。
const vidNodes = Object.keys(defs).filter((d) => /mediaVideoParam|mediaVideoOutput/.test(defs[d]))
check('至少有一个视频节点（mediaVideoParam/mediaVideoOutput）', vidNodes.length > 0)
for (const node of vidNodes) {
  const outKey = (defs[node].match(/mediaVideoOutput:\s*'([^']+)'/) || [])[1]
  const parKey = (defs[node].match(/mediaVideoParam:\s*'([^']+)'/) || [])[1]
  let mt = null
  try {
    mt = mountApi(node, bundleSpec(node).WIDGET_SPEC, {
      status: 'success',
      params: parKey ? { [parKey]: '~/flowx-input/clip.mp4' } : {},
      outputs: outKey ? { [outKey]: '~/flowx-output/clip.mp4' } : {},
      preview: { url: '/api/v1/media/file?path=~/flowx-output/clip.mp4', progress: 1 },
    })
  } catch (e) {
    check(`${node}: 视频节点 stub 环境 mount 不抛异常`, false)
    console.log('      ' + e.message)
    continue
  }
  check(`${node}: 视频节点 stub 环境 mount 不抛异常`, !!mt)
  const vids = findAllByTag(mt.el, 'video')
  check(`${node}: 渲染出视频元素（${vids.length} 个）`, vids.length > 0)
  // 只看**可见**的视频位（kind:'file' 的内嵌预览可能是 display:none 的占位元素，
  // 如 load-video 的 video_path 声明了 noPreview）
  const shown = vids.filter((v) => String((v.style || {}).display) !== 'none')
  check(`${node}: 至少有一个可见视频位`, shown.length > 0)
  // 节点内轻预览：无原生 controls、静音、preload=metadata（能显示首帧），保留 loop
  check(`${node}: 节点内视频无原生 controls（轻预览）`,
    shown.every((v) => v.controls !== true))
  check(`${node}: 节点内视频静音 + preload=metadata`,
    shown.every((v) => v.muted === true && v.preload === 'metadata'))
  check(`${node}: 节点内视频保留 loop`, shown.every((v) => v.loop === true))
  check(`${node}: 节点内不再渲染胶片条（无 canvas 缩略格）`, findAllByTag(mt.el, 'canvas').length === 0)
  let umErr = ''
  try { mt.api.unmount() } catch (e) { umErr = String(e) }
  check(`${node}: unmount 不抛异常（弹窗/轮询清理）`, umErr === '')
}

// 8.1b load-video：本地视频单播放器 + 执行后去重 + 绑定参数解析
if (defs['load-video']) {
  const lvSpec = bundleSpec('load-video').WIDGET_SPEC
  // 未执行：媒体区直接播本地文件（胶片条位置）
  const pre = mountApi('load-video', lvSpec, {
    status: 'idle', params: { video_path: '~/flowx-input/clip.mp4' },
  })
  const preSrc = findAllByTag(pre.el, 'video').filter((v) => String(v.src || '').length > 0)
  check('load-video: 未执行时本地视频在媒体区播放（单播放器）',
    preSrc.length === 1 && String(preSrc[0].src).includes('clip.mp4'))
  check('load-video: 媒体区视频挂了数据集路径（媒体区定位用）',
    String(preSrc[0].dataset.path) === '~/flowx-input/clip.mp4')
  check('load-video: 未执行时媒体区视频也是轻预览（无原生控件）',
    preSrc[0].controls !== true && preSrc[0].preload === 'metadata')
  // 执行完成后预览区已播服务端对象（同一份字节）⇒ 媒体区不再叠一个播放器
  const post = mountApi('load-video', lvSpec, {
    status: 'success',
    params: { video_path: '~/flowx-input/clip.mp4' },
    preview: { url: '/videos/OBJ1', progress: 1 },
  })
  const postSrc = findAllByTag(post.el, 'video').filter((v) => String(v.src || '').length > 0)
  check('load-video: 执行后同一视频不重复（预览区一个播放器）',
    postSrc.length === 1 && String(postSrc[0].src).includes('/videos/OBJ1'))
  check('load-video: 去重后仍显示本地路径说明',
    findAllByTag(post.el, 'div').some((d) => /flowx-input\/clip\.mp4/.test(d._text)))
  // 绑流水线参数（模板主流写法）→ 用 paramValue 出视频，不是占位提示
  const bound = mountApi('load-video', lvSpec, {
    status: 'idle',
    params: { video_path: '{{ Param.src }}' },
    paramSources: { video_path: { kind: 'workflow', paramName: 'src', paramValue: '~/flowx-input/from-param.mp4' } },
  })
  const boundSrc = findAllByTag(bound.el, 'video').filter((v) => String(v.src || '').length > 0)
  check('load-video: 绑流水线参数时按 paramValue 播视频',
    boundSrc.length === 1 && String(boundSrc[0].src).includes('from-param.mp4'))
  check('load-video: 绑流水线参数时不误报「由绑定提供」占位',
    !findAllByTag(bound.el, 'div').some((d) => /视频路径由绑定提供/.test(d._text)))
}

// 8.1c 弹窗=全功能播放器：节点内轻预览的另一半
//   · 点击媒体区视频 / ⛶ / 预览视频 ⇒ buildVideoLightbox（胶片条 + 帧号 + ▶/⏸/静音）
//   · stub 环境（无 requestVideoFrameCallback）scrubber 降级：弹窗不炸、交回原生 controls
//   · ✕ / Esc / 点遮罩三条关闭途径都要通（挂 scrubber 后不能漏关）
if (defs['load-video']) {
  const lvSpec = bundleSpec('load-video').WIDGET_SPEC
  const mt = mountApi('load-video', lvSpec, {
    status: 'idle', params: { video_path: '~/flowx-input/clip.mp4' },
  })
  const mediaV = findAllByTag(mt.el, 'video').find((v) => String(v.src || '').length > 0)
  document.body.children.length = 0
  fire(mediaV, 'click')
  const lb = overlays()[0]
  check('全功能弹窗: 点击媒体区视频能打开', !!lb)
  if (lb) {
    check('全功能弹窗: 保留 ✕ 与 ⛶ 全屏入口', !!findByText(lb, '✕') && !!findByText(lb, '⛶'))
    const lbVid = findAllByTag(lb, 'video')[0]
    check('全功能弹窗: stub 下 scrubber 降级为原生 controls（不炸）',
      !!lbVid && lbVid.controls === true)
    let cErr = ''
    try { fire(findByText(lb, '✕'), 'click') } catch (e) { cErr = String(e) }
    check('全功能弹窗: ✕ 关闭不抛异常且遮罩已移除', cErr === '' && overlays().length === 0)
    // ⛶ 弹窗按钮（与 ✕ 同排）不抛
    document.body.children.length = 0
    fire(mediaV, 'click')
    let fsErr = ''
    try { fire(findByText(overlays()[0], '⛶'), 'click') } catch (e) { fsErr = String(e) }
    check('全功能弹窗: ⛶ 全屏按钮不抛异常', fsErr === '')
    esc()
    check('全功能弹窗: Esc 关闭', overlays().length === 0)
  }

  // 预览区（prevVideo）完成态：轻预览 + 点击进弹窗；执行中保持现状（原生 controls）
  const pv = mountApi('load-video', lvSpec, {
    status: 'success', params: {}, preview: { url: '/videos/OBJ9', progress: 1 },
  })
  const prevV = findAllByTag(pv.el, 'video').find((v) => String(v.src || '').includes('/videos/OBJ9'))
  check('预览区: 完成态轻预览（无 controls / muted / preload=metadata / loop）',
    !!prevV && prevV.controls !== true && prevV.muted === true
    && prevV.preload === 'metadata' && prevV.loop === true)
  check('预览区: 完成态不再渲染胶片条（胶片条只在弹窗）',
    findAllByTag(pv.el, 'canvas').length === 0)
  document.body.children.length = 0
  fire(prevV, 'click')
  check('预览区: 点击预览视频打开全功能弹窗', overlays().length === 1)
  esc()
  check('预览区: Esc 关闭弹窗', overlays().length === 0)

  const run = mountApi('load-video', lvSpec, {
    status: 'running', params: {}, preview: { url: '/videos/OBJ9', progress: 0.4 },
  })
  const runV = findAllByTag(run.el, 'video').find((v) => String(v.src || '').includes('/videos/OBJ9'))
  check('预览区: 执行中保留原生 controls（过程帧行为保持现状）',
    !!runV && runV.controls === true)
  document.body.children.length = 0
  fire(runV, 'click')
  check('预览区: 执行中点击不弹窗（交给原生控件）', overlays().length === 0)
}

// 8.1d 弹窗内确实挂了胶片条（可抽帧环境的完整路径）
if (defs['load-video']) {
  const lvSpec = bundleSpec('load-video').WIDGET_SPEC
  const mt = mountApi('load-video', lvSpec, {
    status: 'idle', params: { video_path: '~/flowx-input/clip.mp4' },
  })
  const mediaV = findAllByTag(mt.el, 'video').find((v) => String(v.src || '').length > 0)
  // 与 8.2 同款假 video（src 赋值后派发 loadedmetadata，currentTime 赋值后派发 seeked）
  const RealCreate2 = global.document.createElement
  const patchVideo = (v) => {
    v.duration = 2.0
    v.videoWidth = 320
    v.videoHeight = 240
    v.readyState = 4
    v.muted = false
    v.paused = true
    let src = ''
    let t = 0
    Object.defineProperty(v, 'src', {
      configurable: true,
      get: () => src,
      set: (val) => { src = String(val); setTimeout(() => fire(v, 'loadedmetadata'), 0) },
    })
    Object.defineProperty(v, 'currentTime', {
      configurable: true,
      get: () => t,
      set: (val) => { t = Number(val) || 0; setTimeout(() => fire(v, 'seeked'), 0) },
    })
    Object.defineProperty(v, 'requestVideoFrameCallback', { configurable: true, writable: true, value: () => 1 })
    Object.defineProperty(v, 'cancelVideoFrameCallback', { configurable: true, writable: true, value: () => {} })
    return v
  }
  global.document.createElement = (tag) => {
    const e2 = RealCreate2(tag)
    if (tag === 'canvas') e2.getContext = () => ({ drawImage() {}, clearRect() {} })
    else if (tag === 'video') return patchVideo(e2)
    return e2
  }
  try {
    document.body.children.length = 0
    fire(mediaV, 'click')
    const lb = overlays()[0]
    await sleep(150)
    check('全功能弹窗: 可抽帧时挂上 16 格胶片条', !!lb && findAllByTag(lb, 'canvas').length === 16)
    check('全功能弹窗: 帧号「第 N 帧 / 总帧数 · t 秒」可见',
      !!lb && findAllByTag(lb, 'span').some((sp) => /^第 \d+ 帧 \/ \d+ 帧 · /.test(sp._text)))
    check('全功能弹窗: 有 ▶/⏸ 与静音控制行',
      !!lb && !!findByText(lb, '▶') && !!findByText(lb, '🔊'))
    check('全功能弹窗: 胶片条在时不再叠原生 controls',
      !!lb && findAllByTag(lb, 'video').every((v) => v.controls !== true))
    esc()
    check('全功能弹窗: 挂胶片条后 Esc 关闭并清理', overlays().length === 0)
  } finally {
    global.document.createElement = RealCreate2
  }
}

// 8.2 createVideoScrubber 直接测：降级入口 + 完整路径（假 video 真派发事件）
const mkScrub = bundleSpec('load-video').createNodeWidget.createVideoScrubber
check('暴露 createVideoScrubber 测试出口', typeof mkScrub === 'function')
if (typeof mkScrub === 'function') {
  const plain = RealCreate('video') // 无 requestVideoFrameCallback
  check('createVideoScrubber: 缺 requestVideoFrameCallback → null（降级）',
    mkScrub(plain, {}) === null)

  // 假视频：src 赋值后异步派发 loadedmetadata，currentTime 赋值后异步派发 seeked
  const makeFakeVideo = () => {
    const v = RealCreate('video')
    v.duration = 2.0
    v.videoWidth = 320
    v.videoHeight = 240
    v.readyState = 4
    v.muted = false
    v.paused = true
    let src = ''
    let t = 0
    Object.defineProperty(v, 'src', {
      configurable: true,
      get: () => src,
      set: (val) => { src = String(val); setTimeout(() => fire(v, 'loadedmetadata'), 0) },
    })
    Object.defineProperty(v, 'currentTime', {
      configurable: true,
      get: () => t,
      set: (val) => { t = Number(val) || 0; setTimeout(() => fire(v, 'seeked'), 0) },
    })
    Object.defineProperty(v, 'requestVideoFrameCallback', {
      configurable: true, writable: true, value: () => 1,
    })
    Object.defineProperty(v, 'cancelVideoFrameCallback', {
      configurable: true, writable: true, value: () => {},
    })
    return v
  }

  // canvas 绘制计数：按「canvas 实例」记（缓存层与呈现层都记，所以不能只数总数）；
  // 真正算「画上缩略图」的是胶片条里的 16 个 cell canvas。
  global.document.createElement = (tag) => {
    const el2 = RealCreate(tag)
    if (tag === 'canvas') {
      el2.getContext = () => mkRecordingCtx(() => { el2._draws = (el2._draws || 0) + 1 })
    } else if (tag === 'video') {
      const fv = makeFakeVideo()
      // 把 mkEl 上已有的内容挪到假 video 上（style/listener 等都要保留）
      fv.style = el2.style
      fv._h = el2._h
      fv.append = el2.append
      fv.addEventListener = el2.addEventListener
      fv.removeEventListener = el2.removeEventListener
      fv.removeAttribute = el2.removeAttribute
      fv.remove = el2.remove
      return fv
    }
    return el2
  }
  try {
    const fv = global.document.createElement('video')
    const seeks = []
    fv.src = '/videos/FAKE'
    const sc = mkScrub(fv, { fps: 25, onSeek: (t) => seeks.push(t) })
    check('createVideoScrubber: 支持的环境返回控制区', !!sc && !!sc.el)
    await sleep(150)
    check('createVideoScrubber: 16 格缩略图全部画上',
      findAllByTag(sc.el, 'canvas').filter((c) => c._draws > 0).length === 16)
    const labelEl = findAllByTag(sc.el, 'span').find((s) => /帧/.test(s._text))
    check('createVideoScrubber: 帧号「第 N 帧 / 总帧数 · t 秒」',
      !!labelEl && /^第 1 帧 \/ 50 帧 · 0\.00 秒$/.test(labelEl._text))
    check('createVideoScrubber: 控制行有 ▶ 与静音开关',
      !!findByText(sc.el, '▶') && !!findByText(sc.el, '🔊'))
    // 点胶片条中点 → seek 到一半（duration 2.0 → 1.0s）且 onSeek 回传
    const tape = findAllByTag(sc.el, 'div').find((d) => String(d.style.cursor) === 'ew-resize')
    check('createVideoScrubber: 有胶片条（可拖拽）', !!tape)
    if (tape) {
      // stub 里 getBoundingClientRect 固定 {width:10,left:0} ⇒ clientX=5 即 50%
      fire(tape, 'pointerdown', { clientX: 5, pointerId: 1, preventDefault() {}, stopPropagation() {} })
      await sleep(20)
      check('createVideoScrubber: 点按胶片条 seek 到对应时间',
        Math.abs(Number(fv.currentTime) - 1.0) < 0.02)
      check('createVideoScrubber: onSeek 回调收到秒值',
        seeks.length > 0 && Math.abs(seeks[seeks.length - 1] - 1.0) < 0.02)
      check('createVideoScrubber: 播放头随 seek 移动',
        String(findAllByTag(sc.el, 'div').find((d) => String(d.style.width) === '2px').style.left)
          .indexOf('50.00%') >= 0)
    }
    sc.destroy()
    check('createVideoScrubber: destroy 摘掉 DOM', !sc.el.parent)
  } finally {
    global.document.createElement = RealCreate
  }
}

// 8.2b 缩略图绘制 = object-fit: cover（等比 + 居中裁剪，不硬拉伸）
// 事故（批次①）：整帧硬塞进 64×36 格子，竖屏 480×832 被压扁。判据：drawImage 的
// **源矩形**宽高比必须 ≈ 格子宽高比（=64/36），且明显不同于源帧宽高比（证明真裁了源，
// 而不是把整帧拉进格子）；源矩形居中、整高（或整宽）保留；目标矩形铺满格子且单次绘制。
if (typeof mkScrub === 'function') {
  const CELL_W = 64
  const CELL_H = 36
  // 用给定帧尺寸跑一遍抽帧，收集 drawImage 参数。
  // 注意绘制分两层：呈现层（胶片条的 16 个 cell canvas，目标矩形 = 格子）与
  // 缓存层（每格一份原比例缩略图，目标矩形 = 缓存尺寸，resize 重绘用）。
  // 故按 canvas 实例分组，cover 断言只看**呈现层**。
  const runCover = async (srcW, srcH) => {
    const calls = []
    const restore = global.document.createElement
    global.document.createElement = (tag) => {
      if (tag === 'canvas') {
        const c = RealCreate('canvas')
        c.getContext = () => ({
          drawImage(...a) { calls.push({ canvas: c, args: a }) },
          clearRect() {},
          setTransform(...a) { c._tf = a },
        })
        return c
      }
      if (tag === 'video') {
        const v = RealCreate('video')
        v.duration = 2.0
        v.videoWidth = srcW
        v.videoHeight = srcH
        v.readyState = 4
        v.muted = false
        v.paused = true
        let s = ''
        let t = 0
        Object.defineProperty(v, 'src', {
          configurable: true,
          get: () => s,
          set: (val) => { s = String(val); setTimeout(() => fire(v, 'loadedmetadata'), 0) },
        })
        Object.defineProperty(v, 'currentTime', {
          configurable: true,
          get: () => t,
          set: (val) => { t = Number(val) || 0; setTimeout(() => fire(v, 'seeked'), 0) },
        })
        Object.defineProperty(v, 'requestVideoFrameCallback', { configurable: true, writable: true, value: () => 1 })
        Object.defineProperty(v, 'cancelVideoFrameCallback', { configurable: true, writable: true, value: () => {} })
        return v
      }
      return restore(tag)
    }
    const cellCalls = []
    const cacheCalls = []
    try {
      const fv = global.document.createElement('video')
      fv.src = '/videos/FAKE'
      const sc2 = mkScrub(fv, { fps: 25 })
      await sleep(250)
      if (sc2) {
        const cellSet = new Set(findAllByTag(sc2.el, 'canvas'))
        for (const c of calls) {
          if (cellSet.has(c.canvas)) cellCalls.push(c.args)
          else cacheCalls.push(c.args)
        }
        sc2.destroy()
      }
    } finally {
      global.document.createElement = restore
    }
    return { cellCalls, cacheCalls }
  }
  const checkCover = (label, srcW, srcH, calls) => {
    const cellRatio = CELL_W / CELL_H
    const srcRatio = srcW / srcH
    check(`${label}: 16 格各一次 drawImage（不新建临时 canvas 中转）`, calls.length === 16)
    check(`${label}: 全部用 9 参 drawImage（源矩形裁剪）`,
      calls.length > 0 && calls.every((a) => a.length === 9))
    if (!calls.length || calls.some((a) => a.length !== 9)) return
    const srcRectRatio = calls.map((a) => a[3] / a[4])
    check(`${label}: 源矩形宽高比 == 格子宽高比（cover 等比）`,
      srcRectRatio.every((r) => Math.abs(r - cellRatio) < 1e-6))
    check(`${label}: 源矩形宽高比 != 源帧宽高比（没有硬拉伸整帧）`,
      srcRectRatio.every((r) => Math.abs(r - srcRatio) > 0.05))
    check(`${label}: 目标矩形铺满格子 (0,0,${CELL_W},${CELL_H})`,
      calls.every((a) => a[5] === 0 && a[6] === 0 && a[7] === CELL_W && a[8] === CELL_H))
    check(`${label}: 裁切居中（两侧余量相等）`,
      calls.every((a) => Math.abs(a[1] * 2 + a[3] - srcW) < 1e-6)
      && calls.every((a) => Math.abs(a[2] * 2 + a[4] - srcH) < 1e-6))
    if (srcRatio > cellRatio) {
      check(`${label}: 源更宽 ⇒ 整高保留、只裁左右`,
        calls.every((a) => Math.abs(a[4] - srcH) < 1e-6 && Math.abs(a[3] - srcH * cellRatio) < 1e-6))
    } else {
      check(`${label}: 源更高 ⇒ 整宽保留、只裁上下`,
        calls.every((a) => Math.abs(a[3] - srcW) < 1e-6 && Math.abs(a[4] - srcW / cellRatio) < 1e-6))
    }
  }
  // 竖屏（480×832，用户报的变形场景）与横屏（1920×800 非 16:9）各一套
  for (const [label, w, h] of [['胶片条 cover·竖屏 480×832', 480, 832], ['胶片条 cover·横屏 1920×800', 1920, 800]]) {
    const r = await runCover(w, h)
    checkCover(label, w, h, r.cellCalls)
    // 缓存层：每格一份**原比例**缩略图（源矩形 = 整帧），供容器宽度变化时重绘（不重新抽帧）
    check(`${label}: 每格缓存一份原比例缩略图（resize 重绘源）`,
      r.cacheCalls.length === 16
      && r.cacheCalls.every((a) => a.length === 9 && a[1] === 0 && a[2] === 0 && a[3] === w && a[4] === h))
  }
}

// 8.2c canvas 自适应（治手机窄容器变形/发糊）+ 拖动节流（治拖动跳闪）
// 事故：①胶片条 canvas backing 是固定 64×36 常量，CSS 再拉伸到容器宽 → 手机窄容器
// 整条横向压缩、每格再变形，且未处理 devicePixelRatio（高分屏发糊）；②拖动时每次
// pointermove 都直接赋 currentTime，移动端 seek 异步 → 回写与指针位置互斗→画面跳。
if (typeof mkScrub === 'function') {
  const TAPE_W = 320
  const TAPE_H = 34
  const DPR = 2
  const restoreCreate = global.document.createElement
  const allDraws = []
  const transforms = []
  const vids = [] // 本段创建的所有 <video>（[0]=主视频，[1]=抽帧用的隐藏 clone）
  const mkVideo = ({ w = 480, h = 832, dur = 2.0, playing = false } = {}) => {
    const v = RealCreate('video')
    v.duration = dur
    v.videoWidth = w
    v.videoHeight = h
    v.readyState = 4
    v.muted = false
    v.paused = !playing
    v.__seeks = []
    v.__playCalls = 0
    v.__pauseCalls = 0
    let s = ''
    let t = 0
    Object.defineProperty(v, 'src', {
      configurable: true,
      get: () => s,
      set: (val) => { s = String(val); setTimeout(() => fire(v, 'loadedmetadata'), 0) },
    })
    Object.defineProperty(v, 'currentTime', {
      configurable: true,
      get: () => t,
      // 每次赋值都记账（节流断言的核心指标：赋值次数）
      set: (val) => { t = Number(val) || 0; v.__seeks.push(t); setTimeout(() => fire(v, 'seeked'), 0) },
    })
    // 模拟播放漂移：改内部时间但**不记账**（用于验证拖动中回写被忽略）
    v.__setRawTime = (val) => { t = Number(val) || 0 }
    v.play = () => { v.__playCalls++; v.paused = false; return Promise.resolve() }
    v.pause = () => { v.__pauseCalls++; v.paused = true }
    Object.defineProperty(v, 'requestVideoFrameCallback', { configurable: true, writable: true, value: () => 1 })
    Object.defineProperty(v, 'cancelVideoFrameCallback', { configurable: true, writable: true, value: () => {} })
    return v
  }
  global.document.createElement = (tag) => {
    if (tag === 'canvas') {
      const c = RealCreate('canvas')
      c.getContext = () => ({
        drawImage(...a) { allDraws.push({ canvas: c, args: a }) },
        clearRect() {},
        setTransform(...a) { transforms.push(a) },
      })
      return c
    }
    if (tag === 'video') { const v = mkVideo(); vids.push(v); return v }
    return restoreCreate(tag)
  }
  const prevDpr = global.window.devicePixelRatio
  try {
    setDefaultRect({ width: TAPE_W, height: TAPE_H, left: 0, top: 0 })
    global.window.devicePixelRatio = DPR
    const fv = global.document.createElement('video')
    fv.paused = false // 拖动开始时在播放
    fv.src = '/videos/FAKE2'
    const seeks = []
    const sc = mkScrub(fv, { fps: 25, onSeek: (t) => seeks.push(t) })
    await sleep(150)
    const cellEls = findAllByTag(sc.el, 'canvas')
    const cellSet = new Set(cellEls)
    const sumW = cellEls.reduce((s, c) => s + Number(c.width || 0), 0)
    // 16 格 canvas 铺满「容器宽 − gap 合计」(15px)：backing 合计 = (宽 − gap) × dpr
    const bandW = (TAPE_W - (16 - 1)) * DPR
    check(`自适应: canvas backing 宽合计 == (容器实测宽 − gap) × dpr（${bandW}）`,
      cellEls.length === 16 && Math.abs(sumW - bandW) <= 16)
    check(`自适应: 每格 backing 高 == 条高 × dpr（${TAPE_H}×${DPR}）`,
      cellEls.every((c) => c.height === TAPE_H * DPR))
    // 每格宽 = (实测宽 − gap)/16（不再用常量 64）：cover 的源矩形宽高比必须等于
    // 「实测格宽 / 条高」（格宽变了，cellRatio 必须跟着变）
    const cellRatio = (TAPE_W - 15) / 16 / TAPE_H
    const cellCalls = allDraws.filter((d) => cellSet.has(d.canvas)).map((d) => d.args)
    check('自适应: cellRatio 随实测格宽（cover 源矩形比 == 实测格宽/条高）',
      cellCalls.length === 16 && cellCalls.every((a) => Math.abs(a[3] / a[4] - cellRatio) < 1e-6))
    check('自适应: 每格 CSS 宽仍由 flex 均分（不写死 64px 常量）',
      cellEls.every((c) => !/px$/.test(String(c.style.width || ''))))
    check('自适应: 绘制用 setTransform(dpr,...) 回到 CSS 像素坐标',
      transforms.length > 0 && transforms.every((a) => a[0] === DPR))
    check('自适应: 16 格缩略图均按新几何画上',
      cellEls.filter((c) => allDraws.some((d) => d.canvas === c)).length === 16)
    // 抽帧用的必须是**独立 clone**：拖动主视频不能扰动它（否则抽帧跟着跳/重抽）
    const auxV = vids.find((v) => v !== fv)
    check('抽帧: 用独立 clone（不与主视频共用）', !!auxV && auxV !== fv)
    check('抽帧: clone 只被抽帧 seek 过（16 格）', !!auxV && auxV.__seeks.length === 16)
    const cellDraws0 = allDraws.filter((d) => cellSet.has(d.canvas)).length
    const cacheDraws0 = allDraws.filter((d) => !cellSet.has(d.canvas)).length

    // ---- 拖动：pointerdown 立刻 seek 一次（无节流历史）----
    const tape = findAllByTag(sc.el, 'div').find((d) => String(d.style.cursor) === 'ew-resize')
    const evt = (x) => ({ clientX: x, pointerId: 1, preventDefault() {}, stopPropagation() {} })
    fire(tape, 'pointerdown', evt(0))
    check('拖动: 开始时若在播放则 pause 并记状态', fv.paused === true && fv.__pauseCalls === 1)
    check('拖动: 按下即 seek 一次（节流窗口内只此一次）', fv.__seeks.length === 1)
    // 连续快速拖动（模拟移动端 pointermove 高频）
    for (const x of [32, 64, 96, 128, 160, 192]) fire(tape, 'pointermove', evt(x))
    check('拖动: 连续 6 次 pointermove 不再额外赋 currentTime（≥120ms 节流生效）',
      fv.__seeks.length === 1)
    await sleep(30)
    check('拖动: 30ms 内不追发 seek（仍在 120ms 节流窗口内）', fv.__seeks.length === 1)
    // timeupdate / seeked 回写被忽略：内部时间被偷改成 0，播放头仍停在指针位置 60%
    fv.__setRawTime(0)
    fire(fv, 'timeupdate')
    fire(fv, 'seeked')
    const headEl = findAllByTag(sc.el, 'div').find((d) => String(d.style.width) === '2px')
    check('拖动: 播放头只跟指针（timeupdate/seeked 回写被忽略）',
      String(headEl.style.left).indexOf('60.00%') >= 0)
    await sleep(140)
    check('拖动: 超过节流窗口后定时器补发一次尾随 seek', fv.__seeks.length === 2)
    // 松手：精 seek 一次（不受节流限制）+ 恢复播放态
    fire(tape, 'pointerup', evt(192))
    check('松手: 精 seek 一次（不受节流）', fv.__seeks.length === 3)
    check('松手: 精确 seek 到最后指针位置（192/320×2s = 1.2s）',
      Math.abs(fv.__seeks[2] - 1.2) < 0.01 && Math.abs(Number(fv.currentTime) - 1.2) < 0.01)
    check('松手: 恢复播放（拖动开始时在播）', fv.__playCalls === 1 && fv.paused === false)
    // 松手后播放头回到视频时间（不再跟指针）
    check('松手: 播放头交还给视频时间（1.2/2.0 = 60%）',
      String(headEl.style.left).indexOf('60.00%') >= 0)

    check('抽帧: 拖动/松手不影响 clone（抽帧不随拖动 seek）', !!auxV && auxV.__seeks.length === 16)

    // ---- 容器变宽（窗口 resize）：重设 backing + 用缓存重绘，不重新抽帧 ----
    setDefaultRect({ width: 400, height: TAPE_H, left: 0, top: 0 })
    fireWin('resize')
    await sleep(30)
    const cellW2 = cellEls.reduce((s, c) => s + Number(c.width || 0), 0)
    check('resize: 重新按新宽度设置 backing（(400−gap)×dpr，容差 16）',
      Math.abs(cellW2 - (400 - (16 - 1)) * DPR) <= 16)
    check('resize: 用缓存的缩略图重绘（不重新抽帧：缓存命中次数不变）',
      allDraws.filter((d) => !cellSet.has(d.canvas)).length === cacheDraws0)
    check('resize: 呈现层多画了一轮（重绘而非重抽）',
      allDraws.filter((d) => cellSet.has(d.canvas)).length > cellDraws0)
    check('resize: clone 未被重新 seek（无重新抽帧）', !!auxV && auxV.__seeks.length === 16)
    sc.destroy()
    check('自适应: destroy 后 resize 监听已摘除', (winHandlers.resize || []).length === 0)
  } finally {
    global.document.createElement = restoreCreate
    global.window.devicePixelRatio = prevDpr
    setDefaultRect(null)
  }
}

// 8.3 视频对比区：**节点内=轻预览**（只有分割线 + A/B 角标），
// 胶片条/控制行/帧号一律收进点击后的对比弹窗（旧断言反转）。
const vSpec = { icon: '🎬', title: '视频对比', fields: [], videoCompare: ['video_a', 'video_b'] }
const vBase = {
  status: 'success',
  execution: { id: 7 },
  outputs: { __inputs_resolved: '{"video_a":{"id":"VA"},"video_b":{"id":"VB"}}' },
}
const cmp = mountApi('load-video', vSpec, {
  ...vBase,
  media: {
    input_a: '~/flowx-output/a.mp4',                       // 本机路径 → mediaUrl 包装
    input_b: '/api/v1/media/file?path=~/flowx-output/b.mp4', // 已是同源 URL
  },
})
const divs = findAllByTag(cmp.el, 'div').filter((d) => String(d.style.cursor) === 'ew-resize')
check('videoCompare: 渲染出分割线', divs.length === 1)
check('videoCompare: 分割线带 ⇄ 手柄', !!divs[0] && !!findByText(divs[0], '⇄'))
check('videoCompare: 有 A/B 角标', !!findByText(cmp.el, 'A') && !!findByText(cmp.el, 'B'))
// 旧断言反转：节点内不得再渲染控制行 / 帧号 / 胶片条（全部搬进弹窗）
check('videoCompare: 节点内不再有控制行「▶ 播放」', !findByText(cmp.el, '▶ 播放'))
check('videoCompare: 节点内不再有单帧步进按钮',
  !findByText(cmp.el, '◀ 帧') && !findByText(cmp.el, '帧 ▶'))
check('videoCompare: 节点内不再有帧号',
  !findAllByTag(cmp.el, 'span').some((s) => /^f .*\/ /.test(s._text)))
check('videoCompare: 节点内不再有胶片条缩略格（无 canvas）',
  findAllByTag(cmp.el, 'canvas').length === 0)
{
  const vs = findAllByTag(cmp.el, 'video')
  const vsSrc = vs.filter((v) => String(v.src || '').length > 0)
  check('videoCompare: 两个 video 都拿到了 src', vsSrc.length === 2)
  check('videoCompare: 物化路径经 Studio 媒体端点',
    vsSrc.some((v) => String(v.src).includes('/api/v1/media/file?') && String(v.src).includes('a.mp4')))
  // 对比区自带控制行 ⇒ 不叠原生 controls（B 侧是底层叠加层）
  check('videoCompare: 对比区不叠原生 controls（用自带控制行）',
    vsSrc.every((v) => v.controls !== true))
}
// 交互①：拖动分割线改 clip-path（节点内核心对比形态）
{
  const d0 = divs[0]
  fire(d0, 'mousedown', stubEvent())
  check('videoCompare: 分割线可按下拖动（不抛异常）', true)
}
// 交互②：点击对比区 → 全功能对比弹窗（两侧视频 + 分割线 + 胶片条 + 单帧步进 + 帧号）
{
  const zoomBox = findAllByTag(cmp.el, 'div').find((d) => String(d.style.cursor) === 'zoom-in')
  check('videoCompare: 对比区是点击放大的入口（cursor:zoom-in）', !!zoomBox)
  document.body.children.length = 0
  let openErr = ''
  try { fire(zoomBox, 'click') } catch (e) { openErr = String(e) }
  check('videoCompare: 点击对比区打开对比弹窗（不抛异常）', openErr === '')
  const lb = overlays()[0]
  check('videoCompare 弹窗: 打开成功', !!lb)
  if (lb) {
    check('videoCompare 弹窗: 复用弹窗外壳（✕ / ⛶ 全屏）', !!findByText(lb, '✕') && !!findByText(lb, '⛶'))
    const lbVids = findAllByTag(lb, 'video')
    const lbSrc = lbVids.filter((v) => String(v.src || '').length > 0)
    check('videoCompare 弹窗: 两侧视频都在', lbSrc.length === 2)
    check('videoCompare 弹窗: 有分割线 + ⇄ 手柄',
      findAllByTag(lb, 'div').some((d) => String(d.style.cursor) === 'ew-resize' && !!findByText(d, '⇄')))
    check('videoCompare 弹窗: 有 A/B 角标', !!findByText(lb, 'A') && !!findByText(lb, 'B'))
    check('videoCompare 弹窗: 控制行有「▶ 播放」', !!findByText(lb, '▶ 播放'))
    check('videoCompare 弹窗: 控制行有单帧步进 ◀▶',
      !!findByText(lb, '◀ 帧') && !!findByText(lb, '帧 ▶'))
    check('videoCompare 弹窗: 有帧号占位「f N / M」',
      findAllByTag(lb, 'span').some((s) => /^f (\d+|\?) \/ (\d+|\?)$/.test(s._text)))
    check('videoCompare 弹窗: stub 环境 scrubber 降级不炸（无缩略格且不叠 A 侧原生控件）',
      findAllByTag(lb, 'canvas').length === 0 && lbVids.every((v) => v.controls !== true))
    let actErr = ''
    try {
      fire(findByText(lb, '▶ 播放'), 'click')
      fire(findByText(lb, '◀ 帧'), 'click')
      fire(findByText(lb, '帧 ▶'), 'click')
      const lbDiv = findAllByTag(lb, 'div').find((d) => String(d.style.cursor) === 'ew-resize')
      fire(lbDiv, 'mousedown', stubEvent())
    } catch (e) { actErr = String(e) }
    check('videoCompare 弹窗: 播放/单帧步进/拖分割线不抛异常', actErr === '')
    esc()
    check('videoCompare 弹窗: Esc 关闭（遮罩与监听已清理）', overlays().length === 0)
  }
  let umErr2 = ''
  try { cmp.api.unmount() } catch (e) { umErr2 = String(e) }
  check('videoCompare: unmount 不抛异常（同步轮询已清）', umErr2 === '')
}
// 代理降级：无物化产物时走节点级代理 GET /videos/{id}
const cmp2 = mountApi('load-video', vSpec, { ...vBase, media: {} })
{
  const vs = findAllByTag(cmp2.el, 'video').map((v) => decodeURIComponent(String(v.src || '')))
  check('videoCompare: 无物化产物时降级到节点代理 /videos/VA',
    vs.some((s) => s.includes('service-proxy') && s.includes('/videos/VA')))
  check('videoCompare: 无物化产物时降级到节点代理 /videos/VB',
    vs.some((s) => s.includes('service-proxy') && s.includes('/videos/VB')))
}
// 两侧都拿不到（未物化 + 对象已驱逐）→ 不显示空壳分割线，给失败提示文案
const hiddenUpTo = (node, root) => {
  let p = node
  for (let i = 0; p && i < 40; i++) {
    if (String((p.style || {}).display) === 'none') return true
    if (p === root) break
    p = p.parent
  }
  return false
}
const cmp3 = mountApi('load-video', vSpec, {
  status: 'success', execution: { id: 7 }, outputs: { __inputs_resolved: '{}' }, media: {},
})
{
  const div3 = findAllByTag(cmp3.el, 'div').filter((d) => String(d.style.cursor) === 'ew-resize')
  const vidSrcs = findAllByTag(cmp3.el, 'video').filter((v) => String(v.src || '').length > 0)
  check('videoCompare: 两侧都拿不到时不显示对比区（无空壳分割线）',
    vidSrcs.length === 0 && !!div3[0] && hiddenUpTo(div3[0], cmp3.el))
}
// 单侧缺失（A 缺失，B 有）：仍显示 + 提示 A 侧不可用
const cmp4 = mountApi('load-video', vSpec, {
  status: 'success', execution: { id: 7 },
  outputs: { __inputs_resolved: '{"video_b":{"id":"VB"}}' },
  media: { input_b: '~/flowx-output/b.mp4' },
})
{
  const hintEl = findAllByTag(cmp4.el, 'div').find((d) => /A 侧（video_a）视频不可用/.test(d._text))
  check('videoCompare: 单侧缺失给出失败提示文案', !!hintEl)
  const div4 = findAllByTag(cmp4.el, 'div').filter((d) => String(d.style.cursor) === 'ew-resize')
  const vsSrc4 = findAllByTag(cmp4.el, 'video').filter((v) => String(v.src || '').length > 0)
  check('videoCompare: 单侧缺失时退化单视频（无分割线）',
    vsSrc4.length === 1 && !!div4[0] && String(div4[0].style.display) === 'none')
}
// 未完成态（执行中）不显示对比区
const cmp5 = mountApi('load-video', vSpec, {
  status: 'running', execution: { id: 7 },
  preview: { url: '/videos/X', progress: 0.4 }, media: { input_a: '~/a.mp4', input_b: '~/b.mp4' },
})
{
  const anyVisible = findAllByTag(cmp5.el, 'div').some(
    (d) => String(d.style.cursor) === 'ew-resize' && d.parent && String(d.parent.parent.style.display) === 'block')
  check('videoCompare: 执行中（progress<1）不显示对比区', !anyVisible)
}

console.log(fails ? `\n✗ ${fails} 项失败` : '\n✓ widget UI 回归全部通过')
process.exit(fails ? 1 : 0)

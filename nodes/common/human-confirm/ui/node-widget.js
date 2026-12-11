/* human-confirm 节点 widget：人工确认面板（契约 apiVersion 1）。
 *
 * 执行态：经 Studio 信箱桥端点（/executions/:id/nodes/:nodeId/confirm，
 * flowx-studio internal/service/confirm.go 提供——需该版本起的 server）
 * 读信箱状态，显示标题/说明 + 意见框 + ✅通过/❌拒绝按钮；提交决策即写
 * 本地决策文件（原子写），节点轮询取走后流水线继续。
 * 旧版 server（无端点）时显示降级提示：用 flowx-confirm CLI 决策。
 * 设计态：参数摘要；完成/回放态：最终决策展示。
 */
(function () {
  function el(tag, css, text) {
    var n = document.createElement(tag)
    if (css) n.style.cssText = css
    if (text != null) n.textContent = text
    return n
  }

  function mount(el, props) {
    var cur = props || {}
    var disposed = false
    var timer = null
    var state = null         // {title,message,pending,decision,comment} | null
    var noBridge = false     // server 无桥端点（404）→ 降级提示
    var submitting = false

    el.style.cssText = 'display:flex;flex-direction:column;gap:8px;padding:8px;' +
      'font:12px/1.5 sans-serif;color:var(--nw-text,#cdd6e4);height:100%;' +
      'box-sizing:border-box;overflow:auto'

    var statusEl = el('div', 'font-size:12px;color:var(--nw-text-dim,#8b98ad);white-space:pre-line')
    el.appendChild(statusEl)
    var titleEl = el('div', 'font-size:13px;font-weight:600;display:none')
    el.appendChild(titleEl)
    var msgEl = el('div', 'font-size:12px;white-space:pre-line;background:' +
      'var(--nw-media-bg,rgba(127,127,127,.12));border-radius:6px;padding:8px;display:none')
    el.appendChild(msgEl)
    var commentEl = el('textarea', 'width:100%;box-sizing:border-box;min-height:44px;' +
      'resize:vertical;border:1px solid rgba(127,127,127,.35);border-radius:6px;' +
      'padding:6px;font:12px/1.4 sans-serif;background:transparent;color:inherit;display:none')
    commentEl.placeholder = '意见（可选）'
    el.appendChild(commentEl)
    var btnRow = el('div', 'gap:8px')
    btnRow.style.display = 'none'
    var approveBtn = el('button', 'flex:1;padding:8px 0;border:0;border-radius:6px;' +
      'font-size:13px;font-weight:600;cursor:pointer;color:#fff;background:#2e9e5b',
      '✅ 通过')
    var rejectBtn = el('button', 'flex:1;padding:8px 0;border:0;border-radius:6px;' +
      'font-size:13px;font-weight:600;cursor:pointer;color:#fff;background:#c04545',
      '❌ 拒绝')
    btnRow.appendChild(approveBtn)
    btnRow.appendChild(rejectBtn)
    el.appendChild(btnRow)

    function bridgeUrl() {
      return '/api/v1/executions/' + cur.execution.id + '/nodes/' +
        encodeURIComponent(cur.nodeId) + '/confirm'
    }

    function apiOk(r) {
      return r.json().then(function (d) {
        // Studio 统一响应包：{code:0,data:{...}} 或直接数据（按 handler Success 契约）
        if (d && typeof d === 'object' && 'data' in d && d.data != null) return d.data
        return d
      })
    }

    function poll() {
      if (disposed || submitting || !cur.execution) return
      fetch(bridgeUrl(), { method: 'GET' })
        .then(function (r) {
          if (r.status === 404) { noBridge = true; renderState(); return null }
          if (!r.ok) throw new Error('HTTP ' + r.status)
          return apiOk(r)
        })
        .then(function (d) {
          if (d == null) return
          state = d
          renderState()
        })
        .catch(function () { /* 瞬态抖动静默重试 */ })
    }

    function submit(decision) {
      if (submitting || !state) return
      submitting = true
      renderState('提交中…')
      fetch(bridgeUrl(), {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ decision: decision, comment: commentEl.value || '' })
      })
        .then(function (r) {
          if (r.status === 404) { noBridge = true; renderState(); return null }
          if (!r.ok) throw new Error('HTTP ' + r.status)
          return apiOk(r)
        })
        .then(function () { submitting = false; poll() })
        .catch(function (e) {
          submitting = false
          renderState('提交失败：' + e.message + '（可重试）')
        })
    }

    approveBtn.onclick = function () { submit('approved') }
    rejectBtn.onclick = function () { submit('rejected') }

    function setBlock(showTitleMsg, showForm) {
      titleEl.style.display = showTitleMsg ? 'block' : 'none'
      msgEl.style.display = showTitleMsg && state && state.message ? 'block' : 'none'
      commentEl.style.display = showForm ? 'block' : 'none'
      btnRow.style.display = showForm ? 'flex' : 'none'
      approveBtn.disabled = rejectBtn.disabled = submitting
      approveBtn.style.opacity = approveBtn.disabled ? '.5' : '1'
      rejectBtn.style.opacity = rejectBtn.disabled ? '.5' : '1'
    }

    function renderState(note) {
      var s = note || ''
      // 1) 已有最终输出（完成/回放）——以节点 outputs 为准
      if (cur.outputs && cur.outputs.decision) {
        var ok = cur.outputs.decision === 'approved'
        statusEl.textContent = (ok ? '✅ 已批准' : '❌ 已拒绝') +
          (cur.outputs.waited_seconds != null ? '（等待 ' + cur.outputs.waited_seconds + 's）' : '') +
          (cur.outputs.comment ? '\n意见：' + cur.outputs.comment : '') + (s ? '\n' + s : '')
        setBlock(false, false)
        return
      }
      // 2) 执行态
      if (cur.execution) {
        if (noBridge) {
          statusEl.textContent = '⚠️ Studio server 版本较旧（无确认桥端点）\n' +
            '请用 CLI 决策：\nflowx-confirm list\nflowx-confirm decide <key> approved|rejected' +
            (s ? '\n' + s : '')
          setBlock(false, false)
          return
        }
        if (state && !state.pending && state.decision) {
          var ok2 = state.decision === 'approved'
          statusEl.textContent = (ok2 ? '✅ 已批准，流水线继续' : '❌ 已拒绝，流水线按分支继续') +
            (state.comment ? '\n意见：' + state.comment : '') + (s ? '\n' + s : '')
          setBlock(false, false)
          return
        }
        if (state && state.pending) {
          statusEl.textContent = '⏸ 等待人工决策' + (s ? '\n' + s : '')
          titleEl.textContent = state.title || ''
          msgEl.textContent = state.message || ''
          setBlock(true, true)
          return
        }
        statusEl.textContent = (state ? '⏳ 等待人工确认…' : '⏳ 确认信箱创建中…') +
          (s ? '\n' + s : '')
        setBlock(false, false)
        return
      }
      // 3) 设计态：参数摘要
      var p = cur.params || {}
      var src = (cur.paramSources || {}).message || {}
      var msgLine = p.message ? String(p.message) : '（无）'
      if (src && src.type === 'node' && src.nodeLabel) {
        msgLine += '\n🔗 来自 ' + src.nodeLabel
      } else if (src && src.type === 'workflow') {
        msgLine += '\n⚡ 流水线参数'
      }
      statusEl.textContent = '🚦 人工确认门\n标题：' + (p.title || '等待人工确认') +
        '\n说明：' + msgLine +
        '\n\n执行到此节点时，在此面板点「通过/拒绝」继续流水线'
      setBlock(false, false)
    }

    timer = setInterval(poll, 3000)
    poll()
    renderState()
    return {
      update: function (p) {
        cur = p || {}
        poll()
        renderState()
      },
      unmount: function () {
        disposed = true
        if (timer) clearInterval(timer)
      }
    }
  }

  if (window.FlowXNodeWidget && window.FlowXNodeWidget.define) {
    window.FlowXNodeWidget.define(mount)
  }
  if (typeof module !== 'undefined') module.exports = mount
})()

// Runs app/priorlab.html's own inline <script> blocks, in document order, in one vm context with a minimal simulated
// document built from the page's HTML (element ids, default values, <select> options). External <script src> tags are
// not fetched: a no-op Plotly stub stands in for the CDN script. Timers queued by the page (setTimeout) are flushed
// after the scripts have run, as a browser would after load.
'use strict';
const fs = require('fs');
const vm = require('vm');

function attr(tag, name) {
  const m = tag.match(new RegExp('\\s' + name + '\\s*=\\s*("([^"]*)"|\'([^\']*)\'|([^\\s>]+))', 'i'));
  return m ? (m[2] !== undefined ? m[2] : m[3] !== undefined ? m[3] : m[4]) : null;
}
function decode(s) { return s.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, '&'); }

class FakeElement {
  constructor(tagName, id) {
    this.tagName = (tagName || 'div').toUpperCase(); this.id = id || '';
    this.value = ''; this.checked = false; this.textContent = ''; this._innerHTML = '';
    this.style = {}; this.dataset = {}; this.children = []; this.attributes = {}; this.listeners = {}; this.options = [];
    const cls = new Set();
    this.classList = { add: (...c) => c.forEach(x => cls.add(x)), remove: (...c) => c.forEach(x => cls.delete(x)),
      toggle: (c, f) => { const on = f === undefined ? !cls.has(c) : !!f; on ? cls.add(c) : cls.delete(c); return on; },
      contains: c => cls.has(c) };
  }
  get innerHTML() { return this._innerHTML; }
  set innerHTML(v) { this._innerHTML = String(v); this.children = []; this.textContent = String(v).replace(/<[^>]*>/g, ''); }
  appendChild(c) { this.children.push(c); return c; }
  removeChild(c) { this.children = this.children.filter(x => x !== c); return c; }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return this.attributes[k] === undefined ? null : this.attributes[k]; }
  addEventListener(t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); }
  removeEventListener() {}
  querySelector() { return null; }
  querySelectorAll() { return []; }
  click() { (this.listeners.click || []).forEach(f => f({ currentTarget: this, target: this, preventDefault() {} })); }
  focus() {} blur() {}
  get parentNode() { return null; }
}

function loadPage(htmlPath, opts) {
  opts = opts || {};
  const html = fs.readFileSync(htmlPath, 'utf8');
  const els = {};
  const body = new FakeElement('body', '');
  // elements with ids and their default values
  const tagRe = /<([a-zA-Z][a-zA-Z0-9]*)\b([^>]*)>/g; let m;
  while ((m = tagRe.exec(html))) {
    const id = attr(m[2], 'id'); if (!id) continue;
    const el = new FakeElement(m[1], id);
    const v = attr(m[2], 'value'); if (v !== null) el.value = decode(v);
    if (/\schecked\b/i.test(m[2])) el.checked = true;
    if (m[1].toLowerCase() === 'select') {
      const end = html.indexOf('</select>', m.index);
      const inner = html.slice(m.index, end);
      const optRe = /<option\b([^>]*)>([\s\S]*?)<\/option>/gi; let o; let first = null, sel = null;
      while ((o = optRe.exec(inner))) {
        const ov = attr(o[1], 'value'); const val = ov !== null ? decode(ov) : o[2].trim();
        el.options.push({ value: val, text: o[2].trim() });
        if (first === null) first = val; if (/\sselected\b/i.test(o[1])) sel = val;
      }
      el.value = sel !== null ? sel : (first !== null ? first : '');
    }
    if (m[1].toLowerCase() === 'textarea') {
      const end = html.indexOf('</textarea>', m.index); el.value = decode(html.slice(m.index + m[0].length, end));
    }
    els[id] = el;
  }
  const timers = []; const alerts = []; const downloads = [];
  const document = {
    body, documentElement: new FakeElement('html', ''),
    getElementById: id => { if (!els[id]) els[id] = new FakeElement('div', id); return els[id]; },
    createElement: t => new FakeElement(t, ''),
    createElementNS: (ns, t) => new FakeElement(t, ''),
    createTextNode: t => ({ textContent: String(t) }),
    querySelectorAll: () => [], querySelector: () => null,
    addEventListener: (t, f) => { if (t === 'DOMContentLoaded') timers.push(f); },
  };
  const ctx = {
    document, console, Math, JSON, Date, Number, String, Array, Object, Set, Map, isFinite, isNaN, parseFloat, parseInt, Infinity, NaN,
    alert: msg => alerts.push(String(msg)),
    setTimeout: f => { timers.push(f); return timers.length; }, clearTimeout() {},
    navigator: { clipboard: { writeText: () => Promise.resolve() } },
    Blob: function (parts, o) { this.parts = parts; this.type = o && o.type; },
    URL: { createObjectURL: b => { downloads.push(b); return 'blob:' + downloads.length; }, revokeObjectURL() {} },
    Plotly: { newPlot() {}, react() {}, purge() {}, relayout() {} },
    getComputedStyle: () => ({ getPropertyValue: () => '' }),
    requestAnimationFrame: f => timers.push(f),
    __alerts: alerts, __downloads: downloads, __els: els,
  };
  ctx.window = ctx; ctx.self = ctx; ctx.globalThis = ctx;
  ctx.addEventListener = (t, f) => { if (t === 'load' || t === 'DOMContentLoaded') timers.push(f); };
  vm.createContext(ctx);
  const scriptRe = /<script\b([^>]*)>([\s\S]*?)<\/script>/gi; let s; let n = 0;
  while ((s = scriptRe.exec(html))) {
    if (attr(s[1], 'src')) continue;            // external script: stubbed (Plotly)
    n++;
    vm.runInContext(s[2], ctx, { filename: 'priorlab.html#script' + n });
  }
  if (!opts.noTimers) { let guard = 0; while (timers.length && guard++ < 1000) timers.shift()(); }
  return ctx;
}
module.exports = { loadPage, FakeElement };

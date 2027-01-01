// Shared by every page; cmake/EmbedFile.cmake pulls it in at build time. A page defines
// onKeyChange() and onThemeChange(), which run after the user changes either.
const KEY_STORE = 'ninfer-dashboard-key', THEME_STORE = 'ninfer-dashboard-theme';
const $ = (id) => document.getElementById(id);
const nf1 = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 });
const nf0 = new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 });
const nf2 = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 });

// localStorage can be off (private windows, locked-down browsers): everything then still works,
// it is just not remembered.
const store = {
  get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* storage disabled or full */ } },
  del(k) { try { localStorage.removeItem(k); } catch (e) { /* storage disabled */ } },
};

let apiKey = store.get(KEY_STORE) || '';

async function call(method, path, asJson, body) {
  const headers = apiKey ? { Authorization: 'Bearer ' + apiKey } : {};
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  try {
    const res = await fetch(path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body), cache: 'no-store', credentials: 'omit' });
    const text = await res.text();
    let parsed = text;
    if (asJson || !res.ok) { try { parsed = JSON.parse(text); } catch (e) { parsed = asJson ? null : text; } }
    // A router names the model that answered a status request in X-Ninfer-Model (a single server
    // sends none); each status request is resolved on its own, so two replies can differ.
    // The id is percent-encoded (a model id may hold any character a file name can, and an HTTP
    // header cannot), which is unambiguous because an id never contains a literal '%'.
    let model = res.headers && res.headers.get ? res.headers.get('X-Ninfer-Model') : null;
    if (model) { try { model = decodeURIComponent(model); } catch (e) { /* keep it as sent */ } }
    return { status: res.status, body: parsed, model };
  } catch (e) {
    return { status: 0, body: null };
  }
}
const get = (path, asJson) => call('GET', path, asJson);
const post = (path, body) => call('POST', path, true, body);

function setStatus(kind, text) {
  $('dot').className = 'dot ' + kind;
  $('status').textContent = text;
}

function errorText(r) {
  const msg = r.body && r.body.error && r.body.error.message;
  return msg ? String(msg) : 'HTTP ' + r.status;
}

// The LoRA adapters and grafts a model was started with, of which a request picks one of each by name.
// A single-model server lists them in its model object; a router's model has them in the command line
// it starts with (--lora NAME=PATH, --graft NAME=PATH, --default-lora NAME, --default-graft NAME).
function variantsOf(m) {
  const names = (list) => (Array.isArray(list) ? list.map(String) : []);
  const out = { lora: names(m && m.loras), graft: names(m && m.grafts), defaultLora: String((m && m.default_lora) || ''), defaultGraft: String((m && m.default_graft) || '') };
  const args = m && m.status && Array.isArray(m.status.args) ? m.status.args.map(String) : [];
  for (let i = 0; i + 1 < args.length; i++) {
    const flag = args[i], value = args[i + 1];
    if (flag === '--lora' || flag === '--graft') {
      const name = value.split('=')[0], list = out[flag.slice(2)];
      if (name && !list.includes(name)) list.push(name);
    } else if (flag === '--default-lora') out.defaultLora = value;
    else if (flag === '--default-graft') out.defaultGraft = value;
  }
  return out;
}

const orDash = (v, fmt) => (v === null || v === undefined || !isFinite(v) ? '-' : fmt(v));
const gib = (b) => nf1.format(b / 1073741824) + ' GiB';
function fmtDuration(ms) {
  const s = Math.max(0, Math.round(ms / 1000));
  if (s < 60) return s + ' s';
  if (s < 3600) return Math.floor(s / 60) + ' min ' + (s % 60) + ' s';
  return Math.floor(s / 3600) + ' h ' + Math.floor((s % 3600) / 60) + ' min';
}
const fmtAgo = (ms) => (ms >= 120000 ? nf0.format(ms / 60000) + ' min' : nf0.format(ms / 1000) + ' s') + ' ago';
function cell(row, text, cls) {
  const td = document.createElement('td');
  if (cls) td.className = cls;
  if (text !== undefined) td.textContent = text;
  row.appendChild(td);
  return td;
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
// Gives the user `text` as a file.
function saveFile(name, text, type) {
  const url = URL.createObjectURL(new Blob([text], { type })), a = el('a');
  a.href = url; a.download = name; document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

// A short message at the bottom of the page, with one optional button ("Undo"). A newer one
// replaces it.
let toastNode = null;
function dismissToast() { if (toastNode) toastNode.remove(); }
function toast(text, action, run) {
  dismissToast();
  const box = toastNode = el('div', 'toast');
  box.setAttribute('role', 'status');
  box.append(el('span', '', text));
  if (action) { const b = el('button', '', action); b.type = 'button'; b.addEventListener('click', () => { box.remove(); run(); }); box.append(b); }
  document.body.append(box);
  setTimeout(() => box.remove(), action ? 8000 : 5000);
}

function flashButton(button, text, ok) {
  const before = button.dataset.label || button.textContent;
  button.dataset.label = before;
  button.textContent = text;
  button.classList.toggle('done', !!ok);
  clearTimeout(button.flash);
  button.flash = setTimeout(() => { button.textContent = button.dataset.label; button.classList.remove('done'); }, 1400);
}

const THEMES = ['auto', 'light', 'dark', 'terminal', 'synthwave'];
let theme = THEMES.includes(store.get(THEME_STORE)) ? store.get(THEME_STORE) : 'auto';
function applyTheme() {
  if (theme === 'auto') delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = theme;
  $('btn-theme').value = theme;
}
function setTheme(name) {
  theme = THEMES.includes(name) ? name : 'auto';
  store.set(THEME_STORE, theme);
  applyTheme();
  onThemeChange();
}

async function copyText(text, button, doneText) {
  let ok = false;
  try { await navigator.clipboard.writeText(text); ok = true; } catch (e) { /* not a secure context: fall back */ }
  if (!ok) {
    const ta = document.createElement('textarea');
    ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
    document.body.appendChild(ta); ta.select();
    try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
    ta.remove();
  }
  if (button) flashButton(button, ok ? (doneText || 'Copied') : 'Copy failed', ok);
  return ok;
}

function useKey() {
  apiKey = $('key').value.trim();
  $('key').value = '';
  if (apiKey) store.set(KEY_STORE, apiKey); else store.del(KEY_STORE);
  $('key').placeholder = apiKey ? 'Key saved in this browser' : 'API key (if the server has one)';
  onKeyChange();
}
$('use-key').addEventListener('click', useKey);
$('key').addEventListener('keydown', (e) => { if (e.key === 'Enter') useKey(); });
$('forget-key').addEventListener('click', () => { $('key').value = ''; useKey(); });
if (apiKey) $('key').placeholder = 'Key saved in this browser';

// The field shows when the server wants a key. With one saved only its Forget button does, and
// without either nothing.
function showKey(wanted) {
  $('keybox').hidden = !wanted && !apiKey;
  $('keybox').classList.toggle('needed', wanted);
}

// ---- Movement. ---------------------------------------------------------------------------------
// One switch for every page, on the live one; the system's own setting wins.
const MOTION_STORE = 'ninfer-dashboard-motion';
const calm = () => typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
const moving = () => store.get(MOTION_STORE) !== 'off' && !calm();
function setMotion(on) {
  store.set(MOTION_STORE, on ? 'on' : 'off');
  document.documentElement.classList.toggle('still', !on);
}
if (store.get(MOTION_STORE) === 'off') document.documentElement.classList.add('still');

// The launch scripts print a link ending in #key=...: the part after # stays in the browser and is
// never sent to the server. Saves that key in this browser; the page then drops it from the address.
function takeKey(params) {
  if (!params.get('key')) return;
  apiKey = params.get('key');
  store.set(KEY_STORE, apiKey);
  $('key').placeholder = 'Key saved in this browser';
}

const cycleTheme = () => setTheme(THEMES[(THEMES.indexOf(theme) + 1) % THEMES.length]);
$('btn-theme').addEventListener('change', () => setTheme($('btn-theme').value));
applyTheme();

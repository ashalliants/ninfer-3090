// Turns a model's Markdown into DOM nodes, never into markup: whatever a model writes, tags
// included, ends up as text. Put into the chat page at build time. The page needs a <math id="mathml">
// element, whose namespace the formulas are made in.
//
//   markdownBlocks(text)  the top-level blocks, so a growing reply only redraws the ones that changed
//   markdownNode(block)   one block as a node
const MD = {
  fence: /^ {0,3}(`{3,}|~{3,})\s*([^`]*)$/, heading: /^ {0,3}(#{1,6})(?:\s+(.*?))?(?:\s+#+)?\s*$/, rule: /^ {0,3}([-*_])(?:\s*\1){2,}\s*$/,
  quote: /^ {0,3}> ?/, item: /^(\s*)([-*+]|\d{1,9}[.)])(?:\s+(.*)|)$/, divider: /^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$/, math: /^\s*(\$\$|\\\[)/,
};
const indentOf = (line) => line.length - line.trimStart().length;
const isTable = (lines, i) => lines[i].includes('|') && i + 1 < lines.length && lines[i + 1].includes('-') && MD.divider.test(lines[i + 1]) &&
  (lines[i + 1].includes('|') || /^\s*\|/.test(lines[i]));
const startsBlock = (lines, i) => MD.fence.test(lines[i]) || MD.heading.test(lines[i]) || MD.rule.test(lines[i]) || MD.quote.test(lines[i]) ||
  MD.math.test(lines[i]) || /^\s*(?:[-*+]|1[.)])\s+\S/.test(lines[i]) || isTable(lines, i);

function markdownBlocks(text) {
  const lines = text.replace(/\r\n?/g, '\n').replace(/\t/g, '    ').split('\n'), out = [];
  let i = 0;
  const take = (type, end, extra) => { out.push({ type, src: lines.slice(i, end).join('\n'), ...extra }); i = end; };
  while (i < lines.length) {
    const line = lines[i];
    let end = i + 1, m;
    if (!line.trim()) { i++; continue; }
    if ((m = MD.fence.exec(line))) {
      const close = new RegExp('^ {0,3}' + m[1][0] + '{' + m[1].length + ',}\\s*$');
      while (end < lines.length && !close.test(lines[end])) end++;
      const pad = indentOf(line), code = lines.slice(i + 1, end).map((l) => l.slice(Math.min(pad, indentOf(l)))).join('\n');
      take('code', Math.min(end + 1, lines.length), { lang: m[2].trim().split(/\s+/)[0], code, open: end >= lines.length });
    } else if ((m = MD.math.exec(line))) {
      const close = m[1] === '$$' ? '$$' : '\\]', first = line.slice(m[0].length);
      let found = first.includes(close);
      while (!found && end < lines.length && lines[end].trim()) found = lines[end++].includes(close);
      const src = lines.slice(i, end).join('\n').trim(), at = src.indexOf(close, 2);
      // A formula with words after it, or one not closed yet, reads as a paragraph.
      if (found && !src.slice(at + 2).trim()) take('math', end, { tex: src.slice(2, at) }); else take('text', end);
    } else if (MD.rule.test(line)) take('rule', end);
    else if (MD.heading.test(line)) take('heading', end);
    else if (MD.quote.test(line)) {
      while (end < lines.length && lines[end].trim() && (MD.quote.test(lines[end]) || !startsBlock(lines, end))) end++;
      take('quote', end);
    } else if (isTable(lines, i)) {
      end++;
      while (end < lines.length && lines[end].includes('|')) end++;
      take('table', end);
    } else if ((m = MD.item.exec(line))) {
      const ordered = /\d/.test(m[2]);
      for (; end < lines.length; end++) {
        const l = lines[end], item = MD.item.exec(l);
        if (!l.trim()) {
          // A blank line stays inside the list only if the list goes on after it.
          const next = lines.slice(end + 1).find((x) => x.trim()), more = next && MD.item.exec(next);
          if (!next || (indentOf(next) <= m[1].length && !(more && /\d/.test(more[2]) === ordered && !MD.rule.test(next)))) break;
        } else if (indentOf(l) <= m[1].length && (item ? /\d/.test(item[2]) !== ordered || MD.rule.test(l) : startsBlock(lines, end))) break;
      }
      take('list', end);
    } else {
      while (end < lines.length && lines[end].trim() && !startsBlock(lines, end)) end++;
      take('text', end);
    }
  }
  return out;
}

function markdownNode(block, depth = 0) {
  const inside = (into, text) => { if (depth > 12) into.append(text); else for (const b of markdownBlocks(text)) into.append(markdownNode(b, depth + 1)); return into; };
  switch (block.type) {
  case 'code': return codeNode(block);
  case 'rule': return el('hr');
  case 'heading': { const m = MD.heading.exec(block.src); return inline(m[2] || '', el('h' + Math.min(6, m[1].length + 2))); }
  case 'quote': return inside(el('blockquote'), block.src.split('\n').map((l) => l.replace(MD.quote, '')).join('\n'));
  case 'math': { const box = el('div', 'math'); box.append(mathNode(block.tex, true)); return box; }
  case 'table': return tableNode(block.src.split('\n'));
  case 'list': return listNode(block.src.split('\n'), inside);
  default: return inline(block.src.split('\n').map((l) => l.trimStart()).join('\n').trimEnd(), el('p'));
  }
}

function listNode(lines, inside) {
  const first = MD.item.exec(lines[0]), ordered = /\d/.test(first[2]), list = el(ordered ? 'ol' : 'ul'), items = [];
  if (ordered && parseInt(first[2], 10) !== 1) list.setAttribute('start', String(parseInt(first[2], 10)));
  for (const line of lines) {
    const m = MD.item.exec(line), last = items[items.length - 1];
    if (m && (!last || m[1].length < last.inner) && m[1].length <= first[1].length + 1) items.push({ inner: m[1].length + m[2].length + 1, lines: [m[3] || ''] });
    else last.lines.push(line.slice(Math.min(last.inner, indentOf(line))));
  }
  for (const it of items) {
    const li = el('li'), task = /^\[([ xX])\]\s+/.exec(it.lines[0]);
    if (task) {
      const box = el('input');
      box.type = 'checkbox'; box.disabled = true; box.checked = task[1] !== ' ';
      li.className = 'task'; li.append(box);
      it.lines[0] = it.lines[0].slice(task[0].length);
    }
    const text = it.lines.join('\n'), end = it.lines.findIndex((l, k) => k > 0 && (!l.trim() || startsBlock(it.lines, k) || MD.item.test(l)));
    // The item's own line is not a paragraph, which keeps short lists tight.
    if (startsBlock(it.lines, 0)) inside(li, text);
    else { inline(it.lines.slice(0, end < 0 ? undefined : end).join('\n').trimEnd(), li); if (end >= 0) inside(li, it.lines.slice(end).join('\n')); }
    list.append(li);
  }
  return list;
}

function tableNode(lines) {
  const cells = (l) => l.trim().replace(/^\|/, '').replace(/(^|[^\\])\|$/, '$1').split(/(?<!\\)\|/).map((c) => c.trim().replace(/\\\|/g, '|'));
  const align = cells(lines[1]).map((c) => (/^:-+:$/.test(c) ? 'center' : /-:$/.test(c) ? 'right' : ''));
  const wrap = el('div', 'table'), table = el('table'), head = el('thead'), body = el('tbody'), columns = cells(lines[0]).length;
  lines.forEach((line, i) => {
    if (i === 1) return;
    const tr = el('tr'), row = cells(line);
    for (let c = 0; c < columns; c++) {
      const cellNode = inline(row[c] || '', el(i ? 'td' : 'th'));
      if (align[c]) cellNode.style.textAlign = align[c];
      tr.append(cellNode);
    }
    (i ? body : head).append(tr);
  });
  table.append(head, body); wrap.append(table);
  return wrap;
}

// ---- Words: code, emphasis, links, formulas. --------------------------------------------------
const INLINE = {
  '`': /(`+)([\s\S]*?[^`])\1(?!`)/y, '\\': /\\\(([\s\S]+?)\\\)|\\\[([\s\S]+?)\\\]|\\([!-/:-@[-`{-~])/y,
  $: /\$\$([^$]+)\$\$|\$(?!\s)([^$\n]{1,800})(?<!\s)\$(?!\d)/y,
  '!': /!\[([^\]\n]*)\]\(\s*<?([^\s)>]+)>?(?:\s+"[^"\n]*")?\s*\)/y,
  '[': /\[((?:[^[\]]|\[[^[\]]*\]){1,1000})\]\(\s*<?((?:[^\s()<>]|\([^\s()]*\))+)>?(?:\s+"[^"\n]*")?\s*\)/y,
  '<': /<((?:https?:|mailto:)[^\s<>]+)>|<br\s*\/?>/y, h: /https?:\/\/[^\s<>"'`]+/y,
  '*': /\*\*\*(?!\s)([^*]{1,4000})\*\*\*|\*\*(?![\s*])([\s\S]{1,4000}?)(?<!\s)\*\*(?!\*(?!\*))|\*(?![\s*])((?:[^*]|\*\*[^*]{1,1000}\*\*){1,2000})\*(?!\*)/y,
  _: /__(?![\s_])([^_]{1,4000})__(?!\w)|_(?![\s_])([^_]{1,2000})_(?!\w)/y, '~': /~~(?!\s)([^~]{1,4000})~~/y,
};

function inline(text, into, depth = 0) {
  let plain = '';
  const put = (n) => { if (plain) into.append(plain); plain = ''; into.append(n); };
  const nest = (tag, inner) => (depth > 8 ? el(tag, '', inner) : inline(inner, el(tag), depth + 1));
  for (let i = 0; i < text.length;) {
    const c = text[i];
    if (c === '\n') { plain = plain.replace(/[ \\]+$/, ''); put(el('br')); i++; continue; }
    const re = INLINE[c], wordBefore = i > 0 && /\w/.test(text[i - 1]);
    if (!re || ((c === '_' || c === 'h') && wordBefore)) { plain += c; i++; continue; }
    re.lastIndex = i;
    const m = re.exec(text);
    // A run of ticks that nothing closes is text as a whole, or its tail would open a span.
    if (!m) { const run = c === '`' ? /`+/y : null; if (run) { run.lastIndex = i; plain += run.exec(text)[0]; i = run.lastIndex; } else { plain += c; i++; } continue; }
    let length = m[0].length;
    if (c === '`') put(el('code', '', m[2].replace(/\n/g, ' ').replace(/^ (.*[^ ].*) $/, '$1')));
    else if (c === '\\') { if (m[3]) plain += m[3]; else put(mathNode(m[1] || m[2], !!m[2])); }
    else if (c === '$') put(mathNode(m[1] || m[2], !!m[1]));
    // A picture is never fetched: it shows as a link to it.
    else if (c === '!') put(linkNode(m[2], m[1] || m[2]));
    else if (c === '[') put(linkNode(m[2], null, m[1], depth));
    else if (c === '<') put(m[1] ? linkNode(m[1], m[1]) : el('br'));
    else if (c === 'h') {
      let url = m[0].replace(/[.,;:!?*_~]+$/, '');
      while (url.endsWith(')') && url.split(')').length > url.split('(').length) url = url.slice(0, -1);
      length = url.length;
      put(linkNode(url, url));
    } else if (c === '*') put(m[1] ? (() => { const b = el('strong'); b.append(nest('em', m[1])); return b; })() : nest(m[2] ? 'strong' : 'em', m[2] || m[3]));
    else if (c === '_') put(nest(m[1] ? 'strong' : 'em', m[1] || m[2]));
    else put(nest('del', m[1]));
    i += length;
  }
  if (plain) into.append(plain);
  return into;
}

// Only web and mail addresses become links; any other scheme stays text.
function linkNode(url, label, rich, depth = 0) {
  const safe = /^(?:https?:|mailto:)/i.test(url), a = el(safe ? 'a' : 'span');
  if (safe) { a.href = url; a.target = '_blank'; a.rel = 'noopener noreferrer'; }
  if (rich && depth < 8) inline(rich, a, 8); else a.textContent = label || rich;
  return a;
}

// ---- Code. ------------------------------------------------------------------------------------
const EXTENSIONS = { 'javascript': 'js', typescript: 'ts', python: 'py', bash: 'sh', shell: 'sh', powershell: 'ps1', csharp: 'cs', ruby: 'rb', rust: 'rs', kotlin: 'kt',
  markdown: 'md', yaml: 'yml', plaintext: 'txt', text: 'txt', 'c++': 'cpp', golang: 'go', perl: 'pl', haskell: 'hs' };
const KEYWORDS = new Set(('abstract and as assert async await auto bool boolean break byte case catch char class const constexpr continue def default defer del delete do done double elif else ' +
  'end enum esac except export extends extern false False fi final finally float fn for from func function global go goto if impl implements import in include inline instanceof int interface is ' +
  'lambda let local long loop match mod module mut namespace new nil None not null nullptr operator or override package pass private protected pub public raise readonly ref return self short signed ' +
  'sizeof static string struct super switch template then this throw throws trait true True try type typedef typename typeof union unsafe unsigned use using val var virtual void volatile when where ' +
  'while with yield select insert update delete create table join on group by order limit values into set').split(' '));
const HASH_COMMENTS = /^(?:py|python|sh|bash|shell|zsh|rb|ruby|ya?ml|toml|perl|pl|r|make|makefile|dockerfile|cmake|ps1|powershell|ini|conf)$/i;

function highlight(code, lang, into) {
  if (!lang || code.length > 60000 || /^(?:text|txt|plaintext|md|markdown|console|diff|output)$/i.test(lang)) { into.textContent = code; return; }
  const markup = /^(?:html|xml|svg|vue)$/i.test(lang);
  const comment = markup ? '<!--[\\s\\S]*?(?:-->|$)' : HASH_COMMENTS.test(lang) ? '#[^\\n]*' : /^(?:sql|lua|haskell|hs)$/i.test(lang) ? '--[^\\n]*' : '\\/\\/[^\\n]*|\\/\\*[\\s\\S]*?(?:\\*\\/|$)';
  const re = new RegExp('(' + comment + ')|("""[\\s\\S]*?(?:"""|$)|"(?:[^"\\\\\\n]|\\\\.)*"|\'(?:[^\'\\\\\\n]|\\\\.)*\'|`(?:[^`\\\\]|\\\\[\\s\\S])*`)|' +
    (markup ? '(<\\/?[\\w:-]+|\\/?>)' : '(@?[A-Za-z_$][\\w$]*)') + '|(\\b\\d[\\w.]*)', 'g');
  let at = 0;
  for (const m of code.matchAll(re)) {
    const sql = /^sql$/i.test(lang), cls = m[1] ? 'c' : m[2] ? 's' : m[4] ? 'n' : markup || KEYWORDS.has(sql ? m[3].toLowerCase() : m[3]) ? 'k' : code[m.index + m[0].length] === '(' ? 'f' : '';
    if (!cls) continue;
    if (m.index > at) into.append(code.slice(at, m.index));
    into.append(el('span', 'hl-' + cls, m[0]));
    at = m.index + m[0].length;
  }
  into.append(code.slice(at));
}

// Whether a block is a page that can run. Only once it is whole: half a page would run as a broken
// one. Models name the language loosely, so what the code starts with counts too.
function runnable(block) {
  return block.type === 'code' && !block.open && (/^(x?html?|svg)$/i.test(block.lang) || /^\s*<(!doctype html|html|svg)\b/i.test(block.code));
}
const FOLD_LINES = 24;
function playButton(code) {
  const play = el('button', 'play', '▶ Preview');
  play.type = 'button'; play.title = 'Run this page here, shut off from your chats and the internet';
  play.addEventListener('click', () => showPreview(code));
  return play;
}
// The node stays while its code is being written, and redraw() gives it more: a new one each time
// would drop the reader's place and end their drag.
function codeNode(block) {
  const box = el('div', 'code'), head = el('div', 'code-head'), pre = el('pre'), more = el('button', 'more');
  const copy = el('button', 'copy', 'Copy'), save = el('button', 'copy', 'Save');
  let lang = '', lines = 0, was = 0, held = false, goal = 0, moved = 0;
  copy.type = save.type = more.type = 'button';
  copy.title = 'Copy this code'; save.title = 'Save this code as a file';
  copy.addEventListener('click', () => copyText(block.code, copy));
  save.addEventListener('click', () => saveFile('code.' + (EXTENSIONS[lang.toLowerCase()] || (/^\w{1,5}$/.test(lang) ? lang.toLowerCase() : 'txt')), block.code + '\n', 'text/plain'));
  const fold = (on) => { box.classList.toggle('folded', on); more.textContent = on ? 'Show all ' + nf0.format(lines) + ' lines' : 'Show less'; more.setAttribute('aria-expanded', String(!on)); };
  more.addEventListener('click', () => {
    fold(!box.classList.contains('folded'));
    if (box.classList.contains('folded')) box.scrollIntoView({ block: 'nearest' });   // or the page is left far below it
  });
  // Any move up lets go of the newest line; coming back to the end follows it again. The end moves
  // off while a flick is on its way there, so what counts is where it was when that move began.
  pre.addEventListener('scroll', () => {
    const at = pre.scrollTop, end = pre.scrollHeight - pre.clientHeight, now = Date.now();
    if (at < was) { held = end - at > 1; moved = 0; }
    else if (at > was) { if (now - moved > 200) goal = end; moved = now; if (at > goal - 60) held = false; }
    was = at;
  });
  pre.tabIndex = 0;
  box.append(head, pre);
  box.redraw = (next) => {
    const code = el('code');
    block = next; lang = block.lang.replace(/[^\w+#.-]/g, '').slice(0, 20); lines = block.code.split('\n').length;
    // Long code is folded to its first lines, so the words around it stay in reach.
    const long = lines > FOLD_LINES;
    box.classList.toggle('open', block.open);
    fold(long);
    head.replaceChildren(el('span', '', (lang || 'text') + (long ? ' · ' + nf0.format(lines) + ' lines' : '')));
    if (runnable(block)) {
      const play = playButton(block.code);
      play.classList.add('copy'); head.append(play);
    }
    head.append(copy, save);
    highlight(block.code, lang, code);
    pre.replaceChildren(code);
    if (long && box.lastChild !== more) box.append(more);
    if (!block.open) box.follow(false);
  };
  // Shows the newest line, or the first ones once nothing more is coming. While the reader is
  // elsewhere the position is left alone: setting it, even to what it is, ends a scroll under way.
  box.follow = (live) => {
    if (live && held) return;
    pre.scrollTop = live ? pre.scrollHeight : 0;
    was = pre.scrollTop; held = false;
  };
  box.redraw(block);
  return box;
}

// ---- Formulas: the everyday part of TeX, as MathML. What it does not know stays as written. ----
const TEX = {
  alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', epsilon: 'ϵ', varepsilon: 'ε', zeta: 'ζ', eta: 'η', theta: 'θ', vartheta: 'ϑ', iota: 'ι', kappa: 'κ', lambda: 'λ', mu: 'μ', nu: 'ν', xi: 'ξ',
  pi: 'π', rho: 'ρ', sigma: 'σ', tau: 'τ', upsilon: 'υ', phi: 'ϕ', varphi: 'φ', chi: 'χ', psi: 'ψ', omega: 'ω', Gamma: 'Γ', Delta: 'Δ', Theta: 'Θ', Lambda: 'Λ', Xi: 'Ξ', Pi: 'Π', Sigma: 'Σ',
  Phi: 'Φ', Psi: 'Ψ', Omega: 'Ω', infty: '∞', partial: '∂', nabla: '∇', hbar: 'ℏ', ell: 'ℓ', emptyset: '∅', varnothing: '∅', Re: 'ℜ', Im: 'ℑ', aleph: 'ℵ', degree: '°', prime: '′',
};
const TEX_OPS = {
  times: '×', cdot: '⋅', div: '÷', pm: '±', mp: '∓', ast: '∗', star: '⋆', circ: '∘', bullet: '∙', oplus: '⊕', otimes: '⊗', leq: '≤', le: '≤', geq: '≥', ge: '≥', neq: '≠', ne: '≠', approx: '≈', equiv: '≡',
  sim: '∼', simeq: '≃', cong: '≅', propto: '∝', ll: '≪', gg: '≫', in: '∈', notin: '∉', ni: '∋', subset: '⊂', subseteq: '⊆', supset: '⊃', supseteq: '⊇', cup: '∪', cap: '∩', setminus: '∖', forall: '∀',
  exists: '∃', neg: '¬', lnot: '¬', land: '∧', wedge: '∧', lor: '∨', vee: '∨', to: '→', rightarrow: '→', leftarrow: '←', gets: '←', leftrightarrow: '↔', Rightarrow: '⇒', implies: '⟹', Leftarrow: '⇐',
  Leftrightarrow: '⇔', iff: '⟺', mapsto: '↦', uparrow: '↑', downarrow: '↓', ldots: '…', dots: '…', cdots: '⋯', vdots: '⋮', ddots: '⋱', mid: '∣', nmid: '∤', parallel: '∥', perp: '⊥', angle: '∠',
  langle: '⟨', rangle: '⟩', lfloor: '⌊', rfloor: '⌋', lceil: '⌈', rceil: '⌉', vert: '|', Vert: '‖', lvert: '|', rvert: '|', lVert: '‖', rVert: '‖', therefore: '∴', because: '∵', colon: ':', models: '⊨', vdash: '⊢',
  sum: '∑', prod: '∏', int: '∫', iint: '∬', iiint: '∭', oint: '∮', bigcup: '⋃', bigcap: '⋂', '{': '{', '}': '}', '|': '‖', '%': '%', '&': '&', $: '$', '#': '#', _: '_',
};
const TEX_LIMITS = new Set(['sum', 'prod', 'bigcup', 'bigcap', 'lim', 'max', 'min', 'sup', 'inf', 'argmax', 'argmin', 'limsup', 'liminf']);
const TEX_NAMES = new Set(('sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh log ln lg exp det dim ker deg gcd Pr arg ' + [...TEX_LIMITS].slice(4).join(' ')).split(' '));
const TEX_SPACES = { ',': 0.17, ':': 0.22, ';': 0.28, ' ': 0.25, '!': -0.17, quad: 1, qquad: 2, thinspace: 0.17 };
const TEX_ACCENTS = { hat: '^', widehat: '^', bar: '¯', overline: '¯', vec: '→', tilde: '~', widetilde: '~', dot: '˙', ddot: '¨', underline: '_', overbrace: '⏞', underbrace: '⏟' };
const TEX_FENCES = { pmatrix: '()', bmatrix: '[]', Bmatrix: '{}', vmatrix: '||', Vmatrix: '‖‖', cases: '{ ', matrix: '  ', smallmatrix: '  ', aligned: '  ', align: '  ', 'align*': '  ', gathered: '  ', array: '  ', split: '  ' };
const TEX_LETTERS = { mathbb: 'double-struck', mathcal: 'script', mathbf: 'bold', boldsymbol: 'bold', bm: 'bold', mathrm: 'normal', mathit: 'italic', mathsf: 'sans-serif', mathfrak: 'fraktur', mathscr: 'script' };

function mathNode(tex, display) {
  const ns = $('mathml').namespaceURI;
  const make = (tag, ...kids) => { const n = document.createElementNS(ns, tag); n.append(...kids); return n; };
  const tokens = tex.match(/\\[a-zA-Z]+|\\[\s\S]|\d+(?:\.\d+)?|\s+|[\s\S]/g) || [];
  let at = 0, nesting = 0;
  const bad = (why) => { throw new Error(why); };
  const skip = () => { while (at < tokens.length && !tokens[at].trim()) at++; };
  const raw = () => {   // the characters of {...}, for text and names
    skip();
    if (tokens[at] !== '{') return tokens[at++] || '';
    let depth = 0, s = '';
    for (; at < tokens.length; at++) {
      const t = tokens[at];
      if (t === '{' && depth++ === 0) continue;
      if (t === '}' && --depth === 0) { at++; return s; }
      s += /^\\[^a-zA-Z]$/.test(t) ? t[1] : t;
    }
    return bad('open brace');
  };
  const space = (em) => { const n = make('mspace'); n.setAttribute('width', em + 'em'); return n; };
  const fence = (c) => { const n = make('mo', c === '.' ? '' : c); n.setAttribute('stretchy', 'true'); return n; };
  const delimiter = () => { skip(); const t = tokens[at++] || bad('no delimiter'); return t[0] !== '\\' ? t : TEX_OPS[t.slice(1)] || bad(t); };
  const group = () => { skip(); if (tokens[at] !== '{') return atom() || bad('missing part'); at++; const r = row('}'); at++; return r; };
  // Reads up to `stop` and leaves it unread.
  function row(...stop) {
    if (++nesting > 60) bad('too deep');
    const out = [];
    for (;;) {
      skip();
      if (at >= tokens.length) { if (stop.length) bad('unfinished'); break; }
      if (stop.includes(tokens[at])) break;
      const limits = display && TEX_LIMITS.has(tokens[at].slice(1)), name = tokens[at];
      let base = name === '^' || name === '_' ? make('mrow') : atom(), low = null, high = null;
      if (!base) continue;
      for (skip(); tokens[at] === '^' || tokens[at] === '_' || tokens[at] === "'"; skip()) {
        const t = tokens[at++];
        if (t === '_') low = low ? bad('two subscripts') : group();
        else if (t === '^') high = high ? bad('two superscripts') : group();
        else { let n = 1; while (tokens[at] === "'") { n++; at++; } high = make('mo', '′'.repeat(n)); }
      }
      if (low || high) base = make(low && high ? (limits ? 'munderover' : 'msubsup') : low ? (limits ? 'munder' : 'msub') : limits ? 'mover' : 'msup', base, ...[low, high].filter(Boolean));
      out.push(base);
    }
    nesting--;
    return out.length === 1 ? out[0] : make('mrow', ...out);
  }
  function atom() {
    const t = tokens[at++];
    if (t === undefined) return bad('missing part');
    if (t === '{') { const r = row('}'); at++; return r; }
    if (t === '}' || t === '&') return bad('stray ' + t);
    if (t === '~') return space(0.25);
    // Brackets grow with what they hold only after \left and \right.
    if ('()[]|/'.includes(t)) { const n = make('mo', t); n.setAttribute('stretchy', 'false'); return n; }
    if (t[0] !== '\\') return make(/\d/.test(t) ? 'mn' : /[\p{L}]/u.test(t) ? 'mi' : 'mo', t === '-' ? '−' : t === '*' ? '∗' : t);
    const c = t.slice(1);
    if (c in TEX_SPACES || c === '\n') return space(TEX_SPACES[c] || 0.25);
    if (c in TEX) return make('mi', TEX[c]);
    if (c in TEX_OPS) return make('mo', TEX_OPS[c]);
    if (TEX_NAMES.has(c)) return make(TEX_LIMITS.has(c) ? 'mo' : 'mi', c);
    if (c in TEX_ACCENTS) {
      const under = c.startsWith('under'), n = make(under ? 'munder' : 'mover', group(), fence(TEX_ACCENTS[c]));
      n.setAttribute(under ? 'accentunder' : 'accent', 'true');
      return n;
    }
    if (c in TEX_LETTERS) { const n = make('mstyle', group()); n.setAttribute('class', 'tex-' + TEX_LETTERS[c]); return n; }
    switch (c) {
    case 'frac': case 'dfrac': case 'tfrac': case 'cfrac': return make('mfrac', group(), group());
    case 'binom': { const f = make('mfrac', group(), group()); f.setAttribute('linethickness', '0'); return make('mrow', fence('('), f, fence(')')); }
    case 'sqrt': {
      skip();
      if (tokens[at] !== '[') return make('msqrt', group());
      at++;
      const index = row(']'); at++;
      return make('mroot', group(), index);
    }
    case 'text': case 'textbf': case 'textit': case 'textrm': case 'mbox': return make('mtext', raw().replace(/^ | $/g, '\u00a0'));
    case 'operatorname': { skip(); if (tokens[at] === '*') at++; return make('mi', raw().replace(/\\/g, '')); }
    case 'boxed': { const n = make('mrow', group()); n.setAttribute('class', 'tex-boxed'); return n; }
    case 'displaystyle': case 'textstyle': case 'limits': case 'nolimits': case 'big': case 'Big': case 'bigg': case 'Bigg': case 'bigl': case 'bigr': case 'Bigl': case 'Bigr': return null;
    case 'tag': raw(); return null;
    case 'left': {
      const open = fence(delimiter()), parts = [open];
      for (;;) { parts.push(row('\\right', '\\middle')); if (tokens[at++] === '\\right') break; parts.push(fence(delimiter())); }
      return make('mrow', ...parts, fence(delimiter()));
    }
    case 'begin': {
      const kind = raw(), end = '\\end', fences = TEX_FENCES[kind] || bad(kind), table = make('mtable');
      if (kind === 'array') raw();
      for (let more = true; more;) {
        const tr = make('mtr');
        for (;;) {
          tr.append(make('mtd', row('&', '\\\\', end)));
          const stop = tokens[at++];
          if (stop === '&') continue;
          more = stop !== end;
          break;
        }
        table.append(tr);
      }
      if (raw() !== kind) bad('wrong end');
      if (/align|cases|split|array/.test(kind)) table.setAttribute('class', 'tex-left');
      if (/^(?:align|split)/.test(kind)) table.setAttribute('class', 'tex-aligned');
      return make('mrow', ...[...fences].map((f, i) => (f === ' ' ? null : i && kind === 'cases' ? null : fence(f))).flatMap((f, i) => (i ? [table, f] : [f])).filter(Boolean));
    }
    default: return bad('unknown \\' + c);
    }
  }
  try {
    const math = make('math', row());
    if (display) math.setAttribute('display', 'block');
    return math;
  } catch (e) {
    return el('code', 'tex', tex.trim());
  }
}

// The stage at the top of the live page: a small graphics card that prompts fly into and replies
// fly out of, at the speed each lane really runs. Put into the dashboard at build time.
//
// It draws on the same card it is watching, so it stays cheap: 30 frames a second while something
// moves, one a second when the server is idle, none in a background tab, and a still picture when the
// user paused it or asked their system for less motion.
//
//   stageUpdate(reading)  once per poll: {slots, total, power, temp, decode, model, now}, or null when
//                         the server did not answer
//   stageColours()        after a theme change
const MOTION_STORE = 'ninfer-dashboard-motion', BEST_STORE = 'ninfer-dashboard-best';
const READ_PER_DOT = 50, CROSSING_S = 2.4, FRAME_MS = 32, MAX_DOTS = 1600, CARD_W = 232, CARD_H = 96;
const QUIPS = ['That tickles.', 'It is a graphics card. It is doing its best.', 'Please do not pet the silicon.', 'It dreams in matrices.', 'Two fans, both of them yours.',
  'Still cheaper than a second one.', 'It would like you to know it also runs games.', 'It has read more today than most of us this year.'];
const stage = {
  lanes: [], dots: [], sparks: [], spin: 0, turn: 0, temp: 0, online: true, moving: store.get(MOTION_STORE) !== 'off',
  shown: null, total: null, totalAt: 0, perMs: 0, model: null, frame: 0, last: 0, wroteAt: 0, quip: '', quipUntil: 0, col: null, hover: null,
};
const calm = () => typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;

function stageUpdate(r) {
  const before = new Map(stage.lanes.map((l) => [l.id, l]));
  stage.online = !!r;
  if (!r) { stage.lanes = []; stage.total = stage.shown = null; stageCaption(); stageWake(); return; }
  stage.lanes = r.slots.map((s) => {
    const was = before.get(s.id), same = was && was.busy && was.req === s.request_id && stage.model === r.model, dt = same ? (r.now - was.at) / 1000 : 0;
    const per = (now, then) => (dt > 0 ? Math.max(0, (now - then) / dt) : 0);
    const busy = s.state !== 'idle', writing = same ? per(s.generated, was.generated) : 0;
    return { id: s.id, busy, state: s.state, req: s.request_id, at: r.now, generated: s.generated, done: s.prompt_done, prompt: s.prompt_tokens, speed: s.tokens_per_second,
      reading: busy && s.prompt_done < s.prompt_tokens ? (same ? per(s.prompt_done, was.done) : 0) : 0, writing: busy ? writing : 0, oweIn: same ? was.oweIn : 0, oweOut: same ? was.oweOut : 0 };
  });
  stage.power = r.power; stage.temp = r.temp;
  // The counter shows the last poll's total and counts up to this one's, so it never has to guess.
  if (r.total !== null) {
    const goesOn = stage.total !== null && stage.model === r.model && r.total >= stage.total;
    if (goesOn) { milestone(stage.total, r.total); stage.perMs = (r.total - stage.shown) / 1000; } else { stage.shown = r.total; stage.perMs = 0; }
    stage.total = r.total;
  }
  stage.model = r.model;
  record(r);
  stageCaption(); stageWake();
}

// ---- Records and milestones. -------------------------------------------------------------------
// The best writing speed this browser has seen, averaged over five seconds so a single poll cannot
// set it. A climb is announced once, when it has stopped climbing.
let best = null, climb = null, recent = [];
try { const b = JSON.parse(store.get(BEST_STORE) || 'null'); if (b && b.speed > 0) best = b; } catch (e) { /* not ours */ }
function record(r) {
  recent = r.decode > 0 ? [...recent, r.decode].slice(-5) : [];
  const speed = recent.length === 5 ? recent.reduce((a, b) => a + b, 0) / 5 : 0;
  if (speed > (best ? best.speed * 1.01 : 0)) {
    climb = { from: climb ? climb.from : best, quiet: 0 };
    best = { speed, at: r.now, model: r.model || '' };
    store.set(BEST_STORE, JSON.stringify(best));
  } else if (climb && ++climb.quiet >= 5) {
    // The first ever speed is not a record over anything.
    if (climb.from) celebrate('🏆 New top speed: ' + nf1.format(best.speed) + ' tokens/s. The old one was ' + nf1.format(climb.from.speed) + '.');
    climb = null;
  }
  $('stage-best').hidden = !best;
  if (best) $('stage-best').textContent = '🏆 Best so far ' + nf1.format(best.speed) + ' tokens/s';
}
const MILESTONES = [[1e5, 'about a whole novel'], [1e6, 'most of the Harry Potter series'], [1e7, 'a good few years of reading'], [1e8, 'more than anyone reads in a lifetime']];
function milestone(from, to) {
  const hit = MILESTONES.filter(([n]) => from < n && to >= n).pop();
  if (hit) celebrate('🎉 ' + nf0.format(hit[0]) + ' tokens written since the server started. That is ' + hit[1] + '.');
}
function celebrate(text) {
  toast(text);
  if (!stage.moving || calm()) return;
  const c = [0, 1, 2, 3, 4];
  for (let i = 0; i < 110; i++) stage.sparks.push({ x: 0, y: 0, vx: (Math.random() - 0.5) * 620, vy: -120 - Math.random() * 260, life: 1.2 + Math.random(), c: c[i % 5], r: Math.random() * 6 });
  stageWake();
}

// ---- Words. ------------------------------------------------------------------------------------
function stageCaption() {
  const busy = stage.lanes.filter((l) => l.busy), reading = busy.filter((l) => l.done < l.prompt), writing = busy.length - reading.length, say = $('stage-say');
  const many = (n, one) => (n === 1 ? 'a ' + one : n + ' ' + (one === 'reply' ? 'replies' : one + 's'));
  let text;
  if (!stage.online) text = 'Waiting for the server to answer.';
  else if (Date.now() < stage.quipUntil) text = stage.quip;
  else if (!busy.length) text = 'Asleep. Say something in Chat to wake it up.';
  else {
    const parts = [];
    if (reading.length) parts.push('reading ' + many(reading.length, 'prompt') + (reading.length === 1 ? ' of ' + nf0.format(reading[0].prompt) + ' tokens' : ''));
    if (writing) parts.push('writing ' + many(writing, 'reply'));
    text = parts.join(' and '); text = text[0].toUpperCase() + text.slice(1) + '.';
  }
  if (say.textContent !== text) say.textContent = text;
  if (!stage.moving || calm()) { stage.shown = stage.total; }
  stageTotal();
}
function stageTotal() { show('stage-total', stage.shown === null ? '-' : nf0.format(Math.floor(stage.shown))); }

// ---- Drawing. ----------------------------------------------------------------------------------
function stageColours() {
  const css = getComputedStyle(document.documentElement), c = (n) => css.getPropertyValue(n).trim() || '#888';
  stage.col = { write: c('--bar-write'), read: c('--bar-read'), text: c('--text'), soft: c('--text-2'), edge: c('--border'), raised: c('--raised'), surface: c('--surface'), accent: c('--accent'), hot: c('--critical'), warm: c('--warning'), good: c('--good') };
  stageWake();
}
const needsFrames = () => stage.moving && !calm() && (stage.lanes.some((l) => l.busy) || stage.dots.length || stage.sparks.length || stage.turn > 0.02 || stage.shown !== stage.total);
function stageWake() {
  if (document.hidden || stage.frame) return;
  stage.last = 0;
  stage.frame = requestAnimationFrame(stageFrame);
}
function stageFrame(t) {
  stage.frame = 0;
  if (document.hidden) return;
  if (stage.last && t - stage.last < FRAME_MS - 4) { stage.frame = requestAnimationFrame(stageFrame); return; }
  const dt = stage.last ? Math.min(0.1, (t - stage.last) / 1000) : 0;
  stage.last = t;
  drawStage(dt, t);
  if (needsFrames()) stage.frame = requestAnimationFrame(stageFrame);
}

const laneY = (i, h) => h / 2 + (i - (stage.lanes.length - 1) / 2) * Math.min(26, (h - 24) / Math.max(1, stage.lanes.length));
function drawStage(dt, t) {
  const canvas = $('stage'), w = canvas.clientWidth, h = canvas.clientHeight, ratio = Math.min(2, window.devicePixelRatio || 1);
  if (!w || !h) return;
  if (!stage.col) { stageColours(); }
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) { canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio); }
  const g = canvas.getContext('2d'), c = stage.col, cx = w / 2, cy = h / 2, cardW = Math.min(CARD_W, w * 0.5), k = cardW / CARD_W, cardH = CARD_H * k, side = cx - cardW / 2, moving = stage.moving && !calm();
  g.setTransform(ratio, 0, 0, ratio, 0, 0); g.clearRect(0, 0, w, h);

  // Lanes: a rail to the card and one away from it.
  stage.lanes.forEach((l, i) => {
    const y = laneY(i, h), into = cy + (y - cy) * 0.62;
    g.strokeStyle = l.id === stage.hover ? c.accent : c.edge; g.lineWidth = 1;
    for (const right of [0, 1]) {
      // With the motion off, a thick rail says what the dots would.
      const live = l.busy && !moving && (right ? l.done >= l.prompt : l.done < l.prompt);
      g.lineWidth = live ? 3 : 1; if (live) g.strokeStyle = right ? c.write : c.read;
      g.beginPath(); rail(g, right ? w : 0, y, right ? cx + cardW / 2 : side, into); g.stroke();
      if (live) g.strokeStyle = c.edge;
    }
    if (dt && l.busy && stage.dots.length < MAX_DOTS) {
      l.oweIn += l.reading * dt / READ_PER_DOT; l.oweOut += l.writing * dt;
      for (; l.oweIn >= 1; l.oweIn--) stage.dots.push({ lane: l.id, right: 0, at: -Math.random() * dt / CROSSING_S, off: (Math.random() - 0.5) * 9 });
      for (; l.oweOut >= 1; l.oweOut--) stage.dots.push({ lane: l.id, right: 1, at: -Math.random() * dt / CROSSING_S, off: (Math.random() - 0.5) * 9 });
    }
  });
  const index = new Map(stage.lanes.map((l, i) => [l.id, i]));
  stage.dots = stage.dots.filter((d) => {
    d.at += dt / CROSSING_S;
    if (d.at >= 1 || !index.has(d.lane)) return false;
    if (d.at < 0) return true;
    const y = laneY(index.get(d.lane), h), into = cy + (y - cy) * 0.62, near = d.right ? 1 - d.at : d.at, x = d.right ? cx + cardW / 2 + d.at * (w - cx - cardW / 2) : d.at * side;
    const bend = ease(near), py = y + (into - y) * bend + d.off * (1 - bend * 0.7);
    g.globalAlpha = Math.min(1, Math.min(d.at, 1 - d.at) * 9); g.fillStyle = d.right ? c.write : c.read;
    g.fillRect(x - 1.5, py - 1.5, 3, 3);
    return true;
  });
  g.globalAlpha = 1;

  // What each busy lane is doing, in words at its own end.
  g.font = '600 11px ' + getFont(); g.textBaseline = 'middle';
  if (stage.lanes.length <= 8 && w > 560) stage.lanes.forEach((l, i) => {
    if (!l.busy) return;
    const y = laneY(i, h), reading = l.done < l.prompt, label = reading ? nf0.format(100 * l.done / Math.max(1, l.prompt)) + '% read' : l.speed > 0 ? nf0.format(l.speed) + '/s' : 'starting';
    const tw = g.measureText(label).width, x = reading ? 10 : w - 10 - tw;
    g.fillStyle = c.surface; g.fillRect(x - 5, y - 8, tw + 10, 16); g.fillStyle = c.text; g.fillText(label, x, y + 0.5);
  });

  drawCard(g, cx, cy, k, dt, t, moving);

  for (const s of stage.sparks) { s.life -= dt; s.vy += 520 * dt; s.x += s.vx * dt; s.y += s.vy * dt; }
  stage.sparks = moving ? stage.sparks.filter((s) => s.life > 0 && cy + s.y < h + 20) : [];
  for (const s of stage.sparks) {
    g.save(); g.translate(cx + s.x, cy + s.y); g.rotate(s.r + s.life * 5); g.globalAlpha = Math.min(1, s.life * 2);
    g.fillStyle = [c.accent, c.write, c.read, c.warm, c.good][s.c]; g.fillRect(-4, -2, 8, 4); g.restore();
  }

  if (moving && stage.shown !== null && stage.shown !== stage.total) {
    stage.shown = stage.perMs > 0 ? Math.min(stage.total, stage.shown + stage.perMs * dt * 1000) : stage.total;
    if (t - stage.wroteAt > 90 || stage.shown === stage.total) { stage.wroteAt = t; stageTotal(); }
  }
}
const ease = (x) => { const u = Math.max(0, Math.min(1, (x - 0.55) / 0.45)); return u * u * (3 - 2 * u); };
function rail(g, x0, y0, x1, y1) { g.moveTo(x0, y0); for (let i = 1; i <= 16; i++) g.lineTo(x0 + (x1 - x0) * i / 16, y0 + (y1 - y0) * ease(i / 16)); }
const getFont = () => 'ui-monospace, Consolas, monospace';

// The card: its fans are its eyes. They turn with the power it draws, and close when it is idle.
function drawCard(g, cx, cy, k, dt, t, moving) {
  const c = stage.col, busy = stage.lanes.some((l) => l.busy), W = CARD_W, H = CARD_H;
  const want = !stage.online || !busy ? 0 : 0.35 + Math.min(1, (stage.power || 150) / 350);
  stage.turn += (want - stage.turn) * Math.min(1, dt * 2.5); if (!moving) stage.turn = want;
  stage.spin += stage.turn * dt * 17;
  g.save(); g.translate(cx, cy); g.scale(k, k);
  const glow = stage.temp >= 83 ? c.hot : stage.temp >= 75 ? c.warm : c.accent;
  if (busy) { g.globalAlpha = 0.12 + 0.1 * stage.turn; g.fillStyle = glow; box(g, -W / 2 - 7, -H / 2 - 7, W + 14, H + 14, 16); g.fill(); g.globalAlpha = 1; }
  g.fillStyle = c.raised; g.strokeStyle = busy ? glow : c.soft; g.lineWidth = 2;
  g.fillStyle = c.warm; for (let i = 0; i < 15; i++) g.fillRect(-W / 2 + 46 + i * 6, H / 2, 4, 8);   // the connector
  g.fillStyle = c.raised;
  box(g, -W / 2, -H / 2, W, H, 10); g.fill(); g.stroke();
  g.fillStyle = busy ? glow : c.edge; g.fillRect(-W / 2 + 18, -H / 2 + 6, W - 36, 3);  // the light strip
  for (const side of [-1, 1]) {
    g.save(); g.translate(side * 60, 4);
    g.fillStyle = c.surface; g.strokeStyle = c.edge; g.lineWidth = 2; g.beginPath(); g.arc(0, 0, 32, 0, 2 * Math.PI); g.fill(); g.stroke();
    if (!busy && stage.turn < 0.06) {
      g.strokeStyle = c.soft; g.lineWidth = 3; g.lineCap = 'round'; g.beginPath(); g.arc(0, -6, 15, 0.2 * Math.PI, 0.8 * Math.PI); g.stroke();
    } else {
      g.rotate(stage.spin * side); g.fillStyle = c.soft; g.globalAlpha = 0.75;
      for (let i = 0; i < 7; i++) { g.rotate(2 * Math.PI / 7); g.beginPath(); g.moveTo(5, -3); g.quadraticCurveTo(18, -11, 29, -3); g.quadraticCurveTo(18, 1, 5, 4); g.fill(); }
      g.globalAlpha = 1; g.fillStyle = glow; g.beginPath(); g.arc(0, 0, 7, 0, 2 * Math.PI); g.fill();
    }
    g.restore();
  }
  g.strokeStyle = c.soft; g.lineWidth = 3; g.lineCap = 'round'; g.beginPath();      // and a mouth
  if (!stage.online) { g.moveTo(-9, 20); g.lineTo(9, 20); } else if (busy) g.arc(0, 12, 11, 0.15 * Math.PI, 0.85 * Math.PI); else g.arc(0, 20, 4, 0, 2 * Math.PI);
  g.stroke();
  if (!busy && stage.online) {
    const step = moving ? Math.floor(Date.now() / 1000) % 3 : 2;
    g.fillStyle = c.soft; g.textBaseline = 'alphabetic';
    for (let i = 0; i <= step; i++) { g.font = '700 ' + (13 + i * 5) + 'px ' + getFont(); g.fillText('z', W / 2 + 8 + i * 13, -H / 2 + 14 - i * 11); }
  }
  g.restore();
}
function box(g, x, y, w, h, r) { g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r); g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath(); }

// ---- Pointing and clicking. --------------------------------------------------------------------
function stageHit(e) {
  const w = $('stage').clientWidth, h = $('stage').clientHeight, half = Math.min(CARD_W, w * 0.5) / 2;
  if (Math.abs(e.offsetX - w / 2) < half && Math.abs(e.offsetY - h / 2) < half * CARD_H / CARD_W) return 'card';
  const i = stage.lanes.findIndex((_, n) => Math.abs(laneY(n, h) - e.offsetY) < Math.min(13, (h - 24) / Math.max(1, stage.lanes.length) / 2));
  return i < 0 ? null : stage.lanes[i];
}
$('stage').addEventListener('mousemove', (e) => {
  const hit = stageHit(e), tip = $('stage-tip'), l = hit && hit !== 'card' ? hit : null;
  $('stage').style.cursor = hit ? 'pointer' : 'default';
  if (stage.hover !== (l ? l.id : null)) { stage.hover = l ? l.id : null; stageWake(); }
  tip.style.display = l ? 'block' : 'none';
  if (!l) return;
  tip.textContent = 'Lane ' + l.id + ': ' + (!l.busy ? 'free, ready for the next request' : l.done < l.prompt ? 'reading #' + l.req + ', ' + nf0.format(l.done) + ' of ' + nf0.format(l.prompt) + ' tokens'
    : 'writing #' + l.req + ', ' + nf0.format(l.generated) + ' tokens so far') + '. Click for details';
  tip.style.left = Math.max(0, Math.min(e.offsetX + 12, $('stage').clientWidth - tip.offsetWidth)) + 'px'; tip.style.top = Math.max(0, e.offsetY - 28) + 'px';
});
$('stage').addEventListener('mouseleave', () => { stage.hover = null; $('stage-tip').style.display = 'none'; stageWake(); });
$('stage').addEventListener('click', (e) => {
  const hit = stageHit(e);
  if (hit === 'card') { stage.quip = QUIPS[Math.floor(Math.random() * QUIPS.length)]; stage.quipUntil = Date.now() + 4000; stageCaption(); } else if (hit) selectLane(hit.id);
});
function renderMotion() {
  $('stage-motion').textContent = stage.moving ? 'Pause animation' : 'Play animation';
  $('stage-motion').hidden = calm();
}
$('stage-motion').addEventListener('click', () => { stage.moving = !stage.moving; store.set(MOTION_STORE, stage.moving ? 'on' : 'off'); stage.dots = []; renderMotion(); stageCaption(); stageWake(); });
renderMotion();

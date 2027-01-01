#!/usr/bin/env node
// Record the README's pictures of the browser pages from a running server:
//
//   docs/assets/live-gpu.gif    the card at the top of the live page while it serves four requests
//   docs/assets/chat.png        the chat page beside a page the model wrote
//
// Unlike render_demo.mjs this is a recording: the speeds and counts are the server's own, in real time.
// It sends its own prompts, so use a server nobody else is using, with at least four lanes and no key:
//
//   NINFER_CONCURRENCY=4 scripts/run.sh qwen38-27b
//   cd tools/docs && npm install --no-save playwright-core
//   node tools/docs/record_pages.mjs                    # --server http://127.0.0.1:8080, --only gif|chat
//
// Needs Node 18+, ffmpeg and Google Chrome (or Chromium). On the shared RTX 3090, hold the GPU lock for the server.
import { spawnSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '..', '..');
const SECONDS = 13, GIF_FPS = 15, WIDTH = 840;

function option(name, fallback) {
  const i = process.argv.indexOf(name);
  return i >= 0 ? process.argv[i + 1] : fallback;
}
const server = option('--server', 'http://127.0.0.1:8080').replace(/\/$/, '');
const only = option('--only', null);
const outDir = resolve(option('--out-dir', join(root, 'docs', 'assets')));
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

function loadPlaywright() {
  for (const base of [here, process.cwd()]) {
    try { return createRequire(join(base, 'noop.js'))('playwright-core'); } catch { /* try the next place */ }
  }
  console.error('playwright-core is not installed: run `cd tools/docs && npm install --no-save playwright-core`');
  process.exit(1);
}
function ffmpeg(...args) {
  const result = spawnSync('ffmpeg', ['-y', ...args], { stdio: ['ignore', 'ignore', 'pipe'] });
  if (result.status !== 0) { throw new Error(`ffmpeg failed:\n${result.stderr}`); }
}
const model = (await (await fetch(server + '/v1/models')).json()).data[0].id;
async function ask(content, maxTokens, signal) {
  const answer = await fetch(server + '/v1/chat/completions', {
    method: 'POST', headers: { 'content-type': 'application/json' }, signal,
    body: JSON.stringify({ model, messages: [{ role: 'user', content }], max_tokens: maxTokens, temperature: 0, chat_template_kwargs: { enable_thinking: false } }),
  });
  const text = await answer.text();
  if (!answer.ok) { throw new Error(`${answer.status}: ${text}`); }
}

async function recordCard(browser) {
  const scratch = mkdtempSync(join(tmpdir(), 'ninfer-pages-'));
  const context = await browser.newContext({ viewport: { width: WIDTH, height: 236 }, deviceScaleFactor: 1, colorScheme: 'dark' });
  const page = await context.newPage();
  await page.goto(server + '/dashboard');
  // The card alone, filling the picture; what it draws is untouched.
  await page.addStyleTag({ content: `body { margin: 0 !important; padding: 0 !important; max-width: none !important; overflow: hidden; }
    .stage-box { position: fixed !important; inset: 0; z-index: 99; margin: 0 !important; border: 0 !important; padding: 14px 18px !important; }
    .stage-box a, .stage-box button, #stage-best { display: none !important; }` });
  await sleep(2500);
  const cdp = await context.newCDPSession(page), frames = [];
  cdp.on('Page.screencastFrame', ({ data, metadata, sessionId }) => {
    frames.push({ data, at: metadata.timestamp });
    cdp.send('Page.screencastFrameAck', { sessionId }).catch(() => {});
  });
  await cdp.send('Page.startScreencast', { format: 'png', everyNthFrame: 1 });
  const stop = new AbortController();
  const long = 'Summarise this manual in ten bullet points.\n\n' + readFileSync(join(root, 'docs', 'serving.md'), 'utf8').slice(0, 24000);
  const prompts = [
    [1200, 'Write a Python class for an LRU cache with type hints, docstrings and a full set of unit tests.'],
    [2100, long],
    [2900, 'Write a JavaScript module that parses CSV files, with quoting, streaming and tests.'],
    [3800, 'Explain how a graphics card draws a triangle, step by step.'],
  ];
  const sent = prompts.map(([wait, text]) => sleep(wait).then(() => ask(text, 4000, stop.signal)).catch((e) => { if (!stop.signal.aborted) throw e; }));
  await Promise.race([sleep(SECONDS * 1000), Promise.all(sent)]);
  await cdp.send('Page.stopScreencast');
  stop.abort();
  await Promise.all(sent);
  await context.close();

  const list = ['ffconcat version 1.0'];
  frames.forEach((frame, i) => {
    writeFileSync(join(scratch, `f${i}.png`), Buffer.from(frame.data, 'base64'));
    const next = frames[i + 1];
    list.push(`file f${i}.png`, `duration ${Math.max(0.001, next ? next.at - frame.at : 1 / GIF_FPS).toFixed(4)}`);
  });
  writeFileSync(join(scratch, 'list.txt'), list.join('\n') + '\n');
  const gif = join(outDir, 'live-gpu.gif');
  ffmpeg('-f', 'concat', '-safe', '0', '-i', join(scratch, 'list.txt'), '-filter_complex',
    `fps=${GIF_FPS},split[a][b];[a]palettegen=max_colors=64:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle`, '-loop', '0', gif);
  rmSync(scratch, { recursive: true, force: true });
  console.log(`${frames.length} frames over ${(frames.at(-1).at - frames[0].at).toFixed(1)} s`);
  return gif;
}

// A browser of its own at a real 150% scale: Playwright's emulated one does not reach the preview's sandboxed frame.
async function pictureChat() {
  const browser = await launch('--force-device-scale-factor=1.5', '--window-size=1280,860');
  const context = await browser.newContext({ viewport: null, colorScheme: 'dark' });
  const page = await context.newPage();
  await page.goto(server + '/chat');
  await page.selectOption('#effort', 'none');
  await page.fill('#text', 'Make a little space game in one HTML file: a ship at the bottom that moves with the mouse and shoots by itself, colourful aliens, stars, a score. Let it play itself until the mouse moves, with no way to lose. Fill the whole window, use no outside fonts or files, and keep the code short.');
  await page.keyboard.press('Enter');
  const preview = page.locator('button.play').first();
  await preview.waitFor({ timeout: 60000 });
  await sleep(1000);
  await preview.click();
  // A game has quiet moments: keep the busiest of a few shots, which is the one that compresses worst.
  let shot = Buffer.alloc(0);
  for (let i = 0; i < 8; i++) {
    await sleep(1300);
    const next = await page.screenshot();
    if (next.length > shot.length) { shot = next; }
  }
  const png = join(outDir, 'chat.png');
  writeFileSync(png, shot);
  await browser.close();
  return png;
}

const { chromium } = loadPlaywright();
mkdirSync(outDir, { recursive: true });
const launch = (...args) => chromium.launch({ channel: 'chrome', args }).catch(() => chromium.launch({ args }));
const browser = await launch();
try {
  for (const [name, make] of [['chat', pictureChat], ['gif', recordCard]]) {
    if (only && only !== name) { continue; }
    const path = await make(browser);
    console.log(`${path}: ${(statSync(path).size / 1e6).toFixed(2)} MB`);
  }
} finally {
  await browser.close();
}

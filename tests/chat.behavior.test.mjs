// Run the Chat page's own script (src/serve/dashboard/chat.html, with markdown.js) in a vm sandbox
// with a small DOM stub and a scripted server, and check:
//
//   * Markdown: what each construct becomes, that tags and odd link schemes stay text, that broken or
//     hostile text neither throws nor hangs, and that a growing reply redraws only its last block;
//   * asking: what is sent, in which order, and what a stream split anywhere adds up to;
//   * a second answer and an edited question keep the first ones, and the request follows the
//     branch on show;
//   * a page the model wrote: when it can be previewed, and what its frame may say back;
//   * a lost connection: the reply is picked up where it is, on the same page or after a reload, and
//     asked for again only if the question never arrived;
//   * stopping, errors before and during the stream, and an answer that arrives while another chat
//     is open.
//
// No dependencies and no browser: node tests/chat.behavior.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

const file = (name) => readFileSync(new URL("../src/serve/dashboard/" + name, import.meta.url), "utf8");
const html = file("chat.html").replace(/\/\*@include (\S+)\*\//g, (_, name) => file(name));
const source = html.match(/<script>\n([\s\S]*?)<\/script>/)[1];

class Node {
  constructor(tag) {
    Object.assign(this, { tag, childNodes: [], dataset: {}, style: {}, attrs: {}, listeners: {}, hidden: false, disabled: false, value: "", className: "", open: false, options: [], scrollHeight: 0, clientHeight: 0, scrollTop: 0, namespaceURI: "mathml" });
    const set = () => new Set(this.className.split(" ").filter(Boolean)), put = (s) => { this.className = [...s].join(" "); };
    this.classList = { add: (c) => put(set().add(c)), remove: (c) => { const s = set(); s.delete(c); put(s); }, contains: (c) => set().has(c),
      toggle: (c, on) => { const s = set(), want = on === undefined ? !s.has(c) : on; if (want) s.add(c); else s.delete(c); put(s); return want; } };
  }
  append(...n) { for (const x of n) { if (x instanceof Node) x.parent = this; this.childNodes.push(x); } }
  appendChild(n) { this.append(n); return n; }
  replaceChildren(...n) { this.childNodes = []; this.append(...n); }
  get lastChild() { return this.childNodes.at(-1) || null; }
  remove() { if (this.parent) this.parent.childNodes = this.parent.childNodes.filter((x) => x !== this); }
  get textContent() { return this.childNodes.map((c) => (c instanceof Node ? c.textContent : c)).join(""); }
  set textContent(t) { this.childNodes = t === "" ? [] : [String(t)]; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
  async fire(type, extra = {}) { for (const fn of this.listeners[type] || []) await fn({ key: "", preventDefault() {}, ...extra }); }
  click() { return this.fire("click"); }
  focus() {} select() {}
  querySelectorAll(s) { const want = s.split(".").filter(Boolean); return this.all((n) => want.every((c) => n.classList.contains(c))); }   // .a.b only
  all(match) { return this.childNodes.flatMap((c) => (c instanceof Node ? [...(match(c) ? [c] : []), ...c.all(match)] : [])); }
}
const byClass = (n, cls) => n.all((x) => x.classList.contains(cls));
const label = (n, text) => n.all((x) => x.tag === "button" && x.textContent === text);
// <tag>..</tag> for reading a tree at a glance; formulas by their element names too.
const show = (n) => (n instanceof Node ? "<" + n.tag + ">" + n.childNodes.map(show).join("") + "</" + n.tag + ">" : n);

const tick = async (n = 12) => { for (let i = 0; i < n; i++) await new Promise((r) => setImmediate(r)); };
const sse = (...events) => events.map((e) => "data: " + (typeof e === "string" ? e : JSON.stringify(e)) + "\n\n").join("");
const words = (text, more) => ({ choices: [{ delta: { content: text }, ...more }] });
const plainReply = (text) => sse({ choices: [{ delta: { role: "assistant", content: "" } }] }, words(text), { choices: [{ delta: {}, finish_reason: "stop" }] },
  { choices: [], usage: { prompt_tokens: 30, completion_tokens: 10 }, timings: { predicted_per_second: 88, predicted_n: 10 } }, "[DONE]");

const ALPHA = { id: "alpha", context_length: 100, architecture: { input_modalities: ["text", "image"] } };
async function open(reply = () => plainReply("ok"), hash = "", list = [ALPHA]) {
  const heard = {}, ids = new Map(), asked = [], keys = [], collected = [], cancelled = [], timers = [], replaced = [];
  const $ = (id) => { if (!ids.has(id)) ids.set(id, new Node("div")); return ids.get(id); };
  const storage = new Map();
  async function fetchMock(url, init) {
    if (url === "/v1/models") {
      return { status: 200, ok: true, headers: { get: () => null }, text: async () => JSON.stringify({ data: list }) };
    }
    const key = init.headers["Idempotency-Key"];
    if (url === "/v1/replies/cancel") { cancelled.push(key); return { status: 200, ok: true }; }
    const again = url === "/v1/replies";
    if (again) collected.push(key); else { asked.push(JSON.parse(init.body)); keys.push(key); }
    const r = await reply(again ? null : asked.at(-1), again ? collected.length : asked.length, init.signal);
    if (r.status) return { status: r.status, ok: false, json: async () => r.body };
    const bytes = new TextEncoder().encode(typeof r === "string" ? r : r.text), cut = r.cut || bytes.length;
    let at = 0;
    return { status: 200, ok: true, body: { getReader: () => ({ read: async () => {
      if (at >= bytes.length) {
        if (r.drop) throw new TypeError("network error");
        if (r.hang) await new Promise((_, fail) => init.signal.addEventListener("abort", () => fail(init.signal.reason)));
        return { done: true };
      }
      at += cut;
      return { done: false, value: bytes.slice(at - cut, at) };
    } }) } };
  }
  const ctx = vm.createContext({
    document: { title: "", hidden: false, activeElement: null, body: new Node("body"), documentElement: new Node("html"), getElementById: $, createElement: (t) => new Node(t), createElementNS: (_, t) => new Node(t), addEventListener: (type, fn) => (heard[type] ||= []).push(fn) },
    window: { addEventListener() {} }, matchMedia: () => ({ matches: false }), innerHeight: 900, location: { hash, pathname: "/chat" }, history: { replaceState: (a, b, url) => replaced.push(url) },
    crypto, localStorage: { getItem: (k) => storage.get(k) ?? null, setItem: (k, v) => storage.set(k, v), removeItem: (k) => storage.delete(k) },
    fetch: fetchMock, navigator: {}, URLSearchParams, Intl, TextDecoder, AbortController, console,
    setTimeout: (fn) => timers.push(fn), clearTimeout() {}, setInterval: () => 0, clearInterval() {},
  });
  vm.runInContext(source, ctx, { filename: "chat.html inline script" });
  const page = { $, heard, asked, keys, collected, cancelled, timers, replaced, run: (code) => vm.runInContext(code, ctx), ctx,
    draw: async () => { await tick(); while (timers.length) timers.shift()(); await tick(); },
    say: async (text) => { $("text").value = text; $("composer").fire("submit"); await tick(60); } };
  await tick();
  return page;
}
const md = async (text) => { const p = await open(); p.ctx.src = text; return p.run("markdownBlocks(src).map((b) => markdownNode(b))").map(show).join(""); };
const sent = (body) => body.messages.map((m) => m.role[0] + ":" + (typeof m.content === "string" ? m.content : JSON.stringify(m.content)));

const tests = {
  async "markdown: each construct"() {
    for (const [text, want] of [
      ["## Two **words**", "<h4>Two <strong>words</strong></h4>"],
      ["one\ntwo\n\nthree", "<p>one<br></br>two</p><p>three</p>"],
      ["*a* _b_ ***c*** ~~d~~ snake_case_name 2*3*4", "<p><em>a</em> <em>b</em> <strong><em>c</em></strong> <del>d</del> snake_case_name 2<em>3</em>4</p>"],
      ["`` a`b `` and `x`", "<p><code>a`b</code> and <code>x</code></p>"],
      ["- a\n- b\n  - c\n\n1. d\n2. e", "<ul><li>a</li><li>b<ul><li>c</li></ul></li></ul><ol><li>d</li><li>e</li></ol>"],
      ["1. a\n\n   more\n\n2. b", "<ol><li>a<p>more</p></li><li>b</li></ol>"],
      ["> a\n> - b", "<blockquote><p>a</p><ul><li>b</li></ul></blockquote>"],
      ["a | b\n--|--\n1 | `x\\|y`", "<div><table><thead><tr><th>a</th><th>b</th></tr></thead><tbody><tr><td>1</td><td><code>x|y</code></td></tr></tbody></table></div>"],
      ["---", "<hr></hr>"],
      ["a \\* b \\_ c", "<p>a * b _ c</p>"],
      ["$x_1^2$ costs $5 and $6", "<p><math><msubsup><mi>x</mi><mn>1</mn><mn>2</mn></msubsup></math> costs $5 and $6</p>"],
      ["\\(\\frac{1}{\\sqrt{2}}\\)", "<p><math><mfrac><mn>1</mn><msqrt><mn>2</mn></msqrt></mfrac></math></p>"],
      ["$$\n\\sum_{i=1}^n i\n$$", "<div><math><mrow><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover><mi>i</mi></mrow></math></div>"],
      ["$\\nosuch{x}$", "<p><code>\\nosuch{x}</code></p>"],
    ]) assert.equal(await md(text), want, text);
  },
  async "markdown: code keeps every character, closed or not"() {
    const p = await open();
    for (const tail of ["\n```", ""]) {
      p.ctx.src = "```html\n<b>\"hi\" // x</b>\n\n  & done" + tail;
      const [b] = p.run("markdownBlocks(src)");
      assert.equal(b.code, '<b>"hi" // x</b>\n\n  & done');
      assert.equal(p.run("markdownNode(markdownBlocks(src)[0])").all((n) => n.tag === "code")[0].textContent, b.code);
    }
  },
  async "markdown: tags stay text and only web and mail links are links"() {
    assert.equal(await md("<img src=x onerror=alert(1)><script>x</script>"), "<p><img src=x onerror=alert(1)><script>x</script></p>");
    const p = await open();
    p.ctx.src = "[a](https://x.test/p_(q)) [b](javascript:alert(1)) ![c](https://x.test/c.png) [d](data:text/html,x) https://x.test/e).";
    const links = p.run("markdownNode(markdownBlocks(src)[0])").all((n) => n.tag === "a" || n.tag === "img");
    assert.deepEqual(links.map((a) => [a.tag, a.href, a.rel]), ["https://x.test/p_(q)", "https://x.test/c.png", "https://x.test/e"].map((u) => ["a", u, "noopener noreferrer"]));
  },
  async "markdown: broken and hostile text draws quickly"() {
    const p = await open(), started = Date.now();
    for (const s of ["*", "**a", "`", "[", "![", "$", "> ", "- ", "  - ", "|", "|-", "\\(", "{", "_a", "~~", "<", "1. ", "```\n", "$$\n", "a\n"]) {
      p.ctx.src = s.repeat(3000);
      p.run("markdownBlocks(src).map((b) => markdownNode(b))");
    }
    p.ctx.src = "$" + "{".repeat(390) + "}".repeat(390) + "$";
    p.run("markdownBlocks(src).map((b) => markdownNode(b))");
    assert.ok(Date.now() - started < 15000, "took " + (Date.now() - started) + " ms");
  },
  async "a growing reply keeps the blocks that are done"() {
    const p = await open();
    p.run("v = { drawn: new Map() }; box = el('div'); drawMarkdown(v, box, 'one\\n\\ntwo'); first = box.childNodes[0]; drawMarkdown(v, box, 'one\\n\\ntwo three\\n\\nfour')");
    assert.equal(p.run("box.childNodes[0] === first"), true);
    assert.equal(p.run("box.textContent"), "onetwo threefour");
  },
  async "a stream cut anywhere adds up to the same reply"() {
    const text = sse({ choices: [{ delta: { reasoning_content: "hm é" } }] }, words("\n\nnaïve "), words("👍 done"), { choices: [{ delta: {}, finish_reason: "stop" }] }, "[DONE]");
    for (const cut of [1, 7, 1000]) {
      const p = await open(() => ({ text, cut }));
      p.$("text").value = "hi"; p.$("composer").fire("submit"); await tick(900);
      const m = p.run("branch(chat).at(-1)");
      assert.deepEqual([m.text, m.thinking, m.end], ["naïve 👍 done", "hm é", "stop"], "cut every " + cut);
    }
  },
  async "asking sends the chat so far, its style and its choices"() {
    const p = await open((b, n) => plainReply("answer " + n));
    await p.say("first");
    p.run("chat.system = ' Be brief. '; chat.mood = '0.3'"); p.$("effort").value = "low";
    await p.say("second");
    assert.deepEqual(sent(p.asked[1]), ["s:Be brief.", "u:first", "a:answer 1", "u:second"]);
    assert.deepEqual([p.asked[0].temperature, p.asked[1].temperature, p.asked[1].reasoning_effort, p.asked[1].model], [undefined, 0.3, "low", "alpha"]);
    assert.equal(p.run("chat.title"), "first");
    assert.match(p.$("room").textContent, /40%|^$/);
  },
  async "pictures and files go with the message that has them"() {
    const p = await open();
    p.run("tray = [{ id: 'p1', name: 'a.png', url: 'data:image/png;base64,AA' }, { id: 'f1', name: 'n.md', text: 'x\\n```\\ny' }]");
    await p.say("look");
    const parts = p.asked[0].messages[0].content;
    assert.deepEqual(parts[0], { type: "image_url", image_url: { url: "data:image/png;base64,AA" } });
    assert.equal(parts[1].text, 'File "n.md":\n\n````\nx\n```\ny\n````\n\nlook');
    assert.equal(p.run("tray.length"), 0);
  },
  async "another answer and an edit keep what was there"() {
    const p = await open((b, n) => plainReply("answer " + n));
    await p.say("q");
    await label(p.$("column"), "Try again")[0].click(); await tick(60);
    assert.deepEqual(sent(p.asked[1]), ["u:q"], "the first answer is not sent back");
    assert.equal(label(p.$("column"), "‹").length, 1);
    label(p.$("column"), "‹")[0].click(); await tick();
    assert.match(p.$("column").textContent, /answer 1/);
    await p.say("more");
    assert.deepEqual(sent(p.asked[2]), ["u:q", "a:answer 1", "u:more"], "goes on from the answer on show");
    label(p.$("column"), "Edit")[0].click(); await tick();
    p.$("column").all((n) => n.tag === "textarea")[0].value = "q2";
    label(p.$("column"), "Ask again")[0].click(); await tick(60);
    assert.deepEqual(sent(p.asked[3]), ["u:q2"]);
    label(p.$("column"), "‹")[0].click(); await tick();
    assert.match(p.$("column").textContent, /answer 3/, "going back shows the newest end of that branch");
  },
  async "stop keeps what had arrived"() {
    const p = await open(() => ({ text: sse(words("half a")), hang: true }));
    await p.say("q");
    assert.equal(p.$("go").textContent, "■ Stop");
    p.$("composer").fire("submit"); await tick(60);
    const m = p.run("branch(chat).at(-1)");
    assert.deepEqual([m.text, m.end, m.problem], ["half a", "stopped", undefined]);
    assert.equal(p.$("go").textContent, "Send");
  },
  async "errors say what to do and are not sent back"() {
    const replies = [{ status: 400, body: { error: { message: "raw", code: "context_length_exceeded" } } }, sse(words("par"), { error: { message: "it broke" } }), sse(words("par")), { status: 401, body: {} }, plainReply("fine")];
    const p = await open((b, n) => (b ? replies[n - 1] : { status: 404 })), last = () => byClass(p.$("column"), "note").at(-1).textContent;
    await p.say("a"); assert.match(last(), /longer than the model can take in/);
    await p.say("b"); assert.match(last(), /it broke/);
    await p.say("c"); await p.draw(); assert.match(last(), /no longer has this reply/);
    await p.say("d"); assert.match(last(), /API key/); assert.equal(p.$("keybox").hidden, false);
    await label(p.$("column"), "Try again").at(-1).click(); await tick(60);
    assert.deepEqual(sent(p.asked[4]), ["u:a", "u:b", "a:par", "u:c", "a:par", "u:d"]);
    assert.match(p.$("column").textContent, /fine/);
  },
  async "an answer lands in its own chat when another is open"() {
    let finish;
    const p = await open((b, n) => (n === 1 ? new Promise((r) => { finish = () => r(plainReply("late")); }) : plainReply("quick")));
    await p.say("slow one");
    const id = p.run("chat.id");
    p.$("new").click(); await p.say("other");
    finish(); await tick(60);
    assert.doesNotMatch(p.$("column").textContent, /late/);
    assert.equal(p.run(`branch(chats.get('${id}')).at(-1).text`), "late");
    assert.equal(byClass(p.ctx.document.body, "toast").length, 1);
  },
  async "a deleted chat comes back with Undo"() {
    const p = await open();
    await p.say("keep me");
    label(p.$("list"), "✕")[0].click(); await tick();
    assert.equal(p.run("chats.size"), 0);
    label(p.ctx.document.body, "Undo")[0].click(); await tick();
    assert.equal(p.run("chats.size"), 1);
    assert.match(p.$("column").textContent, /keep me/);
  },
};
tests["deleting every chat takes Undo with it"] = async () => {
  const p = await open();
  await p.say("one"); p.$("new").click(); await p.say("two");
  label(p.$("list"), "✕")[0].click(); await tick();
  const undo = () => label(p.ctx.document.body, "Undo").length;
  assert.equal(undo(), 1);
  await p.$("wipe").click(); assert.equal(p.run("chats.size"), 1, "the first click only asks");
  await p.$("wipe").click(); await tick();
  assert.deepEqual([p.run("chats.size"), undo()], [0, 0]);
};
tests["files the model cannot read are refused"] = async () => {
  const text = { ...ALPHA, id: "blind", architecture: { input_modalities: ["text"] }, status: { value: "unloaded" } };
  const p = await open(undefined, "", [text]);
  const add = async (name, body, type = "") => { p.ctx.files = [{ name, type, size: body.length, text: async () => body }]; await p.run("addFiles(files)"); return [p.run("tray.length"), byClass(p.ctx.document.body, "toast").map((t) => t.textContent).join()]; };
  assert.match((await add("a.pdf", "%PDF-1.4 all ascii"))[1], /not something the model can read/);
  assert.match((await add("b.bin", "x".repeat(30000) + "\0"))[1], /not something the model can read/);
  assert.match((await add("c.png", "x", "image/png"))[1], /cannot see pictures/, "known before the model is loaded");
  assert.equal((await add("d.txt", "hello"))[0], 1);
  // One added for another model, before this one was picked.
  p.run('tray = [{ id: "p", name: "c.png", url: "data:image/png;base64,AA" }]'); p.$("text").value = "what is it?";
  p.run("submit()"); await tick();
  assert.deepEqual([p.run("chats.size"), p.run("tray.length"), p.$("text").value], [0, 1, "what is it?"], "nothing is sent or lost");
  p.run('send("Quiz me")'); await tick();
  assert.deepEqual([p.run("chats.size"), p.run("tray.length")], [0, 1], "nor from an idea card");
};
tests["an older model list does not replace a newer one, and a saved key can be forgotten"] = async () => {
  const p = await open(undefined, "#key=abc");
  assert.deepEqual([p.$("keybox").hidden, p.$("keybox").classList.contains("needed")], [false, false]);
  const held = [];
  p.ctx.fetch = () => new Promise((r) => held.push((body, status = 200) => r({ status, ok: status === 200, headers: { get: () => null }, text: async () => JSON.stringify(body) })));
  p.run("refreshModels(); refreshModels()");
  held[1]({ data: [{ ...ALPHA, id: "new" }] }); await tick();
  held[0]({}, 401); await tick();
  assert.equal(p.run("models[0].id"), "new");
  assert.equal(p.$("keybox").classList.contains("needed"), false);
  p.$("forget-key").click(); held[2]({ data: [ALPHA] }); await tick();
  assert.equal(p.$("keybox").hidden, true);
};
tests["a list may start at any number after a blank line, but only at 1 inside a paragraph"] = async () => {
  const p = await open(), types = (t) => { p.ctx.t = t; return [...p.run("markdownBlocks(t).map((b) => b.type)")]; };
  assert.equal(types("intro\n\n3. item").length, 2);
  assert.equal(types("The year was\n1984. A cold day.").length, 1);
  assert.equal(types("intro\n1. item").length, 2);
};
tests["the key leaves the address bar before anything is waited for, and the chat stays in it"] = async () => {
  const p = await open(undefined, "#key=abc&c=one");
  assert.equal(p.replaced[0], "/chat#c=one");
};
tests["words are let out evenly, and all at once when movement is off"] = async () => {
  for (const still of [false, true]) {
    const long = "word ".repeat(200).trim(), p = await open(() => ({ text: sse(words(long)), hang: true }));
    if (still) p.run("setMotion(false)");
    await p.say("go"); p.timers.shift()();
    const shown = p.run("[...running.values()][0].shown"), body = () => byClass(p.$("column"), "prose").at(-1).textContent;
    assert.ok(still ? shown === long.length : shown > 0 && shown < long.length, `still ${still}: ${shown}`);
    assert.equal(body(), long.slice(0, shown).trimEnd());
    await p.draw(); assert.equal(body(), long, "and they all come out");
    p.run("submit()"); await tick(40); assert.equal(body(), long);
  }
};
tests["a faster reply than any before says so, the first one does not"] = async () => {
  const at = (speed) => sse(words("ok"), { choices: [{ delta: {}, finish_reason: "stop" }] }, { choices: [], timings: { predicted_per_second: speed, predicted_n: 300 } }, "[DONE]");
  const speeds = [80, 90, 85], p = await open((_, n) => at(speeds[n - 1]));
  for (const want of [0, 1, 1]) { await p.say("go"); assert.equal(byClass(p.$("column"), "best").length, want); }
};
tests["a finished page can be previewed, and only its own frame is heard"] = async () => {
  const p = await open();
  const plays = (text) => { p.ctx.src = text; return p.run("markdownBlocks(src).map((b) => markdownNode(b))").some((n) => label(n, "▶ Preview").length); };
  for (const [text, want] of [["```html\n<p>x\n```", true], ["```HTML\n<p>x\n```", true], ["```svg\n<svg/>\n```", true], ["```\n<!DOCTYPE html>\n```", true], ["```html\n<p>x", false], ["```html5\n<!doctype html>\n```", true], ["```js\nx\n```", false], ["```\n<p>x\n```", false]]) assert.equal(plays(text), want, text);
  p.run("showPreview('<p>hi')");
  const frame = p.$("preview-hold").childNodes[0], posted = [];
  frame.contentWindow = { postMessage: (m) => posted.push(m) };
  assert.equal(frame.attrs.sandbox, "allow-scripts allow-forms");
  const say = (source, preview, text = "") => { p.ctx.e = { source, data: { preview, text } }; p.run("previewSaid(e)"); };
  say({ postMessage: () => assert.fail("answered a stranger") }, "ready");
  say({}, "error", "forged");
  assert.equal(p.$("preview-note").hidden, true);
  say(frame.contentWindow, "ready");
  assert.equal(posted[0].code, "<p>hi");
  say(frame.contentWindow, "error", "x is not defined");
  say(frame.contentWindow, "error", "a later one");
  assert.match(p.$("preview-note").textContent, /x is not defined/);
  await label(p.$("preview-note"), "Ask for a fix")[0].click();
  assert.match(p.$("text").value, /x is not defined[^]*whole file/);
  assert.equal(p.$("preview").hidden, true);
  assert.equal(p.asked.length, 0);
};
tests["long code is folded until asked for, short code is not"] = async () => {
  const p = await open(), made = (n, tail = "\n```") => { p.ctx.src = "```js\n" + Array.from({ length: n }, (_, i) => "line " + i).join("\n") + tail; return p.run("markdownNode(markdownBlocks(src)[0])"); };
  const short = made(24), long = made(1200), folded = () => long.classList.contains("folded");
  assert.deepEqual([short.classList.contains("folded"), byClass(short, "more").length], [false, 0]);
  const more = byClass(long, "more")[0];
  let back = 0; long.scrollIntoView = () => back++;
  assert.deepEqual([folded(), more.textContent, more.attrs["aria-expanded"]], [true, "Show all 1,200 lines", "false"]);
  more.click(); assert.deepEqual([folded(), more.textContent, more.attrs["aria-expanded"], back], [false, "Show less", "true", 0]);
  more.click(); assert.deepEqual([folded(), back], [true, 1]);
  assert.match(long.textContent, /line 1199/, "folding hides nothing from Copy or a search");
  assert.equal(made(30, "").classList.contains("open"), true);
};
tests["code being written can be scrolled, and follows again from its end"] = async () => {
  const p = await open();
  p.run("into = el('div'), view = { drawn: new Map() }");
  const draw = (n, tail = "") => { p.ctx.src = "Here:\n\n```js\n" + Array.from({ length: n }, (_, i) => "line " + i).join("\n") + tail; p.run("drawMarkdown(view, into, src)"); return p.run("into.childNodes[1]"); };
  const box = draw(30), pre = box.all((x) => x.tag === "pre")[0];
  // A stand-in for layout: 20 px a line in a box of 200, and a count of the times the page moves it.
  let at = 0, moved = 0;
  const tall = () => 20 * pre.textContent.split("\n").length;
  Object.defineProperties(pre, { scrollHeight: { get: tall }, clientHeight: { get: () => 200 }, scrollTop: { get: () => at, set: (v) => { moved++; at = Math.max(0, Math.min(v, tall() - 200)); } } });
  const more = (n) => { assert.equal(draw(n), box); moved = 0; box.follow(true); return [at, moved]; }, scroll = (to) => { at = to; return pre.fire("scroll"); };
  assert.deepEqual(more(31), [420, 1], "follows the newest line");
  await scroll(410); assert.deepEqual(more(36), [410, 0], "a small move up is not fought");
  await scroll(200); await scroll(300); assert.deepEqual(more(37), [300, 0], "part of the way back still holds");
  await scroll(250); await scroll(260); draw(60); await scroll(530);
  assert.deepEqual(more(61), [1020, 1], "reaching where the end was when the move began follows again");
  await scroll(100); draw(41, "\n```\n\nDone.");
  assert.equal(box.all((x) => x.tag === "pre")[0], pre);
  assert.deepEqual([at, box.classList.contains("open"), byClass(box, "more").map((b) => b.textContent)], [0, false, ["Show all 41 lines"]]);
};
tests["code still being written shows its newest line, in a list too"] = async () => {
  const p = await open(), lines = (pad) => Array.from({ length: 40 }, (_, i) => pad + "line " + i).join("\n");
  for (const text of ["```js\n" + lines(""), "1. Save this:\n\n   ```js\n" + lines("   ")]) {
    p.ctx.text = text;
    p.run("m = { id: 'm' + text.length, role: 'assistant', text }; replyNode(m); body = views.get(m.id).body; box = body.querySelectorAll('.code.open')[0]; seen = []; box.follow = (live) => seen.push(live)");
    p.run("running.set(chat.id, { reply: m, shown: text.length, paces: [] }); drawReply(m); running.delete(chat.id); drawReply(m)");
    assert.equal(p.run("seen.join()"), "true,false", text.slice(0, 12));
  }
};
tests["a finished reply with a page offers it at the end, where the reader is"] = async () => {
  const foot = async (text) => { const p = await open(() => plainReply(text)); await p.say("q"); return [p, byClass(p.$("column"), "under").at(-1)]; };
  const [p, row] = await foot("```html\n<p>old\n```\nor\n```html\n<p>new\n```\nEnjoy.");
  label(row, "▶ Preview")[0].click();
  assert.equal(p.run("preview.code"), "<p>new");
  assert.equal(label((await foot("just words"))[1], "▶ Preview").length, 0);
};
tests["a preview that never stops talking is stopped"] = async () => {
  const p = await open();
  p.run("showPreview('x')");
  const frame = p.$("preview-hold").childNodes[0], window = frame.contentWindow = { postMessage() {} };
  p.ctx.e = { source: window, data: { preview: "says", text: "again" } };
  p.run("for (let i = 0; i < 100; i++) previewSaid(e)");
  assert.equal(p.$("preview-note").textContent, "again");
  p.run("previewSaid(e)");
  frame.contentWindow = null;   // as in a browser, for a frame taken off the page
  assert.equal(p.$("preview-hold").childNodes.length, 0);
  assert.match(p.$("preview-note").textContent, /was stopped/);
  p.ctx.e = { source: null, data: { preview: "says", text: "late" } };
  p.run("previewSaid(e)");
  assert.match(p.$("preview-note").textContent, /was stopped/);
  await p.$("preview-again").click();
  let sent = 0;
  p.$("preview-hold").childNodes[0].contentWindow = { postMessage() { sent++; } };
  p.run("e = { source: preview.frame.contentWindow, data: { preview: 'ready' } }; for (let i = 0; i < 50 && $('preview-hold').childNodes.length; i++) previewSaid(e)");
  assert.equal(sent, 10);
};
tests["a previewed page finds the storage it expects"] = () => {
  const window = { addEventListener() {} }, ctx = vm.createContext({ window, parent: { postMessage() {} } });
  vm.runInContext(file("preview.html").match(/<script>\n([^]*?)<\/script>/)[1], ctx);
  const s = window.localStorage;
  s.setItem("best", 7); s.level = 2; s.setItem("clear", "x");
  assert.deepEqual([s.getItem("best"), s.best, s.level, s.length, s.key(1), s.getItem("none"), s.none, s.getItem("toString")], ["7", "7", "2", 3, "level", null, undefined, null]);
  assert.deepEqual(Object.keys(s), ["best", "level", "clear"]);
  const seen = []; for (const k in s) seen.push(k);
  assert.deepEqual(seen, ["best", "level", "clear"]);
  assert.equal(s.getItem("clear"), "x");   // the method keeps its name, as in a browser
  s.removeItem("best"); delete s.level;
  assert.equal("best" in s || "level" in s, false);
  s.clear();
  assert.equal(s.length, 0);
  assert.equal(window.sessionStorage.length, 0);
};
tests["pictures of deleted chats do not outlive the next visit"] = async () => {
  const p = await open(), old = (Date.now() - 3600000).toString(36), fresh = Date.now().toString(36);
  p.ctx.ids = [old + "kept", old + "left", fresh + "sending"];
  p.run('chats.set("a", { id: "a", title: "", messages: { m: { id: "m", role: "user", pictures: [ids[0]] } } })');
  await p.run('Promise.all(ids.map((id) => db.put("pictures", { id, url: "x" })))');
  await p.run("sweepPictures()");
  assert.deepEqual([...await p.run('db.keys("pictures")')], [old + "kept", fresh + "sending"]);
};
tests["a LoRA can be picked for each reply, and the pick is kept for each model"] = async () => {
  const plain = { ...ALPHA, id: "plain" }, one = { ...ALPHA, id: "one", loras: ["uncensored", "pirate"], default_lora: "uncensored" };
  const routed = { ...ALPHA, id: "routed", aliases: ["routed-heretic"], alias_fields: { "routed-heretic": { lora: "heretic" } }, status: { value: "unloaded", args: ["--lora", "heretic=/l"] } };
  const p = await open(undefined, "", [one, plain, routed]), lora = p.$("lora"), last = () => p.asked.at(-1);
  const pick = async (id, v) => { p.$(id).value = v; await p.$(id).fire("change"); };
  assert.deepEqual(lora.childNodes.map((o) => o.textContent), ["No LoRA", "LoRA: uncensored", "LoRA: pirate"]);
  assert.deepEqual([lora.hidden, lora.value], [false, "uncensored"], "starts on the server's own default");
  await p.say("hi");
  assert.equal("lora" in last(), false, "the default needs no field");
  assert.match(p.$("column").textContent, /LoRA uncensored/);
  await pick("lora", ""); await p.say("without");
  assert.equal(last().lora, "");
  assert.match(p.$("column").textContent, /no LoRA/);
  await pick("lora", "pirate"); await p.say("arr");
  assert.equal(last().lora, "pirate");
  await pick("model", "plain");
  assert.equal(lora.hidden, true);
  await p.say("plain");
  assert.equal("lora" in last(), false, "a model without any gets no pick of another");
  await pick("model", "routed");
  assert.deepEqual([lora.hidden, lora.value], [false, ""]);
  await pick("model", "routed-heretic");
  assert.equal(lora.value, "heretic", "an alias that stands for a LoRA shows it");
  await p.say("x");
  assert.equal("lora" in last(), false);
  await pick("lora", ""); await p.say("y");
  assert.equal(last().lora, "");
  await pick("model", "one");
  assert.equal(lora.value, "pirate", "the earlier pick is back");
  p.ctx.fetch = async () => ({ status: 200, ok: true, headers: { get: () => null }, text: async () => JSON.stringify({ data: [{ ...one, loras: ["uncensored"] }] }) });
  await p.run("refreshModels()");
  assert.equal(lora.value, "uncensored", "a pick the server no longer has gives way to its default");
};
tests["a fast model's thoughts stay up long enough to read, and its speed changes twice a second"] = async () => {
  const p = await open();
  p.run("clock = 1e6; Date.now = () => clock; m = { id: 'm', role: 'assistant', text: '', thinking: '' }");
  p.run("now = { from: clock, thoughtFrom: clock, progress: null, opened: true, speed: 0, peek: '', peekAt: 0, paces: [] }; replyNode(m); v = views.get('m')");
  const seen = [];
  for (let i = 0; i < 100; i++) {   // ten a second, for ten seconds
    p.run("clock += 100; m.thinking += 'This is thought number " + i + ". '; drawState(v, m, now)");
    const text = p.run("v.words.textContent");
    if (text && text !== seen.at(-1)) seen.push(text);
  }
  assert.equal(seen.length, 4);
  assert.ok(seen.every((t) => /^This is thought number \d+\.$/.test(t)), "whole thoughts");
  const timed = (speed) => ({ choices: [{ delta: { content: "word " } }], timings: { predicted_per_second: speed, predicted_n: 5 } });
  const q = await open(() => ({ text: sse(timed(100), timed(120), timed(140)), hang: true }));
  q.ctx.setInterval = (fn) => { q.ctx.beat = fn; return 0; };
  await q.say("hi");
  assert.equal(q.run("[...running.values()][0].speed"), 100);
  q.run("beat()");
  assert.equal(q.run("[...running.values()][0].speed"), 140);
};
const thenDrops = (...events) => ({ text: sse(...events), drop: true });
tests["a reply goes on where it was when the connection drops"] = async () => {
  const seen = [], p = await open((b) => (b ? thenDrops({ choices: [{ delta: { reasoning_content: "hm" } }] }, words("half a ")) : sse({ choices: [{ delta: { reasoning_content: "hm" } }] }, words("half a "), words("loaf"), { choices: [{ delta: {}, finish_reason: "stop" }] }, "[DONE]")));
  await p.say("q");
  seen.push(p.run("branch(chat).at(-1).text"));
  p.run("drawReply(branch(chat).at(-1))");
  assert.match(p.$("column").textContent, /Connection lost/);
  await p.draw();
  const m = p.run("branch(chat).at(-1)");
  assert.deepEqual([...seen, m.text, m.thinking, m.end, m.problem, m.key], ["half a ", "half a loaf", "hm", "stop", undefined, undefined]);
  assert.equal(p.asked.length, 1, "nothing was written twice");
  assert.deepEqual(p.collected, p.keys);
  assert.match(p.keys[0], /^[0-9a-f]{32}$/);
  await p.say("next");
  assert.notEqual(p.keys[1], p.keys[0]);
};
tests["a question that never arrived is asked again under the same key"] = async () => {
  const p = await open((b, n) => { if (!b) return { status: 404 }; if (n === 1) throw new TypeError("Failed to fetch"); return plainReply("here"); });
  await p.say("q"); await p.draw();
  assert.match(p.$("column").textContent, /here/);
  assert.deepEqual([p.asked.length, p.keys[0] === p.keys[1]], [2, true]);
};
tests["a server that stays away is reported, and time asleep does not count"] = async () => {
  const p = await open(() => { throw new TypeError("Failed to fetch"); });
  await p.say("q");
  for (let i = 0; i < 3; i++) await p.draw();
  assert.equal(p.run("running.size"), 1);
  p.run("running.values().next().value.lostAt = 1; reconnectNow()"); await tick(60);
  assert.equal(p.run("running.size"), 1, "waking up starts the clock again");
  p.run("running.values().next().value.lostAt = 1"); await p.draw();
  assert.match(p.$("column").textContent, /Could not reach the server/);
};
tests["a connection that went silent is replaced"] = async () => {
  const p = await open((b) => (b ? { text: sse(words("one ")), hang: true } : plainReply("one two")));
  p.ctx.setInterval = (fn) => { p.ctx.beat = fn; return 0; };
  await p.say("q");
  p.run("beat()"); await tick(60);
  assert.equal(p.collected.length, 0);
  p.run("running.values().next().value.heardAt -= 16000; beat()"); await tick(60); await p.draw();
  assert.match(p.$("column").textContent, /one two/);
  assert.equal(p.asked.length, 1);
};
tests["stopping tells the server, which would otherwise go on writing"] = async () => {
  for (const stop of [(p) => p.$("composer").fire("submit"), (p) => p.heard.keydown.forEach((fn) => fn({ key: "Escape", preventDefault() {} })), (p) => label(p.$("list"), "✕")[0].click()]) {
    const p = await open(() => ({ text: sse(words("half a")), hang: true }));
    p.$("style-panel").hidden = p.$("preview").hidden = true;
    await p.say("q");
    stop(p); await tick(60);
    assert.deepEqual([p.cancelled, p.run("running.size")], [p.keys, 0]);
  }
};
tests["a reply still being written when the page closed is picked up by the next visit"] = async () => {
  for (const [answer, want] of [[plainReply("half a loaf"), ["half a loaf", "stop", undefined]], [{ status: 404 }, ["half", undefined, "The connection was lost, and the server no longer has this reply."]]]) {
    const p = await open(() => answer);
    await p.run('db.put("chats", { id: "c1", title: "t", updated: 1, leaf: "b", system: "", mood: "", messages: { a: { id: "a", parent: null, role: "user", text: "q" }, b: { id: "b", parent: "a", role: "assistant", text: "half", thinking: "", key: "kept", asked: 1 } } })');
    await p.run("start()"); await tick(60);
    const m = p.run('chats.get("c1").messages.b');
    assert.deepEqual([m.text, m.end, m.problem && m.problem.text], want);
    assert.deepEqual([p.collected, p.asked.length], [["kept"], 0]);
  }
};
let failed = 0;
for (const [name, fn] of Object.entries(tests)) {
  try { await fn(); console.log("PASS " + name); } catch (e) { failed++; console.log("FAIL " + name + "\n  " + String(e.stack).split("\n").slice(0, 30).join("\n  ")); }
}
if (failed) { console.log(failed + " failed"); process.exit(1); }
console.log("all " + Object.keys(tests).length + " chat page tests passed");

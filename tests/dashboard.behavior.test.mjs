// Run the dashboard's own script (src/serve/dashboard/dashboard.html) in a vm sandbox with a DOM
// stub and a scripted fetch, and check what it does rather than what strings it contains.
//
// tests/test_dashboard_page.cpp checks that the page is embedded, names no outside URL and builds
// no markup from strings. It cannot see a stale-response bug, a wrong request body or a quoting
// mistake, and this page keeps a lot of state across async calls. These tests cover:
//
//   * the model list: refreshes never overlap, the newest answer wins, and it is re-read about
//     every five seconds both in front (1 s ticks) and in the background (5 s ticks);
//   * the router buttons: the request each one sends, and the second click Unload needs;
//   * the copy-paste snippets: every value is quoted for its target (checked by running the shell
//     snippets in a real bash, and by parsing the YAML and JSON ones back);
//   * the test message: Enter held down starts one request, not one per key repeat;
//   * LoRA and graft picking: read from a router model's arguments, sent by the test message and
//     written into the snippets; using the panel keeps it open when the first request lands;
//   * the request timeline: a router switching models, or a lane report that fails, does not merge
//     two different requests that happen to share a lane and a number.
//
// No dependencies and no browser: node tests/dashboard.behavior.test.mjs
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, existsSync, rmSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import vm from "node:vm";

const file = (name) => readFileSync(new URL("../src/serve/dashboard/" + name, import.meta.url), "utf8");
// As cmake/EmbedFile.cmake builds the page.
const html = file("dashboard.html").replace(/\/\*@include (\S+)\*\//g, (_, name) => file(name));
const source = html.match(/<script>\n([\s\S]*?)<\/script>/)[1];

// ---- A DOM that accepts everything the page does and remembers what it was told ---------------
function makeClassList() {
  const set = new Set();
  return {
    add: (...c) => c.forEach((x) => set.add(x)),
    remove: (...c) => c.forEach((x) => set.delete(x)),
    toggle(c, force) { const on = force === undefined ? !set.has(c) : !!force; if (on) set.add(c); else set.delete(c); return on; },
    contains: (c) => set.has(c),
  };
}
// Canvas drawing: the stub has zero width, so the page skips drawing; this only covers the favicon.
const ctx2d = new Proxy({}, { get: (t, p) => (p in t ? t[p] : () => ({ width: 0 })), set: (t, p, v) => { t[p] = v; return true; } });

function makeElement(tag) {
  const listeners = {};
  const el = {
    tagName: String(tag).toUpperCase(), children: [], dataset: {}, style: {}, attrs: {}, listeners,
    textContent: "", className: "", value: "", hidden: false, open: false, disabled: false,
    clientWidth: 0, clientHeight: 0, offsetWidth: 0, offsetLeft: 0, offsetTop: 0,
    title: "", placeholder: "", href: "", download: "", type: "", colSpan: 1, tabIndex: 0,
    classList: makeClassList(),
    addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
    removeEventListener() {},
    dispatch(type, extra = {}) {
      const ev = { type, target: el, currentTarget: el, key: "", preventDefault() {}, ...extra };
      for (const f of listeners[type] || []) f(ev);
      return ev;
    },
    click() { return el.dispatch("click"); },
    append(...n) { el.children.push(...n); },
    appendChild(n) { el.children.push(n); return n; },
    replaceChildren(...n) { el.children = n; },
    remove() {},
    insertRow() { const r = makeElement("tr"); el.children.push(r); return r; },
    setAttribute(k, v) { el.attrs[k] = String(v); },
    getAttribute(k) { return k in el.attrs ? el.attrs[k] : null; },
    querySelector() { return makeElement("div"); },
    querySelectorAll() { return []; },
    focus() {}, select() {}, scrollIntoView() {},
    getContext() { return ctx2d; },
    toDataURL() { return "data:image/png;base64,"; },
    getBoundingClientRect() { return { left: 0, top: 0, right: 0, bottom: 0, width: 0, height: 0 }; },
  };
  Object.defineProperty(el, "cells", { get: () => el.children });
  return el;
}

const byId = new Map();
const dom = (id) => { if (!byId.has(id)) byId.set(id, makeElement("div")); return byId.get(id); };

// ---- The page's surroundings ----------------------------------------------------------------
const clock = { now: 1_700_000_000_000 };
class FakeDate extends Date { static now() { return clock.now; } }

const timers = [];
const storage = new Map();
const clipboard = [];

// Scripted server: handlers are keyed "METHOD /path" and may return a promise to hold an answer.
const reply = (status, body, headers = {}) => ({ ok: status >= 200 && status < 300, status,
  headers: { get: (k) => headers[k] ?? null }, text: async () => (typeof body === "string" ? body : JSON.stringify(body)) });
const fetchLog = [];
const handlers = {};
async function fetchMock(url, init = {}) {
  const method = init.method || "GET";
  fetchLog.push({ url, method, headers: init.headers || {}, body: init.body === undefined ? undefined : JSON.parse(init.body) });
  const h = handlers[`${method} ${url}`];
  return h ? h(init) : reply(404, { error: { message: "no route " + url } });
}
const count = (method, url) => fetchLog.filter((f) => f.method === method && f.url === url).length;

// A router names the model that answered each status request in X-Ninfer-Model.
const server = { model: "Alpha", slots: [], slotsStatus: 200, beforeSlots: null };
const modelList = (rows) => ({
  object: "list",
  data: rows.map(([id, st]) => ({ id, object: "model", max_model_len: 4096, context_length: 4096,
    architecture: { input_modalities: ["text"] }, aliases: [], status: { value: st } })),
});
const lane = (id, req, state = "decoding") => ({ id, state, request_id: req, prompt_tokens: 10, prompt_done: 10, reused: 0,
  generated: 5, n_ctx: 100, n_ctx_used: 15, tokens_per_second: 1, drafted: 0, accepted: 0 });
const METRICS = "ninfer_decode_tokens_total 100\nninfer_prefill_tokens_total 100\nninfer_spec_decode_draft_window 0\n";
function resetServer() {
  handlers["GET /metrics"] = () => reply(200, METRICS);
  handlers["GET /v1/load"] = () => { const model = server.model; return reply(200, { model, requests: { running: 0, waiting: 0, queue_total: 0 },
    capacity: { max_concurrency: 2, kv_capacity_tokens: 1000 }, occupancy: { device_main_kv_tokens: 10 } }, { "X-Ninfer-Model": model }); };
  handlers["GET /slots"] = () => {
    if (server.beforeSlots) { const f = server.beforeSlots; server.beforeSlots = null; f(); }   // a request lands between the two reads
    return server.slotsStatus === 200 ? reply(200, server.slots, { "X-Ninfer-Model": server.model }) : reply(server.slotsStatus, { error: { message: "model is unloaded" } });
  };
  handlers["GET /v1/models"] = () => reply(200, modelList([["Alpha", "loaded"], ["Beta", "unloaded"]]));
}
resetServer();

const documentStub = {
  hidden: false, title: "", fullscreenElement: null,
  body: makeElement("body"), documentElement: makeElement("html"),
  getElementById: dom, createElement: makeElement, createTextNode: (t) => ({ textContent: String(t) }),
  querySelectorAll: () => [], querySelector: () => makeElement("div"),
  addEventListener() {},
};
documentStub.documentElement.requestFullscreen = () => Promise.resolve();

const sandbox = {
  document: documentStub,
  window: { addEventListener() {}, devicePixelRatio: 1 },
  location: { origin: "http://dashboard.test:8080", host: "dashboard.test:8080", hash: "", pathname: "/dashboard", search: "" },
  history: { replaceState() {} },
  localStorage: { getItem: (k) => (storage.has(k) ? storage.get(k) : null), setItem: (k, v) => storage.set(k, String(v)), removeItem: (k) => storage.delete(k) },
  navigator: { clipboard: { writeText: async (t) => { clipboard.push(t); } } },
  fetch: fetchMock,
  requestAnimationFrame: () => 1,
  getComputedStyle: () => ({ getPropertyValue: () => "#000000" }),
  Date: FakeDate, URL, Blob, URLSearchParams, console,
  setTimeout: (fn, ms) => { timers.push({ fn, ms }); return timers.length; }, clearTimeout() {},
  setInterval: (fn, ms) => { timers.push({ fn, ms, repeat: true }); return timers.length; }, clearInterval() {},
};
const ctx = vm.createContext(sandbox);
vm.runInContext(source, ctx, { filename: "dashboard.html inline script" });
// `let` and `const` at the top of the page's script are visible to later scripts in the same context.
const run = (code) => vm.runInContext(code, ctx);
const settle = async () => { for (let i = 0; i < 6; i++) await new Promise((r) => setImmediate(r)); };
const deferred = () => { let resolve; const promise = new Promise((r) => { resolve = r; }); return { promise, resolve }; };

// ---- Tests ----------------------------------------------------------------------------------
const tests = [];
const test = (name, fn) => tests.push({ name, fn });

test("the page starts, polls once and titles the tab", async () => {
  await settle();
  assert.ok(count("GET", "/metrics") >= 1 && count("GET", "/v1/load") >= 1 && count("GET", "/slots") >= 1 && count("GET", "/v1/models") >= 1);
  assert.match(documentStub.title, /NInfer$/);
});

test("model list: refreshes never overlap and the newest answer wins", async () => {
  await settle();
  const held = [];
  let live = 0, maxLive = 0;
  handlers["GET /v1/models"] = () => {
    live++; maxLive = Math.max(maxLive, live);
    const d = deferred(); held.push(d);
    return d.promise.then((body) => { live--; return reply(200, body); });
  };
  const before = count("GET", "/v1/models");
  const poll = ctx.refreshModels();     // the periodic poll
  const action = ctx.refreshModels();   // an action asking again while the poll's request is out
  assert.equal(count("GET", "/v1/models") - before, 1, "the second refresh must wait for the first, not run alongside it");
  held[0].resolve(modelList([["Alpha", "loaded"]]));          // the slow, older answer
  await settle();
  assert.equal(count("GET", "/v1/models") - before, 2, "a refresh asked for during another runs after it, so it sees the later state");
  held[1].resolve(modelList([["Alpha", "unloaded"]]));        // the state after the action
  await poll; await action; await settle();
  assert.equal(run("models")[0].status.value, "unloaded", "the older answer must not overwrite the newer one");
  assert.equal(maxLive, 1, "never two list requests in flight");
  resetServer();
});

test("model list: read about every five seconds in the background and in front, every second while loading", async () => {
  await settle();
  const refreshes = async (stepMs, ticks) => {
    const each = [];
    for (let i = 0; i < ticks; i++) {
      clock.now += stepMs;
      const before = count("GET", "/v1/models");
      await ctx.tick(); await settle();
      each.push(count("GET", "/v1/models") - before);
    }
    return each;
  };
  run("lastModelsAt = 0");
  await refreshes(1000, 1);   // due: starts the run from a known point
  // Background: the page ticks every 5 s, and every tick must refresh (the old once-per-five-polls rule made it 25 s).
  assert.deepEqual(await refreshes(5000, 6), [1, 1, 1, 1, 1, 1]);
  // In front: ticks every 1 s, one refresh in each run of five.
  const front = await refreshes(1000, 20);
  assert.equal(front.reduce((a, b) => a + b, 0), 4);
  assert.ok(front.every((n) => n <= 1));
  // While a model is loading the list is read on every tick.
  handlers["GET /v1/models"] = () => reply(200, modelList([["Alpha", "loading"]]));
  await refreshes(5000, 1);   // sees the loading state
  assert.equal(run("modelsBusy"), true);
  assert.deepEqual(await refreshes(1000, 5), [1, 1, 1, 1, 1]);
  resetServer();
  await refreshes(5000, 1);
});

test("router buttons send the right request, and Unload needs a second click", async () => {
  await settle();
  run("apiKey = 'k1'");
  const lastPost = () => fetchLog.filter((f) => f.method === "POST").at(-1);
  handlers["POST /models/load"] = () => reply(200, { success: true });
  handlers["POST /models/sleep"] = () => reply(200, { success: true });
  handlers["POST /models/unload"] = () => reply(200, { success: true });

  await ctx.modelAction("Beta", "load");
  assert.deepEqual([lastPost().url, lastPost().body], ["/models/load", { model: "Beta" }]);
  assert.equal(lastPost().headers.Authorization, "Bearer k1");
  assert.equal(lastPost().headers["Content-Type"], "application/json");
  await ctx.modelAction("Beta", "sleep", { hold: false });
  assert.deepEqual([lastPost().url, lastPost().body], ["/models/sleep", { model: "Beta", hold: false }]);
  await ctx.modelAction("Beta", "unload");
  assert.deepEqual([lastPost().url, lastPost().body], ["/models/unload", { model: "Beta" }]);

  const posts = () => count("POST", "/models/unload");
  const unloadButton = () => ctx.actionButtons({ id: "Beta", status: { value: "loaded" } }).children.find((b) => /unload/i.test(b.textContent));
  const before = posts();
  let button = unloadButton();
  assert.equal(button.textContent, "Unload");
  button.click();
  assert.equal(posts(), before, "the first click only arms the button");
  button = unloadButton();
  assert.equal(button.textContent, "Confirm unload");
  button.click(); await settle();
  assert.equal(posts(), before + 1, "the second click unloads");

  handlers["POST /models/load"] = () => reply(503, { error: { message: "not enough memory" } });
  await ctx.modelAction("Beta", "load");
  assert.equal(dom("models-note").textContent, "not enough memory");
  assert.equal(dom("models-note").className, "note error");
  run("apiKey = ''");
  resetServer();
});

test("snippets quote every value for the shell or file they go into", async () => {
  await settle();
  const dir = mkdtempSync(join(tmpdir(), "dash-snippets-"));
  try {
    const marks = [join(dir, "ran1"), join(dir, "ran2"), join(dir, "ran3")];
    // Hostile on purpose: quotes, command substitution, backticks, a newline, a backslash.
    const id = `m'$(touch ${marks[0]})\`touch ${marks[1]}\`"\\n x`;
    const key = `k'ey"$(touch ${marks[2]})\n;echo pwned`;
    run(`apiKey = ${JSON.stringify(key)}`);
    const base = "http://dashboard.test:8080/v1";
    const origin = "http://dashboard.test:8080";
    const snippet = (kind) => ctx.snippetFor(kind, base, id, { context_length: 4096, architecture: { input_modalities: ["text", "image"] } });

    const bash = spawnSync("bash", ["-c", "true"]);
    const haveBash = !bash.error && bash.status === 0;
    if (haveBash) {
      const sh = (script) => {
        // Through stdin: Windows rewrites the backslashes and quotes of a command-line argument.
        const r = spawnSync("bash", ["-s"], { input: script, encoding: "utf8" });
        assert.equal(r.status, 0, r.stderr);
        return r.stdout.split("\0");
      };
      // Environment variables read back exactly as written.
      let out = sh(snippet("env") + '\nprintf "%s\\0%s\\0%s" "$OPENAI_BASE_URL" "$OPENAI_API_KEY" "$OPENAI_MODEL"');
      assert.deepEqual(out, [base, key, id]);
      out = sh("claude() { :; }\n" + snippet("claude") + '\nprintf "%s\\0%s\\0%s" "$ANTHROPIC_BASE_URL" "$ANTHROPIC_AUTH_TOKEN" "$ANTHROPIC_MODEL"');
      assert.deepEqual(out, [origin, key, id]);
      // curl receives each argument whole, and the JSON body names the model.
      out = sh("curl() { printf '%s\\0' \"$@\"; }\n" + snippet("curl"));
      assert.deepEqual(out.slice(0, 6), [base + "/chat/completions", "-H", "Authorization: Bearer " + key, "-H", "Content-Type: application/json", "-d"]);
      assert.equal(JSON.parse(out[6]).model, id);
      for (const m of marks) assert.equal(existsSync(m), false, "a snippet ran a command from the model name or key: " + m);
    } else {
      console.log("  note: no bash here, so the shell round trip was not run (CI has bash)");
    }

    // The YAML entry uses double-quoted strings, which YAML reads as JSON does.
    const yaml = snippet("continue");
    const field = (name) => JSON.parse(new RegExp(`^\\s*(?:- )?${name}: (".*")$`, "m").exec(yaml)[1]);
    assert.deepEqual([field("name"), field("model"), field("apiBase"), field("apiKey")], [id, id, base, key]);
    // Python string literals; JSON and the Pi and generic configs parse as pasted.
    const py = snippet("python");
    assert.equal(JSON.parse(/model=("(?:[^"\\]|\\.)*"),/.exec(py)[1]), id);
    assert.equal(JSON.parse(snippet("json")).model, id);
    const pi = JSON.parse(snippet("pi"));
    assert.equal(pi.providers.ninfer.models[0].id, id);
    assert.equal(pi.providers.ninfer.apiKey, key);
    assert.deepEqual(pi.providers.ninfer.models[0].input, ["text", "image"]);
  } finally {
    rmSync(dir, { recursive: true, force: true });
    run("apiKey = ''");
  }
});

test("test message: holding Enter sends one request, and the next send works after it", async () => {
  await settle();
  dom("f-model").textContent = "Alpha";
  const held = deferred();
  handlers["POST /v1/chat/completions"] = () => held.promise.then((b) => reply(200, b));
  const before = count("POST", "/v1/chat/completions");
  ctx.sendTest();
  ctx.sendTest();
  for (let i = 0; i < 5; i++) dom("test-text").dispatch("keydown", { key: "Enter" });   // key repeat
  assert.equal(count("POST", "/v1/chat/completions") - before, 1);
  assert.equal(dom("test-send").disabled, true);
  held.resolve({ choices: [{ message: { content: "Hello there" }, finish_reason: "stop" }], usage: { completion_tokens: 3 } });
  await settle();
  assert.equal(count("POST", "/v1/chat/completions") - before, 1, "the answer must not trigger another request");
  assert.equal(dom("test-send").disabled, false);
  assert.equal(dom("test-out").children[0].textContent, "Hello there");
  handlers["POST /v1/chat/completions"] = () => reply(401, { error: { message: "bad key" } });
  await ctx.sendTest();
  assert.equal(count("POST", "/v1/chat/completions") - before, 2);
  assert.match(dom("test-out").textContent, /API key/);
  assert.equal(dom("test-send").disabled, false, "a failed request still frees the button");
});

test("model rows: an alias that stands for a variant is folded into its chip, and name-only clients get the alias", async () => {
  await settle();
  const list = modelList([["Alpha", "loaded"]]);
  list.data[0].aliases = ["al", "al-heretic", "al-both"];
  list.data[0].alias_fields = { "al-heretic": { lora: "heretic" }, "al-both": { lora: "heretic", graft: "uncensored" } };
  list.data[0].status.args = ["--lora", "heretic=/l", "--lora", "pi=/p", "--graft", "uncensored=/v"];
  handlers["GET /v1/models"] = () => reply(200, list);
  try {
    await ctx.refreshModels();
    await settle();
    const all = [];
    const walk = (el) => { all.push(el); for (const c of el.children || []) if (c && typeof c === "object") walk(c); };
    walk(dom("models"));
    const texts = all.map((el) => String(el.textContent));
    assert.ok(texts.includes("al"), "a plain alias is listed");
    assert.ok(!texts.includes("al-heretic"), "an alias with fields is not also listed as a plain alias");
    const chips = all.filter((el) => String(el.className).includes("variant")).map((el) => el.textContent);
    assert.deepEqual(chips, ["LoRA heretic · al-heretic", "LoRA heretic + graft uncensored · al-both", "LoRA pi", "graft uncensored"],
      "one chip per variant: the heretic LoRA is not shown twice");
    all.find((el) => el.textContent === "LoRA heretic · al-heretic").click();
    assert.equal(dom("f-lora").value, "heretic", "a variant chip picks it below");
    run("$('snip-kind').value = 'claude'; renderConnect()");
    assert.match(dom("snippet").textContent, /ANTHROPIC_MODEL='al-heretic'/, "a name-only client is given the alias");
    assert.match(dom("connect-hint").textContent, /Uses the model name al-heretic/);
    run("$('snip-kind').value = 'curl'; renderConnect()");
    assert.match(dom("snippet").textContent, /"model":"Alpha","lora":"heretic"/, "curl still names the model and the field");
  } finally {
    resetServer();
    run("pickedLora = null; pickedGraft = null; setupInUse = false; $('snip-kind').value = 'curl'");
  }
});

test("variant chips: combined grafts, server defaults and switching chips all give the request the chip names", async () => {
  await settle();
  const list = modelList([["Alpha", "loaded"]]);
  list.data[0].aliases = ["a-combo", "a-full", "a-pi"];
  list.data[0].alias_fields = { "a-combo": { graft: "persona+uncensored" }, "a-full": { lora: "heretic", graft: "uncensored" }, "a-pi": { lora: "pi" } };
  list.data[0].status.args = ["--lora", "heretic=/h", "--lora", "pi=/p", "--graft", "persona=/q", "--graft", "uncensored=/v", "--default-graft", "uncensored"];
  handlers["GET /v1/models"] = () => reply(200, list);
  try {
    await ctx.refreshModels();
    await settle();
    const all = [];
    const walk = (el) => { all.push(el); for (const c of el.children || []) if (c && typeof c === "object") walk(c); };
    walk(dom("models"));
    const chip = (alias) => all.find((el) => String(el.className).includes("variant") && String(el.textContent).includes("· " + alias));
    const fields = () => ({ ...ctx.variantFields(list.data[0]) });

    // A combined graft an alias stands for is kept: picker option, request field.
    chip("a-combo").click();
    assert.equal(dom("f-graft").value, "persona+uncensored");
    assert.ok(JSON.parse(dom("f-graft").dataset.options).some(([v]) => v === "persona+uncensored"), "the picker offers it");
    assert.deepEqual(fields(), { graft: "persona+uncensored" });
    assert.match(dom("snippet").textContent, /"graft":"persona\+uncensored"/);

    // Switching to a LoRA-only chip clears the graft back to the server's default.
    chip("a-pi").click();
    assert.deepEqual(fields(), { lora: "pi" }, "no graft left over from the previous chip");

    // An alias naming a field equal to the server default still serves name-only clients.
    chip("a-full").click();
    assert.deepEqual(fields(), { lora: "heretic" }, "the default graft is not repeated in the request");
    run("$('snip-kind').value = 'claude'; renderConnect()");
    assert.match(dom("snippet").textContent, /ANTHROPIC_MODEL='a-full'/, "matched on the fields after defaults");
  } finally {
    resetServer();
    run("pickedLora = null; pickedGraft = null; setupInUse = false; $('snip-kind').value = 'curl'");
  }
});

test("LoRA and graft: read from the router's arguments, sent by the test message and the snippets", async () => {
  await settle();
  const withVariants = modelList([["Alpha", "loaded"], ["Beta", "unloaded"]]);
  withVariants.data[1].status.args = ["--spec", "mtp", "--lora", "heretic=/m/loras/h", "--lora", "pi=/m/loras/pi",
    "--graft", "uncensored=/m/v.gguf", "--default-lora", "pi"];
  handlers["GET /v1/models"] = () => reply(200, withVariants);
  try {
    await ctx.refreshModels();
    await settle();
    assert.deepEqual({ ...ctx.variantsOf({ loras: ["a", "b"], default_lora: "b", grafts: ["g"], default_graft: "" }) },
      { lora: ["a", "b"], graft: ["g"], defaultLora: "b", defaultGraft: "" }, "a single-model server names them itself");
    const v = ctx.variantsOf(withVariants.data[1]);
    assert.deepEqual([[...v.lora], [...v.graft], v.defaultLora, v.defaultGraft], [["heretic", "pi"], ["uncensored"], "pi", ""]);
    assert.deepEqual(Object.keys(ctx.variantFields(withVariants.data[1])), [], "the server default adds no field");

    ctx.pickModel("Beta", "heretic");
    assert.equal(dom("f-model").textContent, "Beta");
    assert.equal(dom("lora-row").hidden, false);
    assert.equal(dom("f-lora").value, "heretic");
    const curl = dom("snippet").textContent;
    assert.match(curl, /"lora":"heretic"/);
    run("$('snip-kind').value = 'python'; renderConnect()");
    assert.match(dom("snippet").textContent, /extra_body=\{"lora":"heretic"\}/);
    run("$('snip-kind').value = 'claude'; renderConnect()");
    assert.match(dom("connect-hint").textContent, /cannot add "lora": "heretic"/);
    run("$('snip-kind').value = 'curl'");

    // Opting out of a server default sends an explicit empty name.
    dom("f-lora").value = "";
    dom("f-lora").dispatch("change");
    assert.deepEqual({ ...ctx.variantFields(withVariants.data[1]) }, { lora: "" });

    dom("f-lora").value = "heretic";
    dom("f-lora").dispatch("change");
    dom("f-graft").value = "uncensored";
    dom("f-graft").dispatch("change");
    handlers["POST /v1/chat/completions"] = () => reply(200, { choices: [{ message: { content: "ok" }, finish_reason: "stop" }] });
    await ctx.sendTest();
    const sent = fetchLog.filter((f) => f.method === "POST" && f.url === "/v1/chat/completions").at(-1).body;
    assert.deepEqual([sent.model, sent.lora, sent.graft], ["Beta", "heretic", "uncensored"]);

    // A model without adapters keeps the LoRA picker (disabled, saying how to add one), hides the
    // graft picker, and adds nothing to the request.
    ctx.pickModel("Alpha");
    assert.equal(dom("lora-row").hidden, false);
    assert.equal(dom("f-lora").disabled, true);
    assert.match(dom("lora-note").children.map((c) => c.textContent).join(""), /--lora NAME=PATH/);
    assert.equal(dom("graft-row").hidden, true);
    assert.doesNotMatch(dom("snippet").textContent, /lora|graft/);
  } finally {
    resetServer();
    run("pickedLora = null; pickedGraft = null; setupInUse = false");
  }
});

test("graft: a combined server default is offered, shown and restorable", async () => {
  await settle();
  const list = modelList([["Alpha", "loaded"]]);
  list.data[0].status.args = ["--graft", "persona=/m/p.bin", "--graft", "uncensored=/m/v.gguf", "--default-graft", "persona+uncensored"];
  handlers["GET /v1/models"] = () => reply(200, list);
  try {
    await ctx.refreshModels();
    await settle();
    ctx.pickModel("Alpha");
    const values = () => dom("f-graft").children.map((o) => o.value);
    assert.deepEqual(values(), ["", "persona+uncensored", "persona", "uncensored"]);
    assert.equal(dom("f-graft").value, "persona+uncensored", "the combined default is shown, not None");
    assert.deepEqual(Object.keys(ctx.variantFields(list.data[0])), [], "the default adds no field");
    dom("f-graft").value = "persona";
    dom("f-graft").dispatch("change");
    assert.deepEqual({ ...ctx.variantFields(list.data[0]) }, { graft: "persona" });
    dom("f-graft").value = "persona+uncensored";
    dom("f-graft").dispatch("change");
    assert.deepEqual(Object.keys(ctx.variantFields(list.data[0])), [], "going back to the default adds no field");
    dom("f-graft").value = "";
    dom("f-graft").dispatch("change");
    assert.deepEqual({ ...ctx.variantFields(list.data[0]) }, { graft: "" }, "None opts out of the default");
  } finally {
    resetServer();
    run("pickedLora = null; pickedGraft = null; setupInUse = false");
  }
});

test("setup panel: the first request closes it by itself, unless the user is using it", async () => {
  await settle();
  storage.delete("ninfer-dashboard-setup");
  run("setupPref = null; setupInUse = false; previous = null");
  const idle = "ninfer_decode_tokens_total 0\nninfer_prefill_tokens_total 0\nninfer_spec_decode_draft_window 0\n";
  handlers["GET /metrics"] = () => reply(200, idle);
  try {
    await ctx.tick();
    assert.equal(dom("setup").open, true, "a server that has served nothing opens it");
    handlers["GET /metrics"] = () => reply(200, METRICS);
    await ctx.tick();
    assert.equal(dom("setup").open, false, "the first request closes it when nobody is using it");

    handlers["GET /metrics"] = () => reply(200, idle);
    run("previous = null");
    await ctx.tick();
    assert.equal(dom("setup").open, true);
    dom("f-model").textContent = "Alpha";
    handlers["POST /v1/chat/completions"] = () => reply(200, { choices: [{ message: { content: "hi" }, finish_reason: "stop" }] });
    await ctx.sendTest();
    handlers["GET /metrics"] = () => reply(200, METRICS);
    await ctx.tick();
    assert.equal(dom("setup").open, true, "the test message's own request must not close the panel it was sent from");
  } finally {
    resetServer();
    run("setupInUse = false");
  }
});

test("timeline: a router switching models never merges two requests that share a lane and a number", async () => {
  await settle();
  const tickOnce = async () => { clock.now += 1000; await ctx.tick(); await settle(); };
  server.model = "Alpha";
  server.slots = [lane(0, 1)];
  await tickOnce();
  const start = run("segments.length");
  assert.equal(run("openSeg.get(0).model"), "Alpha");
  const alpha = run("openSeg.get(0)");
  await tickOnce();
  assert.equal(run("segments.length"), start, "the same request on the same model stays one segment");

  // The router now answers for Beta, whose first request is also number 1 on lane 0.
  server.model = "Beta";
  await tickOnce();
  assert.equal(run("segments.length"), start + 1);
  assert.notEqual(alpha.end, null, "the first model's segment ended at the switch");
  assert.equal(run("openSeg.get(0).model"), "Beta");
  assert.equal(run("laneSeen.get(0).model"), "Beta", "the lane's age restarted for the new model");

  // A failed lane report (the model unloading) ends open work, so a reloaded model's request 1 is new.
  const beta = run("openSeg.get(0)");
  server.slotsStatus = 503;
  await tickOnce();
  assert.notEqual(beta.end, null);
  assert.equal(run("openSeg.size"), 0);
  server.slotsStatus = 200;
  await tickOnce();
  assert.equal(run("segments.length"), start + 2, "the same model's request 1 after a gap is a new segment");
  assert.equal(run("segments.at(-1).pre"), true, "its start is unknown, so its age carries the + mark");
  server.slots = [];
  await tickOnce();
});

test("timeline: /v1/load and /slots answered by different models are never tracked together", async () => {
  await settle();
  const tickOnce = async () => { clock.now += 1000; await ctx.tick(); await settle(); };
  server.model = "Alpha";
  server.slots = [lane(0, 1)];
  await tickOnce();
  const before = run("segments.length");
  const alpha = run("openSeg.get(0)");
  // /v1/load is answered by Alpha, then the router moves to Beta before /slots, whose lane 0 is
  // also on request 1: the pair is torn, and the poll must re-read the lanes (now all Beta's).
  server.beforeSlots = () => { server.model = "Beta"; };
  await tickOnce();  assert.equal(run("openSeg.get(0).model"), "Beta", "the lanes were re-read and filed under the model that answered them");
  assert.notEqual(alpha.end, null);
  assert.equal(run("segments.length"), before + 1);
  assert.equal(run("segments.filter((s) => s.model === 'Alpha' && s.end === null).length"), 0);
  // Still torn after the retry: nothing new is tracked, and open work is ended (it could not be
  // told apart from another model's request with the same lane and number later).
  const beta = run("openSeg.get(0)");
  const handler = handlers["GET /slots"];
  handlers["GET /slots"] = () => reply(200, [lane(0, 7)], { "X-Ninfer-Model": "Gamma" });
  await tickOnce();
  assert.notEqual(beta.end, null);
  assert.equal(run("openSeg.size"), 0);
  assert.equal(run("segments.length"), before + 1);
  handlers["GET /slots"] = handler;
  server.slots = [];
  await tickOnce();
});

test("a torn poll commits nothing, whichever of the three replies came from another model", async () => {
  await settle();
  const tickOnce = async () => { clock.now += 1000; await ctx.tick(); await settle(); };
  const saved = { ...handlers };
  server.model = "Alpha";
  server.slots = [lane(0, 1)];
  const named = (model) => ({ "X-Ninfer-Model": model });
  // The metrics reply comes from Alpha, load and slots from Beta, on every read.
  const slotsNow = [lane(0, 9)];
  handlers["GET /metrics"] = () => reply(200, METRICS, named("Alpha"));
  handlers["GET /v1/load"] = () => reply(200, { model: "Beta", requests: { running: 0, waiting: 0, queue_total: 0 }, capacity: { max_concurrency: 2, kv_capacity_tokens: 1000 }, occupancy: { device_main_kv_tokens: 10 } }, named("Beta"));
  handlers["GET /slots"] = () => reply(200, slotsNow, named("Beta"));
  const loadBefore = run("lastLoad"), slotsBefore = run("lastSlots"), segs = run("segments.length"), samplesBefore = run("samples.length");
  await tickOnce();
  assert.equal(run("lastLoad"), loadBefore, "a torn poll must not update the load state");
  assert.equal(run("lastSlots"), slotsBefore);
  assert.equal(run("segments.length"), segs);
  assert.equal(run("samples.length"), samplesBefore + 1, "one empty sample marks the gap");
  assert.match(dom("status").textContent, /switched models/);
  // The same set agreeing is committed as usual.
  handlers["GET /metrics"] = () => reply(200, METRICS, named("Beta"));
  await tickOnce();
  assert.notEqual(run("lastLoad"), loadBefore);
  Object.assign(handlers, saved);
  server.slots = [];
  await tickOnce();
});

test("metrics: a different answering model starts a new series, and a torn poll closes open work (switch-back)", async () => {
  await settle();
  const tickOnce = async () => { clock.now += 1000; await ctx.tick(); await settle(); };
  const saved = { ...handlers };
  const named = (model) => ({ "X-Ninfer-Model": model });
  const counters = (n) => `ninfer_decode_tokens_total ${n}\nninfer_prefill_tokens_total 100\nninfer_spec_decode_draft_window 0\n`;
  const load = (model) => () => reply(200, { model, requests: { running: 0, waiting: 0, queue_total: 0 }, capacity: { max_concurrency: 2, kv_capacity_tokens: 1000 }, occupancy: { device_main_kv_tokens: 10 } }, named(model));
  const poll = (model, decoded, slots) => {
    handlers["GET /metrics"] = () => reply(200, counters(decoded), named(model));
    handlers["GET /v1/load"] = load(model);
    handlers["GET /slots"] = () => reply(200, slots, named(model));
  };
  // Alpha at 1000 decoded tokens, then Beta (counters at 5): no rate may be made across the two.
  poll("Alpha", 1000, []); await tickOnce();
  poll("Alpha", 1100, []); await tickOnce();
  assert.ok(run("samples.at(-1).decode") > 0, "a rate within one model is computed");
  poll("Beta", 5, []); await tickOnce();
  assert.equal(run("samples.at(-1).decode"), null, "no rate across the model boundary");
  poll("Beta", 55, []); await tickOnce();
  assert.ok(run("samples.at(-1).decode") > 0, "the new series produces rates again");

  // Switch-back through a torn poll: Alpha's request 1 is open, the router answers A then B in one
  // poll (torn), then A again with the same lane and request number: two requests, not one.
  poll("Alpha", 2000, [lane(0, 1)]); await tickOnce();
  const first = run("openSeg.get(0)");
  const count = run("segments.length");
  handlers["GET /metrics"] = () => reply(200, counters(2100), named("Alpha"));
  handlers["GET /v1/load"] = load("Beta");
  handlers["GET /slots"] = () => reply(200, [lane(0, 1)], named("Beta"));
  await tickOnce();
  assert.notEqual(first.end, null, "the torn poll ended the open segment");
  assert.equal(run("openSeg.size"), 0);
  poll("Alpha", 2200, [lane(0, 1)]); await tickOnce();
  assert.equal(run("segments.length"), count + 1, "the request after the switch-back is a new segment");
  assert.notEqual(run("openSeg.get(0)"), first);
  Object.assign(handlers, saved);
  server.slots = []; server.model = "Alpha";
  await tickOnce();
});

test("a model boundary drops the held prefill figure, so the new model never reports the old one's", async () => {
  await settle();
  const tickOnce = async () => { clock.now += 1000; await ctx.tick(); await settle(); };
  const saved = { ...handlers };
  const named = (model) => ({ "X-Ninfer-Model": model });
  const m = (tokens, seconds, prefilling) => `ninfer_decode_tokens_total 1\nninfer_prefill_tokens_total ${tokens}\nninfer_prefill_seconds_total ${seconds}\nninfer_requests_prefilling ${prefilling}\nninfer_spec_decode_draft_window 0\n`;
  const poll = (model, text) => {
    handlers["GET /metrics"] = () => reply(200, text, named(model));
    handlers["GET /v1/load"] = () => reply(200, { model, requests: { running: 0, waiting: 0, queue_total: 0 }, capacity: { max_concurrency: 2, kv_capacity_tokens: 1000 }, occupancy: { device_main_kv_tokens: 10 } }, named(model));
    handlers["GET /slots"] = () => reply(200, [], named(model));
  };
  poll("Alpha", m(1000, 1, 1)); await tickOnce();
  poll("Alpha", m(3000, 2, 1)); await tickOnce();
  assert.equal(run("samples.at(-1).prefill"), 2000, "Alpha's prefill rate");
  poll("Beta", m(10, 0.1, 1)); await tickOnce();   // the boundary: no rate
  poll("Beta", m(10, 0.1, 1)); await tickOnce();   // prefill active, counters not stepped: hold, but not Alpha's figure
  assert.notEqual(run("samples.at(-1).prefill"), 2000);
  Object.assign(handlers, saved);
  server.model = "Alpha"; server.slots = [];
  await tickOnce();
});

test("prefill reads tokens over prefill seconds across the last 10 s, not one unit's speed", async () => {
  await settle();
  const tickOnce = async () => { clock.now += 1000; await ctx.tick(); await settle(); };
  const saved = { ...handlers };
  const m = (tokens, seconds, prefilling) => `ninfer_decode_tokens_total 1\nninfer_prefill_tokens_total ${tokens}\nninfer_prefill_seconds_total ${seconds}\nninfer_requests_prefilling ${prefilling}\nninfer_spec_decode_draft_window 0\n`;
  const at = (text) => { handlers["GET /metrics"] = () => reply(200, text); };
  at(m(0, 0, 0)); await tickOnce();
  at(m(0, 0, 1)); await tickOnce();
  // Units of 300 tok/s and 2,800 tok/s alternate, one a second.
  let tok = 0, sec = 0;
  const units = [[300, 1], [2800, 1], [300, 1], [2800, 1], [300, 1], [2800, 1], [300, 1], [2800, 1], [300, 1], [2800, 1], [300, 1], [2800, 1]];
  for (const [t, s] of units) { tok += t; sec += s; at(m(tok, sec, 1)); await tickOnce(); }
  const v = run("samples.at(-1).prefill");
  assert.ok(v > 1400 && v < 1700, `windowed prefill ${v}, expected about 1,550`);
  at(m(tok, sec + 0.5, 1)); await tickOnce();   // between units: held
  assert.equal(run("samples.at(-1).prefill"), v);
  at(m(tok, sec + 0.5, 0)); await tickOnce();   // idle: 0, and the next run starts over
  assert.equal(run("samples.at(-1).prefill"), 0);
  at(m(tok + 2000, sec + 1.5, 1)); await tickOnce();
  assert.equal(run("samples.at(-1).prefill"), 2000, "a new run does not average in the last one");
  Object.assign(handlers, saved);
  await tickOnce();
});

test("after a pin, the comparison uses only the readings taken since the pin", async () => {
  await settle();
  const now = clock.now;
  run(`samples = [{ t: ${now - 50000}, decode: 100, prefill: 0, accept: null, power: null, temp: null }, { t: ${now - 40000}, decode: 100, prefill: 0, accept: null, power: null, temp: null }, { t: ${now - 1000}, decode: 50, prefill: 0, accept: null, power: null, temp: null }]`);
  assert.equal(run("statsFor('decode', true).median"), 100, "the whole window: the old readings dominate");
  assert.equal(run(`statsFor('decode', true, ${now - 5000}).median`), 50, "since the pin: only the new reading");
  assert.equal(run(`statsFor('decode', true, ${now + 1000})`), null, "nothing since the pin yet");
});

test("a model id the router percent-encodes in its header is decoded back", async () => {
  await settle();
  const tickOnce = async () => { clock.now += 1000; await ctx.tick(); await settle(); };
  const id = "café model\n";
  const saved = { ...handlers };
  const enc = encodeURIComponent(id);
  server.model = id;
  server.slots = [lane(0, 1)];
  handlers["GET /slots"] = () => reply(200, server.slots, { "X-Ninfer-Model": enc });
  await tickOnce();
  assert.equal(run("openSeg.get(0).model"), id);
  Object.assign(handlers, saved);
  server.slots = [];
  await tickOnce();
});

test("key field: shown only when a key is wanted or saved", async () => {
  const metrics = handlers["GET /metrics"];
  await ctx.tick(); await settle();
  const saved = run("apiKey");
  run("apiKey = ''"); await ctx.tick(); await settle();
  assert.equal(dom("keybox").hidden, true);
  handlers["GET /metrics"] = () => reply(401, { error: { message: "no" } });
  await ctx.tick(); await settle();
  assert.equal(dom("keybox").hidden, false);
  handlers["GET /metrics"] = metrics;
  ctx.saved = saved; run("apiKey = saved");
});

test("stage: dots follow what each lane did since the last poll, and never mix two requests", async () => {
  const feed = (req, done, generated, now, model = "A") => { ctx.r = { slots: [{ ...lane(0, req), prompt_tokens: 1000, prompt_done: done, generated }], total: null, power: 1, temp: 1, decode: null, model, now }; run("stageUpdate(r)"); return run("[stage.lanes[0].reading, stage.lanes[0].writing]"); };
  assert.deepEqual([...feed(1, 100, 0, 0)], [0, 0], "nothing to compare with yet");
  assert.deepEqual([...feed(1, 600, 0, 2000)], [250, 0]);
  assert.match(dom("stage-say").textContent, /^Reading a prompt of 1,000 tokens/);
  assert.deepEqual([...feed(1, 1000, 80, 3000)], [0, 80]);
  assert.match(dom("stage-say").textContent, /^Writing a reply/);
  assert.deepEqual([...feed(2, 1000, 500, 4000)], [0, 0], "another request on the lane");
  assert.deepEqual([...feed(2, 1000, 900, 5000, "B")], [0, 0], "another model");
});

test("stage: the counter climbs to the newest total, and starts over with another model", async () => {
  const feed = (total, model) => { ctx.r = { slots: [], total, power: null, temp: null, decode: 0, model, now: 0 }; run("stageUpdate(r)"); };
  feed(1000, "A"); assert.equal(run("stage.shown"), 1000);
  feed(1500, "A"); assert.deepEqual([run("stage.shown"), run("stage.total")], [1000, 1500]);
  feed(1200, "A"); assert.equal(run("stage.shown"), 1200, "a restart");
  feed(9000, "B"); assert.equal(run("stage.shown"), 9000);
  feed(900, "B"); feed(1200, "B"); run("stageUpdate(null)");
  assert.deepEqual([...run("[stage.shown, stage.total]")], [null, null], "a server that is gone leaves nothing to count");
  feed(1300, "B");
  assert.equal(run("stage.shown"), 1300, "and the count goes on where the server is");
});

test("stage: a record needs five seconds, is announced once after the climb, and never the first time", async () => {
  run("said = []; celebrate = (t) => said.push(t); best = null; climb = null; recent = []; stage.total = null");
  const polls = (n, decode) => { for (let i = 0; i < n; i++) { ctx.r = { slots: [], total: null, power: null, temp: null, decode, model: "A", now: i }; run("stageUpdate(r)"); } };
  polls(4, 100); assert.equal(run("best"), null);
  polls(8, 100); polls(6, 0);
  assert.equal(run("best.speed"), 100); assert.equal(run("said.length"), 0, "the first speed beats nothing");
  polls(3, 500); polls(6, 0); assert.equal(run("best.speed"), 100, "three seconds are not enough");
  polls(6, 120); polls(6, 150); assert.equal(run("said.length"), 0, "still climbing");
  polls(6, 0);
  assert.deepEqual([...run("said")], ["🏆 New top speed: 150 tokens/s. The old one was 100."]);
});

// ---- Run -------------------------------------------------------------------------------------
let failed = 0;
for (const t of tests) {
  try { await t.fn(); console.log("PASS " + t.name); }
  catch (e) { failed++; console.log("FAIL " + t.name + "\n  " + (e && e.stack ? e.stack.split("\n").slice(0, 6).join("\n  ") : e)); }
}
console.log(failed ? `${failed} of ${tests.length} failed` : `all ${tests.length} dashboard behaviour tests passed`);
process.exit(failed ? 1 : 0);

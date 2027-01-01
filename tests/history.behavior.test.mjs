// Run the History page's own script (src/serve/dashboard/history.html) in a vm sandbox with a small
// DOM stub and a scripted server, and check what it asks for and shows:
//
//   * history off, history empty, a key wanted: each state says so, and which question it asked;
//   * the periods: whole columns on the reader's local clock, never more than the page can draw, and
//     the earlier period compared only when it was recorded from its start;
//   * zooming into a column asks for exactly that column, and zooming out returns;
//   * a slow older answer never replaces a newer one;
//   * clearing takes two clicks.
//
// No dependencies and no browser: node tests/history.behavior.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

process.env.TZ = "Europe/Paris";   // an offset from UTC, so a local-day mistake shows
const file = (name) => readFileSync(new URL("../src/serve/dashboard/" + name, import.meta.url), "utf8");
const html = file("history.html").replace(/\/\*@include (\S+)\*\//g, (_, name) => file(name));
const source = html.match(/<script>\n([\s\S]*?)<\/script>/)[1];

function makeElement(tag) {
  const listeners = {}, attrs = {}, classes = new Set();
  const el = {
    tagName: tag, children: [], dataset: {}, style: {}, attrs, hidden: false, disabled: false, value: "", textContent: "", className: "",
    clientWidth: 800, clientHeight: 260, offsetWidth: 100, offsetHeight: 50, namespaceURI: "svg",
    classList: { add: (c) => classes.add(c), remove: (c) => classes.delete(c), contains: (c) => classes.has(c),
      toggle: (c, on) => { const want = on === undefined ? !classes.has(c) : on; if (want) classes.add(c); else classes.delete(c); return want; } },
    addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
    async fire(type, extra = {}) { for (const fn of listeners[type] || []) await fn({ key: "", preventDefault() {}, ...extra }); },
    click() { return el.fire("click"); },
    append(...n) { el.children.push(...n); }, replaceChildren(...n) { el.children = n; }, appendChild(n) { el.children.push(n); return n; },
    insertRow() { const r = makeElement("tr"); el.children.push(r); return r; }, after() {}, remove() {}, scrollIntoView() {},
    setAttribute(k, v) { attrs[k] = String(v); }, getAttribute: (k) => attrs[k] ?? null,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 800, height: 260 }),
  };
  return el;
}
const text = (n) => (typeof n === "string" ? n : (n.textContent || "") + n.children.map(text).join(" "));

const SUMMER = Date.parse("2026-07-15T13:20:00Z"), DAY = 86400000;
const COLUMNS = ["seconds", "requests", "failed", "prompt", "cached", "prefill", "prefill_s", "output", "decode", "decode_s", "drafted",
  "accepted", "rounds", "row_rounds", "energy", "energy_s", "temperature", "memory"];
const figures = (output) => COLUMNS.map((c) => (c === "output" || c === "decode" ? output : c === "requests" || c === "decode_s" ? 1 : 0));
const localDay = (ms) => Math.floor((ms + 2 * 3600000) / DAY);

// A page on a server whose history began `sinceDays` ago. `answers` overrides a path's reply.
async function open(sinceDays, answers = {}, hash = "", NOW = SUMMER) {
  const ids = new Map(), asked = [], timers = [];
  const $ = (id) => { if (!ids.has(id)) ids.set(id, makeElement("div")); return ids.get(id); };
  $("sort").value = "newest";
  const since = sinceDays === null ? null : NOW - sinceDays * DAY;
  const summary = { since_ms: since, totals: Object.fromEntries(COLUMNS.map((c, i) => [c, figures(1500)[i]])),
    days: { columns: ["day", ...COLUMNS], rows: since === null ? [] : [[localDay(NOW) - 1, ...figures(500)], [localDay(NOW), ...figures(1000)]] },
    week: { columns: ["hour", ...COLUMNS], rows: [] }, models: { columns: ["model", ...COLUMNS], rows: [["alpha", ...figures(1500)]] },
    records: {}, file: { bytes: 1 << 20, max_bytes: 256 << 20, requests: 2, oldest_request_ms: since } };
  const page = {
    $, asked, url: null,
    params: (path) => asked.filter((a) => a.path === path).map((a) => new URLSearchParams(a.query)),
  };
  async function fetchMock(url, init) {
    const [path, query = ""] = url.split("?"), q = new URLSearchParams(query);
    asked.push({ method: init.method, path, query, key: init.headers.Authorization });
    const made = answers[path] && await answers[path](q, page);
    let [status, body] = made || [200, null];
    if (!made && path === "/v1/history") body = summary;
    if (!made && path === "/v1/history/timeline") {
      const want = (q.get("to") - q.get("from")) / 1000 / q.get("points");
      const bucket = [10, 30, 60, 300, 600, 1800, 3600, 7200, 14400, 21600, 43200, 86400, 604800, 2592000].find((b) => b >= want);
      body = { bucket_s: bucket, columns: ["at", ...COLUMNS], rows: [[Number(q.get("from")), ...figures(100)]] };
    }
    if (!made && path === "/v1/history/requests") body = { total: 0, requests: [] };
    return { ok: status === 200, status, headers: { get: () => null }, text: async () => JSON.stringify(body) };
  }
  class FakeDate extends Date { constructor(...a) { super(...(a.length ? a : [NOW])); } static now() { return NOW; } }
  const storage = new Map();
  const ctx = vm.createContext({
    document: { hidden: false, body: makeElement("body"), documentElement: makeElement("html"), getElementById: $, createElement: makeElement,
      createElementNS: (_, t) => makeElement(t), querySelectorAll: () => [], addEventListener() {} },
    window: { addEventListener() {}, innerWidth: 1200, matchMedia: () => ({ matches: true }) },
    location: { hash, pathname: "/dashboard/history", search: "" }, history: { replaceState: (a, b, url) => { page.url = url; } },
    localStorage: { getItem: (k) => storage.get(k) ?? null, setItem: (k, v) => storage.set(k, v), removeItem: (k) => storage.delete(k) },
    fetch: fetchMock, navigator: {}, performance, Date: FakeDate, URLSearchParams, Intl, console,
    setTimeout: (fn) => timers.push(fn), clearTimeout() {}, setInterval() {}, requestAnimationFrame() {}, cancelAnimationFrame() {},
  });
  vm.runInContext(source, ctx, { filename: "history.html inline script" });
  page.run = (code) => vm.runInContext(code, ctx);
  page.settle = async () => { for (let i = 0; i < 8; i++) await new Promise((r) => setImmediate(r)); };
  await page.settle();
  return page;
}
const shown = (p) => ["off", "none", "page"].filter((id) => !p.$(id).hidden);
const pick = (p, id) => p.$("ranges").children.find((b) => b.dataset.id === id).click();

const tests = {
  async "history off: the page says how to turn it on"() {
    const p = await open(null, { "/v1/history": () => [404, { error: { code: "history_disabled", message: "off" } }] });
    assert.deepEqual(shown(p), ["off"]);
    assert.equal(p.asked.length, 1, "nothing else is worth asking for");
  },
  async "history empty: the page says so"() { assert.deepEqual(shown(await open(null)), ["none"]); },
  async "a refused key shows the key field, and a key from the address is used and dropped from it"() {
    const p = await open(3, { "/v1/history": () => [401, { error: { message: "no" } }] }, "#key=abc&range=30d");
    assert.equal(p.$("keybox").hidden, false);
    assert.equal(p.asked[0].key, "Bearer abc");
    assert.ok(!p.url.includes("abc") && p.url.includes("range=30d"));
  },
  async "periods start on a local column edge and fit the chart"() {
    const p = await open(500);
    for (const [id, most] of [["24h", 49], ["7d", 43], ["30d", 31], ["1y", 53], ["all", 63]]) {
      await pick(p, id); await p.settle();
      const view = p.run("({ n: view.rows.length, from: view.p.from, bucket: view.bucket })");
      assert.ok(view.n > 10 && view.n <= most, `${id}: ${view.n} columns`);
      if (id === "30d") assert.equal((view.from + 2 * 3600000) % DAY, 0, id + " starts at local midnight");
    }
  },
  async "days keep to the clock across its changes"() {
    const spring = Date.parse("2026-03-29T01:00:00Z"), autumn = Date.parse("2026-10-25T01:00:00Z");
    const p = await open(40, {}, "#range=30d", Date.parse("2026-11-05T12:00:00Z"));
    assert.equal(p.params("/v1/history").at(-1).get("tz"), `60,${spring}:120,${autumn}:60`);
    const starts = p.run("view.rows.map((r) => [new Date(r.t).getHours(), new Date(r.t).getDate()].join())");
    assert.ok(starts.every((s) => s.startsWith("0,")) && new Set(starts).size === starts.length && starts.length === 30, starts.join(" "));
    assert.equal(p.run("view.rows[0].output"), 100, "the server's columns land on the page's");
    const i = starts.indexOf("0,25");
    p.run(`zoomTo(${i})`); await p.settle();
    const q = p.params("/v1/history/timeline").at(-1);
    assert.equal(q.get("to") - q.get("from"), 25 * 3600000, "the day the clocks go back has 25 hours");
  },
  async "the period before is compared only when all of it was recorded"() {
    const old = await open(20), young = await open(10);
    assert.equal(old.params("/v1/history/timeline").length, 2);
    assert.match(text(old.$("figures")), /same as before/);
    assert.doesNotMatch(text(young.$("figures")), /same as before|▲|▼/);
    const from = old.run("view.p.from - (view.p.to - view.p.from)"), late = await open((SUMMER - from - 3600000) / DAY);
    assert.doesNotMatch(text(late.$("figures")), /same as before|▲|▼/, "an hour short");
  },
  async "a click on a column zooms to it, and back out"() {
    const p = await open(40, {}, "#range=30d");
    const at = p.run("view.rows[3].t");
    p.run("zoomTo(3)"); await p.settle();
    const q = p.params("/v1/history/timeline").at(-1);
    assert.deepEqual([Number(q.get("from")), Number(q.get("to"))], [at, at + DAY]);
    assert.ok(p.run("view.rows.length") > 20, "a day is shown in parts");
    assert.equal(p.$("zoom-out").hidden, false);
    await p.$("zoom-out").click(); await p.settle();
    assert.equal(p.$("zoom-out").hidden, true);
    assert.equal(p.run("view.bucket"), DAY);
  },
  async "a slow older answer does not replace a newer one"() {
    let hold = null;
    const p = await open(40, { "/v1/history/requests": (q, page) => {
      if (page.stall) { page.stall = false; return new Promise((r) => { hold = () => r([200, { total: 7, requests: [] }]); }); }
      return [200, { total: 2, requests: [] }];
    } });
    p.stall = true;
    pick(p, "24h"); await p.settle();
    pick(p, "30d"); await p.settle();
    hold(); await p.settle();
    assert.equal(p.run("view.bucket"), DAY);
    assert.match(p.$("req-count").textContent, /^2 /);
  },
  async "clearing takes two clicks"() {
    const p = await open(5, { "/v1/history/clear": () => [200, { cleared: true }] });
    const clears = () => p.asked.filter((a) => a.path === "/v1/history/clear").length;
    await p.$("clear").click(); await p.settle();
    assert.equal(clears(), 0);
    assert.match(p.$("clear").textContent, /again/);
    await p.$("clear").click(); await p.settle();
    assert.equal(clears(), 1);
  },
};
let failed = 0;
for (const [name, fn] of Object.entries(tests)) {
  try { await fn(); console.log("PASS " + name); } catch (e) { failed++; console.log("FAIL " + name + "\n  " + String(e.stack).split("\n").join("\n  ")); }
}
if (failed) { console.log(failed + " failed"); process.exit(1); }
console.log("all " + Object.keys(tests).length + " history page tests passed");

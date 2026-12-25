// Opens site/big.html in jsdom with the tiny test model in place of the real one.
// node tools/test-big-page.mjs SITE_DIR TINY.gguf   (JSDOM_PATH: path to the jsdom package)
const { JSDOM, VirtualConsole } = (await import(process.env.JSDOM_PATH || "jsdom")).default ?? (await import(process.env.JSDOM_PATH || "jsdom"));
const vc = new VirtualConsole(); vc.on("jsdomError", (e) => console.log("jsdom error:", e.message)); vc.on("error", (...a) => console.log("page error:", ...a)); vc.on("log", (...a) => console.log("page:", ...a));
import fs from "node:fs";
import path from "node:path";
const site = process.argv[2];
const tiny = fs.readFileSync(process.argv[3]);
const velojs = fs.readFileSync(path.join(site, "velo.js"), "utf8");
const html = fs.readFileSync(path.join(site, "big.html"), "utf8").replace('<script src="velo.js"></script>', () => "<script>" + velojs + "</script>");
const dom = new JSDOM(html, {
  url: "https://velogpt.test/big.html",
  virtualConsole: vc, runScripts: "dangerously", pretendToBeVisual: true,
  beforeParse(w) {
    w.TextEncoder = TextEncoder; w.TextDecoder = TextDecoder; w.Response = Response; w.ReadableStream = ReadableStream;
    w.fetch = async (url) => {
      if (String(url).includes("huggingface.co")) return new Response(tiny, { headers: { "content-length": String(tiny.length) } });
      throw new Error("unexpected fetch " + url);
    };
  },
});
const w = dom.window;
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
for (let i = 0; i < 100 && w.document.getElementById("velo-loading"); i++) await wait(100);
if (w.document.getElementById("velo-loading")) { console.log("page did not start", w.document.getElementById("velo-error")?.textContent); process.exit(1); }
console.log("button:", w.document.getElementById("load_go_text").textContent);
w.document.getElementById("load_go").click();
for (let i = 0; i < 100 && w.document.getElementById("chat_card").hidden; i++) await wait(100);
console.log("status:", w.document.getElementById("load_status").textContent);
if (w.document.getElementById("chat_card").hidden) { console.log("chat did not open"); process.exit(1); }
w.document.getElementById("chat_input").value = "hello";
w.document.getElementById("chat_send").click();
await wait(3000);
const msgs = [...w.document.querySelectorAll("#chat_log .msg")].map((m) => m.className + ": " + m.textContent.slice(0, 80));
console.log(msgs.join("\n"));
console.log("chat status:", w.document.getElementById("chat_status").textContent);
// language switch
const sel = w.document.getElementById("lang"); sel.value = "pt"; sel.dispatchEvent(new w.Event("change"));
console.log("pt title:", w.document.querySelector("[data-i18n=hero_title]").textContent);
process.exit(msgs.length >= 3 ? 0 : 1);

// Record overview.html frame by frame.
// usage: node capture.mjs <out dir> [device scale factor]
import puppeteer from "puppeteer-core";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [outDir, dsfArg] = process.argv.slice(2);
const DSF = Number(dsfArg || 1.5);
const FRAME_MS = 1000 / 15;      // spacing of the transition frames
const FIRST_HOLD_MS = 2400;      // phase 1 has no transition
const HOLD_MS = 1700;            // time each later phase rests after its transition
const END_HOLD_MS = 4200;

fs.mkdirSync(outDir, { recursive: true });
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  headless: true,
  args: ["--hide-scrollbars"],
});
const page = await browser.newPage();
page.on("pageerror", e => console.log("pageerror", e.message));
await page.setViewport({ width: 1400, height: 700, deviceScaleFactor: DSF });
await page.goto(pathToFileURL(path.resolve("overview.html")).href + "?capture", { waitUntil: "networkidle0" });
await page.waitForFunction("window.__ready === true", { timeout: 20000 });

const nPhases = await page.evaluate(() => window.__phases);
const clip = await page.evaluate(() => {
  const r = document.getElementById("fig").getBoundingClientRect();
  return { x: r.x, y: r.y, width: Math.round(r.width), height: Math.round(r.height) };
});
console.log("phases", nPhases, "clip", clip);

const frames = [];   // { file, delay }
let n = 0;
async function shot(delay) {
  const file = path.join(outDir, `f${String(n++).padStart(4, "0")}.png`);
  await page.screenshot({ path: file, clip });
  frames.push({ file, delay: Math.round(delay) });
}

await shot(FIRST_HOLD_MS);
for (let k = 1; k < nPhases; k++) {
  // start the phase, then freeze its CSS transitions and step through them by hand
  const transMs = await page.evaluate(k => {
    window.__setPhase(k);
    window.__anims = document.getAnimations();
    window.__anims.forEach(a => a.pause());
    return window.__transitionMs(k);
  }, k);
  for (let t = FRAME_MS; t < transMs; t += FRAME_MS) {
    await page.evaluate(t => { window.__anims.forEach(a => { a.currentTime = t; }); }, t);
    await shot(FRAME_MS);
  }
  await page.evaluate(() => { window.__anims.forEach(a => a.finish()); });
  await new Promise(r => setTimeout(r, 50));
  await shot(k === nPhases - 1 ? END_HOLD_MS : HOLD_MS);
}
fs.writeFileSync(path.join(outDir, "frames.json"), JSON.stringify(frames));
console.log("frames", frames.length, "duration", (frames.reduce((s, f) => s + f.delay, 0) / 1000).toFixed(1), "s");
await browser.close();

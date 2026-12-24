import puppeteer from "puppeteer-core";
const APP = process.env.APP_URL ?? "http://localhost:4173/";
import { readFileSync } from "node:fs";
const [, , out, fxDir, parityPath] = process.argv;
const parity = JSON.parse(readFileSync(parityPath, "utf-8"));
const browser = await puppeteer.launch({ executablePath: process.env.CHROME_PATH ?? "C:/Program Files/Google/Chrome/Application/chrome.exe", headless: true });
const page = await browser.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push("pageerror: " + e.message));
page.on("console", (m) => m.type() === "error" && errors.push("console: " + m.text()));
await page.setViewport({ width: 1280, height: 1000 });
await page.goto(APP + "#/boost", { waitUntil: "networkidle0" });
await page.evaluate(() => localStorage.clear());
await page.reload({ waitUntil: "networkidle0" });
await page.waitForFunction(() => !document.querySelector("#acc")?.textContent?.includes("Loading"), { timeout: 60000 });
console.log("acc:", (await page.$eval("#acc", (e) => e.textContent)).replace(/\s+/g, " ").trim().slice(0, 300));

// free tier: 5 files → only 3 scored
const files = parity.map((p) => `${fxDir}/${p.file}`);
let t0 = Date.now();
await (await page.$("#files")).uploadFile(...files.slice(0, 5));
await page.waitForFunction(() => document.querySelector("#status")?.textContent?.startsWith("Done"), { timeout: 120000 });
console.log("free tier:", await page.$eval("#status", (e) => e.textContent), "| cards:", await page.$$eval("figure.photo", (f) => f.length), `| ${Date.now() - t0} ms`);
await page.screenshot({ path: `${out}/5_booster_free.png`, fullPage: true });

// unlock, then all 12 (limit 10) — plus a non-image file
await page.click("#unlock");
await page.waitForSelector("#files");
t0 = Date.now();
await (await page.$("#files")).uploadFile(...files, parityPath);
await page.waitForFunction(() => document.querySelector("#status")?.textContent?.startsWith("Done"), { timeout: 180000 });
console.log("unlocked:", await page.$eval("#status", (e) => e.textContent), "| cards:", await page.$$eval("figure.photo", (f) => f.length), `| ${Date.now() - t0} ms`);
const shown = await page.$$eval("figure.photo", (fs) => fs.map((f) => ({ name: f.querySelector("img").alt, score: Number(f.querySelector(".big").textContent) })));
let maxDiff = 0;
for (const s of shown) {
  const p = parity.find((x) => x.file === s.name);
  const d = Math.abs(p.score - s.score); maxDiff = Math.max(maxDiff, d);
  console.log(`  ${s.name.slice(0, 10)} browser ${s.score}  python ${p.score.toFixed(2)}  diff ${d.toFixed(2)}`);
}
console.log("max |diff| vs python:", maxDiff.toFixed(2));
await page.screenshot({ path: `${out}/6_booster_unlocked.png`, fullPage: true });
console.log("errors:", errors);
await browser.close();

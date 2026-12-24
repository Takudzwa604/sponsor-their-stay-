// Donation-ask bandit on sponsor pages: exploration across sessions, stability within a visit, reward on gift.
import puppeteer from "puppeteer-core";
const APP = process.env.APP_URL ?? "http://localhost:4173/";
const out = process.argv[2];
const browser = await puppeteer.launch({ executablePath: process.env.CHROME_PATH ?? "C:/Program Files/Google/Chrome/Application/chrome.exe", headless: true });
const errors = [];

// Build a sponsor link once
const p0 = await browser.newPage();
p0.on("pageerror", (e) => errors.push(e.message));
await p0.goto(APP, { waitUntil: "networkidle0" });
await p0.waitForSelector("#make:not([disabled])");
await p0.click("#make");
await p0.waitForSelector(".sponsor");
const link = p0.url();
await p0.close();

const chips = (pg) => pg.$$eval("[data-amt]", (bs) => bs.map((b) => b.textContent.trim()));
const armOf = (pg) => pg.$eval("details.why strong", (e) => e.textContent).catch(() => null);
const seen = {};
for (let i = 0; i < 24; i++) {
  const ctx = await browser.createBrowserContext();            // fresh storage = new visitor
  const pg = await ctx.newPage();
  pg.on("pageerror", (e) => errors.push(e.message));
  await pg.goto(link, { waitUntil: "networkidle0" });
  await pg.waitForSelector(".sponsor");
  const ladder = await armOf(pg);
  const framing = await pg.$$eval("details.why strong", (e) => e[1]?.textContent);
  const key = `${ladder}/${framing}`;
  seen[key] = (seen[key] ?? 0) + 1;
  if (i === 0) {
    console.log("first visitor chips:", await chips(pg));
    const before = await chips(pg);
    await pg.click("[data-amt]");
    await pg.waitForSelector("dialog[open]");
    await pg.click('dialog button[value="ok"]');
    await new Promise((r) => setTimeout(r, 300));
    console.log("after gift:", await pg.$eval(".progress + .sub", (e) => e.textContent), "| same ask after re-render:",
      JSON.stringify(before.slice(0, -2)) === JSON.stringify((await chips(pg)).slice(0, -2)));
    const local = await pg.evaluate(() => JSON.parse(localStorage.getItem("sts.ask.local")));
    console.log("local bandit counts:", JSON.stringify(local));
    await pg.reload({ waitUntil: "networkidle0" });
    console.log("same arm after reload in same session:", (await armOf(pg)) === ladder);
    await pg.screenshot({ path: `${out}/8_sponsor_ask.png`, fullPage: true });
    // tampered sessionStorage arm → falls back to a valid arm
    await pg.evaluate(() => { for (const k of Object.keys(sessionStorage)) sessionStorage.setItem(k, "<img src=x onerror=alert(1)>"); });
    await pg.reload({ waitUntil: "networkidle0" });
    console.log("after tampered arm, panel shows:", await armOf(pg));
  }
  await ctx.close();
}
console.log("arms shown to 24 new visitors:", seen);
console.log("errors:", errors);
await browser.close();

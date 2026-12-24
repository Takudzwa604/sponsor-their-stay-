import puppeteer from "puppeteer-core";
const APP = process.env.APP_URL ?? "http://localhost:4173/";
const [, , out, goodImg, weakImg] = process.argv;
const browser = await puppeteer.launch({ executablePath: process.env.CHROME_PATH ?? "C:/Program Files/Google/Chrome/Application/chrome.exe", headless: true });
const page = await browser.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push("pageerror: " + e.message));
page.on("console", (m) => m.type() === "error" && errors.push("console: " + m.text()));
await page.setViewport({ width: 1280, height: 1100 });
await page.goto(APP + "", { waitUntil: "networkidle0" });
await page.waitForSelector("#results .big");
await page.click('[data-ex="Comot (kitten)"]');
await page.waitForSelector("#results .big");
const read = async () => ({
  big: await page.$$eval("#results .big", (els) => els.map((e) => e.textContent)),
  sugg: await page.$$eval("ul.sugg li", (ls) => ls.map((l) => l.textContent.replace(/\s+/g, " ").trim())),
  acc: (await page.$eval("#results details:last-of-type p", (p) => p.textContent)).replace(/\s+/g, " ").trim().slice(0, 140),
});
console.log("no photo:", JSON.stringify(await read()));
for (const [label, img] of [["weak photo", weakImg], ["strong photo", goodImg]]) {
  await (await page.$("#cover")).uploadFile(img);
  await page.waitForSelector(".cover-res", { timeout: 60000 });
  await new Promise((r) => setTimeout(r, 300));
  console.log(label, await page.$eval(".cover-res strong", (e) => e.textContent), JSON.stringify(await read()));
}
await page.screenshot({ path: `${out}/7_builder_cover.png`, fullPage: true });
const before = (await read()).big;
await page.click("#make");
await page.waitForSelector(".sponsor");
console.log("sponsor page text:", await page.$eval(".sponsor p", (e) => e.textContent.replace(/\s+/g, " ").slice(0, 120)), "| builder said", before[0]);
await page.click('a[href^="#/edit/"]');
await page.waitForSelector("#results .big");
console.log("after edit round-trip:", (await read()).big, "| cover shown:", !!(await page.$(".cover-res")));
await page.click("#coverRm");
await new Promise((r) => setTimeout(r, 200));
console.log("after remove:", (await read()).big);
console.log("errors:", errors);
await browser.close();

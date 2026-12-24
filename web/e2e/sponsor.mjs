import puppeteer from "puppeteer-core";
const APP = process.env.APP_URL ?? "http://localhost:4173/";
const out = process.argv[2];
const browser = await puppeteer.launch({ executablePath: process.env.CHROME_PATH ?? "C:/Program Files/Google/Chrome/Application/chrome.exe", headless: true });
const page = await browser.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push("pageerror: " + e.message));
page.on("console", (m) => m.type() === "error" && errors.push("console: " + m.text()));
await page.setViewport({ width: 1280, height: 1000 });
await page.goto(APP + "", { waitUntil: "networkidle0" });
await page.waitForSelector("#results .big");
await page.screenshot({ path: `${out}/1_builder_kopi.png`, fullPage: true });
const read = () => page.$$eval("#results .big", (els) => els.map((e) => e.textContent));
console.log("Kopi:", await read());

// click Milo example
await page.click('[data-ex="Milo (puppy)"]');
await page.waitForSelector("#results .big");
console.log("Milo:", await read());

// edit: change photo count, type → cat
await page.$eval('input[name="PhotoAmt"]', (el) => { el.value = "0"; el.dispatchEvent(new Event("input", { bubbles: true })); });
await new Promise((r) => setTimeout(r, 200));
console.log("Milo 0 photos:", await read());
await page.select('select[name="Type"]', "2");
await new Promise((r) => setTimeout(r, 200));
console.log("as cat:", await read(), "breed:", await page.$eval('select[name="Breed1"]', (e) => e.selectedOptions[0].text));
// empty name disables button
await page.$eval('input[name="Name"]', (el) => { el.value = ""; el.dispatchEvent(new Event("input", { bubbles: true })); });
await new Promise((r) => setTimeout(r, 200));
console.log("button disabled with empty name:", await page.$eval("#make", (b) => b.disabled));

// back to Kopi, make page
await page.click('[data-ex="Kopi (senior dog)"]');
await page.waitForSelector("#make:not([disabled])");
await page.click("#make");
await page.waitForSelector(".sponsor");
await page.screenshot({ path: `${out}/2_sponsor.png`, fullPage: true });
console.log("sponsor title:", await page.$eval("h1", (e) => e.textContent), "|", await page.$eval(".sponsor .sub", (e) => e.textContent));
// donate
await page.click("[data-amt]");
await page.waitForSelector("dialog[open]");
await page.screenshot({ path: `${out}/3_pay.png` });
await page.click('dialog button[value="ok"]');
await new Promise((r) => setTimeout(r, 300));
console.log("after gift:", await page.$eval(".progress + .sub", (e) => e.textContent));
// tampered / broken link
await page.goto(APP + "#/p/garbage!!", { waitUntil: "networkidle0" });
console.log("broken link:", await page.$eval("h2", (e) => e.textContent));
// mobile
await page.setViewport({ width: 390, height: 844 });
await page.goto(APP + "", { waitUntil: "networkidle0" });
await page.waitForSelector("#results .big");
await page.screenshot({ path: `${out}/4_mobile.png`, fullPage: false });
console.log("errors:", errors);
await browser.close();

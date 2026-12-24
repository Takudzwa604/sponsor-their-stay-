import "./style.css";
import { AdoptionModel, type Listing, type Prediction } from "./model/adoption";
import { buildGoal, DEFAULT_COSTS, suggestions, type CostAssumptions } from "./goal";
import { getPhotoModel, renderBooster } from "./booster";
import { askAmounts, chooseArm, recordOutcome, type ArmCounts, type AskPolicy } from "./ask";
import { decodePayload, encodePayload, pageId, sanitizeListing, MAX_DESC, type SponsorPayload } from "./share";

const app = document.getElementById("app")!;
let model: AdoptionModel;
let askPolicy: AskPolicy | null = null;
const ASK_LOCAL = "sts.ask.local";
const loadAskLocal = (): Record<string, ArmCounts> => { try { return JSON.parse(localStorage.getItem(ASK_LOCAL) ?? "{}"); } catch { return {}; } };

/** Pick (once per browser session per page) which ask ladder/framing to show, and count the impression. */
function pageArm(id: string): string | null {
  if (!askPolicy) return null;
  const key = `sts.arm.${id}`;
  const saved = sessionStorage.getItem(key);
  if (saved && askPolicy.arms.some((a) => a.id === saved)) return saved;
  const arm = chooseArm(askPolicy, loadAskLocal());
  sessionStorage.setItem(key, arm);
  localStorage.setItem(ASK_LOCAL, JSON.stringify(recordOutcome(loadAskLocal(), arm, null)));
  return arm;
}

const careSpan = (amount: number, daily: number, name: string) => {
  const d = amount / daily;
  const t = d < 1.5 ? "1 day" : d < 13 ? `${Math.round(d)} days` : d < 50 ? `${Math.round(d / 7)} weeks` : `${Math.round(d / 30)} months`;
  return `≈ ${t} of ${name}'s food & shelter`;
};

// ---------- helpers ----------
const esc = (s: unknown) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]!));
const rm = (n: number) => `RM${Math.round(n).toLocaleString("en-MY")}`;
const pct = (p: number) => `${Math.round(p * 100)}%`;
const ageText = (m: number) => (m < 12 ? `${m} month${m === 1 ? "" : "s"}` : `${Math.floor(m / 12)} year${m >= 24 ? "s" : ""}${m % 12 ? ` ${m % 12} mo` : ""}`);
const BANDS = ["Same day", "1–7 days", "8–30 days", "31–90 days", "100+ days"];
const COLORS = ["—", "Black", "Brown", "Golden", "Yellow", "Cream", "Gray", "White"];

function priority(p: Prediction) {
  if (p.pLongStay >= 0.45) return { cls: "urgent", text: "High priority for sponsors" };
  if (p.pLongStay >= 0.25) return { cls: "mid", text: "Moderate wait expected" };
  return { cls: "ok", text: "Likely to be adopted quickly" };
}

const breedName = (id: number) => model.meta.breeds.find((b) => b.BreedID === id)?.BreedName ?? (id === 0 ? "" : "Unknown breed");
const stateName = (id: number) => model.meta.states.find((s) => s.StateID === id)?.StateName ?? "";

// ---------- examples (synthetic, written for the demo) ----------
const EXAMPLES: Record<string, Partial<Listing>> = {
  "Milo (puppy)": { Type: 1, Name: "Milo", Age: 2, Breed1: 307, Color1: 2, Color2: 7, MaturitySize: 2, Vaccinated: 1, Dewormed: 1, Sterilized: 2, Fee: 0, PhotoAmt: 4, Quantity: 1,
    Description: "Milo is a playful 2 month old puppy rescued from a construction site in Shah Alam. He loves belly rubs, already knows how to sit and gets along with other dogs and kids. Vaccinated and dewormed. Looking for a loving forever home!" },
  "Kopi (senior dog)": { Type: 1, Name: "Kopi", Age: 72, Breed1: 307, Color1: 1, MaturitySize: 3, Vaccinated: 2, Dewormed: 3, Sterilized: 2, Fee: 150, PhotoAmt: 1, Quantity: 1,
    Description: "Black dog, 6 years old. Found near market. Need home urgently." },
  "Comot (kitten)": { Type: 2, Name: "Comot", Age: 4, Breed1: 266, Color1: 6, Color2: 7, MaturitySize: 2, Vaccinated: 1, Dewormed: 1, Sterilized: 2, Fee: 50, PhotoAmt: 3, Quantity: 1,
    Description: "Comot is a sweet grey and white kitten, litter trained and very manja. She was found alone in the rain and is now healthy and ready for adoption." },
};

// ---------- builder ----------
interface BuilderState { l: Listing; r: number; s: string; c: CostAssumptions; ps?: number | null; thumb?: string; psPct?: number }
let state: BuilderState = { l: sanitizeListing(EXAMPLES["Kopi (senior dog)"]), r: 3, s: "", c: { ...DEFAULT_COSTS } };

const opt = (pairs: [number, string][], v: number) => pairs.map(([k, t]) => `<option value="${k}" ${k === v ? "selected" : ""}>${esc(t)}</option>`).join("");
const yesNo: [number, string][] = [[1, "Yes"], [2, "No"], [3, "Not sure"]];

function breedOptions(type: number, v: number, allowNone: boolean) {
  const list = model.meta.breeds.filter((b) => b.Type === type).sort((a, b) => a.BreedName.localeCompare(b.BreedName));
  const common = type === 1 ? [307] : [266, 265, 264];
  const pairs: [number, string][] = [...(allowNone ? [[0, "— none —"] as [number, string]] : []),
    ...common.map((id) => [id, breedName(id)] as [number, string]), ...list.filter((b) => !common.includes(b.BreedID)).map((b) => [b.BreedID, b.BreedName] as [number, string])];
  return opt(pairs, v);
}

function renderBuilder() {
  const l = state.l;
  app.innerHTML = `
  <div class="grid">
    <section class="card">
      <h2>1 · Describe the animal</h2>
      <div class="examples"><span class="sub">Try an example:</span>${Object.keys(EXAMPLES).map((k) => `<button type="button" class="chip" data-ex="${esc(k)}">${esc(k)}</button>`).join("")}</div>
      <form id="f" autocomplete="off">
        <fieldset><legend>Basics</legend>
          <div class="row">
            <label>Name<input name="Name" maxlength="40" value="${esc(l.Name)}" placeholder="e.g. Milo"></label>
            <label>Type<select name="Type">${opt([[1, "Dog"], [2, "Cat"]], l.Type)}</select></label>
            <label>Age (months)<input name="Age" type="number" min="0" max="255" value="${l.Age}"></label>
            <label>Gender<select name="Gender">${opt([[1, "Male"], [2, "Female"], [3, "Mixed group"]], l.Gender)}</select></label>
          </div>
          <div class="row">
            <label>Primary breed<select name="Breed1">${breedOptions(l.Type, l.Breed1, false)}</select></label>
            <label>Secondary breed<select name="Breed2">${breedOptions(l.Type, l.Breed2, true)}</select></label>
            <label>Size when grown<select name="MaturitySize">${opt([[1, "Small"], [2, "Medium"], [3, "Large"], [4, "Extra large"]], l.MaturitySize)}</select></label>
            <label>Fur length<select name="FurLength">${opt([[1, "Short"], [2, "Medium"], [3, "Long"]], l.FurLength)}</select></label>
          </div>
          <div class="row">
            ${[1, 2, 3].map((i) => `<label>Colour ${i}<select name="Color${i}">${opt(COLORS.map((c, k) => [k, c] as [number, string]).filter(([k]) => i > 1 || k > 0), (l as any)[`Color${i}`])}</select></label>`).join("")}
            <label>State<select name="State">${opt(model.meta.states.map((s) => [s.StateID, s.StateName] as [number, string]), l.State)}</select></label>
          </div>
        </fieldset>
        <fieldset><legend>Health</legend>
          <div class="row">
            <label>Vaccinated<select name="Vaccinated">${opt(yesNo, l.Vaccinated)}</select></label>
            <label>Dewormed<select name="Dewormed">${opt(yesNo, l.Dewormed)}</select></label>
            <label>Sterilised<select name="Sterilized">${opt(yesNo, l.Sterilized)}</select></label>
            <label>Health<select name="Health">${opt([[1, "Healthy"], [2, "Minor injury"], [3, "Serious injury"]], l.Health)}</select></label>
          </div>
        </fieldset>
        <fieldset><legend>Listing</legend>
          <div class="row">
            <label>Animals in listing<input name="Quantity" type="number" min="1" max="20" value="${l.Quantity}"></label>
            <label>Adoption fee (RM)<input name="Fee" type="number" min="0" max="3000" value="${l.Fee}"></label>
            <label>Photos<input name="PhotoAmt" type="number" min="0" max="30" value="${l.PhotoAmt}"></label>
            <label>Videos<input name="VideoAmt" type="number" min="0" max="8" value="${l.VideoAmt}"></label>
          </div>
          <div class="cover">
            <label class="drop small" id="coverDrop">
              <input type="file" id="cover" accept="image/jpeg,image/png,image/webp" hidden>
              <span>📷 <u>Add the cover photo</u> (optional): it sharpens the estimate</span>
              <span class="hint">Scored on your device by the Photo Booster model. The photo is never uploaded.</span>
            </label>
            <div id="coverOut"></div>
          </div>
          <label>Description <span class="hint">English, Malay or Chinese · max ${MAX_DESC} characters</span>
            <textarea name="Description" maxlength="${MAX_DESC}">${esc(l.Description)}</textarea></label>
        </fieldset>
        <fieldset><legend>Your rescue</legend>
          <div class="row">
            <label>Rescue / shelter name<input name="shelter" maxlength="60" value="${esc(state.s)}" placeholder="optional"></label>
            <label>Animals you currently list<input name="rescuer" type="number" min="1" max="5000" value="${state.r}"></label>
          </div>
        </fieldset>
      </form>
    </section>
    <section class="card sticky" id="results" aria-live="polite"></section>
  </div>`;

  const f = app.querySelector<HTMLFormElement>("#f")!;
  let t: number | undefined;
  const cover = f.querySelector<HTMLInputElement>("#cover")!;
  cover.addEventListener("change", async () => {
    const file = cover.files?.[0];
    const out = f.querySelector<HTMLElement>("#coverOut")!;
    if (!file) return;
    if (!/^image\/(jpeg|png|webp)$/.test(file.type) || file.size > 15 * 1024 * 1024) { out.innerHTML = `<p class="error">Please choose a JPEG, PNG or WebP under 15 MB.</p>`; return; }
    out.innerHTML = `<p class="sub">Loading photo model and scoring…</p>`;
    try {
      const pm = await getPhotoModel();
      const r = await pm.score(file);
      state.ps = r.score; state.thumb = r.thumb; state.psPct = r.percentile;
      if (state.l.PhotoAmt < 1) { state.l.PhotoAmt = 1; f.querySelector<HTMLInputElement>('input[name="PhotoAmt"]')!.value = "1"; }
      renderCover(); renderResults();
    } catch (e) { out.innerHTML = `<p class="error">Couldn't score that photo (${esc((e as Error).message)}).</p>`; }
  });
  renderCover();
  f.addEventListener("input", (e) => {
    const target = e.target as HTMLElement;
    if (target.id === "cover") return;
    readForm(f);
    if (target.getAttribute("name") === "Type") {  // breed lists depend on type
      state.l.Breed1 = state.l.Type === 1 ? 307 : 266; state.l.Breed2 = 0; renderBuilder(); return;
    }
    clearTimeout(t); t = window.setTimeout(renderResults, 80);
  });
  app.querySelectorAll<HTMLButtonElement>("[data-ex]").forEach((b) => b.addEventListener("click", () => {
    state.l = sanitizeListing(EXAMPLES[b.dataset.ex!]); state.ps = null; state.thumb = undefined; state.psPct = undefined; renderBuilder();
  }));
  renderResults();
}

function renderCover() {
  const out = document.getElementById("coverOut");
  if (!out) return;
  if (state.ps === undefined || state.ps === null) { out.innerHTML = ""; return; }
  out.innerHTML = `<div class="cover-res">${state.thumb ? `<img src="${state.thumb}" alt="cover photo">` : ""}
    <div><strong>Photo appeal ${Math.round(state.ps)}/100</strong>${state.psPct !== undefined ? `<div class="sub">better than ${state.psPct}% of listing photos</div>` : ""}
    <button type="button" id="coverRm" class="chip">Remove</button></div></div>`;
  out.querySelector("#coverRm")!.addEventListener("click", () => { state.ps = null; state.thumb = undefined; state.psPct = undefined; renderCover(); renderResults(); });
}

function readForm(f: HTMLFormElement) {
  const fd = new FormData(f);
  const raw: Record<string, unknown> = {};
  fd.forEach((v, k) => (raw[k] = typeof v === "string" && k !== "Name" && k !== "Description" && k !== "shelter" ? (v === "" ? NaN : Number(v)) : v));
  state.l = sanitizeListing({ ...state.l, ...raw });
  state.s = String(raw.shelter ?? "").slice(0, 60);
  state.r = Math.max(1, Math.min(5000, Math.round(Number(raw.rescuer)) || 1));
}

function costInputs(c: CostAssumptions) {
  const fields: [keyof CostAssumptions, string][] = [["dailyCareDog", "Daily care, dog"], ["dailyCareCat", "Daily care, cat"], ["vaccination", "Vaccination"],
    ["deworming", "Deworming"], ["sterilisationDog", "Sterilisation, dog"], ["sterilisationCat", "Sterilisation, cat"], ["capDays", "Max days to fund"]];
  return `<div class="row" id="costs">${fields.map(([k, t]) => `<label>${t}<input type="number" min="0" data-cost="${k}" value="${c[k]}"></label>`).join("")}</div>`;
}

function renderResults() {
  const box = document.getElementById("results")!;
  const p = model.predict(state.l, state.r, state.ps);
  const g = buildGoal(state.l, p, state.c);
  const pr = priority(p);
  const photoCtx = { score: state.ps, effective: state.ps ?? model.meta.photo_median, better: model.meta.photo_p80 };
  const sugg = suggestions(state.l, state.r, (l, r, ps) => model.predict(l, r, ps), photoCtx).slice(0, 4);
  box.innerHTML = `
    <h2>2 · What the model expects</h2>
    <div class="stats">
      <div><div class="big">~${Math.round(p.expectedDays)} days</div><div class="sub">expected wait for adoption</div></div>
      <div><div class="big">${pct(p.pLongStay)}</div><div class="sub">chance of waiting 100+ days</div></div>
    </div>
    <span class="badge ${pr.cls}">${pr.text}</span> <span class="sub">Most likely: ${BANDS[p.band]}</span>
    <div class="bars">${p.proba.map((v, k) => `<div class="bar"><span>${BANDS[k]}</span><div class="track"><div class="fill" style="width:${(v * 100).toFixed(1)}%"></div></div><span class="pct">${pct(v)}</span></div>`).join("")}</div>
    ${sugg.length ? `<h2>What would shorten the wait</h2><ul class="sugg">${sugg.map((s) => `<li><span>${s.href ? `<a href="${s.href}">${esc(s.label)}</a>` : esc(s.label)}</span><span class="save">−${Math.round(s.daysSaved)} day${Math.round(s.daysSaved) === 1 ? "" : "s"}</span></li>`).join("")}</ul>` : ""}
    <h2>3 · Sponsorship goal</h2>
    <table class="lines">${g.lines.map((x) => `<tr><td>${esc(x.label)}</td><td>${rm(x.amount)}</td></tr>`).join("")}
      <tr class="total"><td>Goal</td><td>${rm(g.total)}</td></tr></table>
    <details><summary>Adjust cost assumptions (RM)</summary>${costInputs(state.c)}
      <p class="note">Defaults are rough Malaysian shelter estimates; set your own. The goal is recomputed from the listing on every page view, so it can't be inflated by editing a link.</p></details>
    <button class="primary" id="make" ${state.l.Name.trim() ? "" : "disabled"}>Create shareable sponsor page →</button>
    ${state.l.Name.trim() ? "" : `<p class="note">Give the animal a name to create a page.</p>`}
    <details><summary>How accurate is this?</summary>
      <p class="note">Validated on ~15,000 past PetFinder.my listings, grouped by rescuer so the model never saw the rescuer it was tested on.
      ${(() => { const v = p.usedPhoto ? model.meta.validation : model.meta.validation_nophoto; return `
      ${p.usedPhoto ? "With your cover photo" : "Without a cover photo"}: long-stay AUC ${Number(v.auc_long_stay).toFixed(3)}, QWK ${Number(v.qwk).toFixed(3)}
      (baseline type×age rule: 0.22${p.usedPhoto ? "" : `; adding a cover photo raises QWK to ${Number(model.meta.validation.qwk).toFixed(3)}`}).
      The expected-days figure is typically off by ~${Math.round(Number(v.mae_days))} days,`; })()}
      so treat it as a planning estimate, not a promise. Same-day adoptions are rarely predicted.</p></details>`;
  box.querySelectorAll<HTMLInputElement>("[data-cost]").forEach((inp) => inp.addEventListener("change", () => {
    const k = inp.dataset.cost as keyof CostAssumptions;
    const v = Number(inp.value);
    if (Number.isFinite(v) && v >= 0) state.c = { ...state.c, [k]: v };
    renderResults();
    box.querySelector("details")?.setAttribute("open", "");
  }));
  box.querySelector("#make")?.addEventListener("click", () => {
    const enc = encodePayload({ v: 1, l: state.l, r: state.r, s: state.s, c: state.c, ps: state.ps ?? null });
    location.hash = `#/p/${enc}`;
  });
}

// ---------- sponsor page ----------
interface Gift { a: number; t: number; n: string }
const giftsKey = (id: string) => `sts.gifts.${id}`;
const loadGifts = (id: string): Gift[] => { try { return JSON.parse(localStorage.getItem(giftsKey(id)) ?? "[]"); } catch { return []; } };

function renderSponsor(enc: string, data: SponsorPayload) {
  const { l, r, s, c, ps } = data;
  const id = pageId(enc);
  const p = model.predict(l, r, ps);
  const g = buildGoal(l, p, c);
  const pr = priority(p);
  const gifts = loadGifts(id);
  const raised = gifts.reduce((a, x) => a + x.a, 0);
  const remaining = Math.max(0, g.total - raised);
  const name = l.Name.trim() || "This animal";
  const breed = [breedName(l.Breed1), l.Breed2 && l.Breed2 !== l.Breed1 ? breedName(l.Breed2) : ""].filter(Boolean).join(" / ");
  const armId = pageArm(id);
  const arm = askPolicy?.arms.find((a) => a.id === armId);
  const daily = l.Type === 2 ? c.dailyCareCat : c.dailyCareDog;
  const careTiers = g.tiers.map((t) => t.amount);
  const ladder = askPolicy && armId ? askAmounts(askPolicy, armId, careTiers) : careTiers;
  const impact = arm ? arm.framing === "impact" : true;
  const amounts = [...ladder.filter((a) => a < remaining).map((a) => ({ label: impact ? `${rm(a)} · ${careSpan(a, daily, name)}` : rm(a), amount: a })),
    ...(remaining > 0 ? [{ label: `${rm(remaining)} · everything left`, amount: remaining }] : [])];
  const sim = askPolicy?.simulation.results.find((x) => x.visitors === 30000 && String(x.policy).startsWith("Thompson"));

  app.innerHTML = `
  <article class="sponsor">
    <div class="card">
      <div class="hero">
        <div class="avatar">${l.Type === 2 ? "🐱" : "🐶"}</div>
        <div><h1>Sponsor ${esc(name)}'s stay</h1>
          <div class="sub">${esc(ageText(l.Age))} · ${esc(breed)} · ${esc(stateName(l.State))}${s ? ` · cared for by <strong>${esc(s)}</strong>` : ""}</div>
          <span class="badge ${pr.cls}">${pr.text}</span></div>
      </div>
      <p>Based on ~15,000 past PetFinder.my listings, animals like ${esc(name)} wait <strong>about ${Math.round(p.expectedDays)} days</strong> for a home
        (${pct(p.pLongStay)} chance of 100+ days). Your sponsorship covers that time: food, shelter and vet care until adoption day.</p>
      <div class="progress"><div style="width:${Math.min(100, (raised / g.total) * 100).toFixed(1)}%"></div></div>
      <div class="sub"><strong>${rm(raised)}</strong> of ${rm(g.total)} raised · ${gifts.length} sponsor${gifts.length === 1 ? "" : "s"}</div>
      ${remaining > 0 ? `<div class="amounts">${amounts.map((a) => `<button class="chip" data-amt="${a.amount}">${esc(a.label)}</button>`).join("")}<button class="chip" data-amt="custom">Other amount</button></div>`
        : `<p><span class="badge ok">Fully funded, thank you!</span></p>`}
      <table class="lines">${g.lines.map((x) => `<tr><td>${esc(x.label)}</td><td>${rm(x.amount)}</td></tr>`).join("")}<tr class="total"><td>Goal</td><td>${rm(g.total)}</td></tr></table>
      ${arm ? `<details class="why"><summary>Why these amounts?</summary><p class="note">
        This page is showing the <strong>${esc(arm.ladder)}</strong> amounts with <strong>${esc(arm.framing)}</strong> wording, picked by a
        Thompson-sampling bandit that learns which ask raises the most money per visitor from <em>completed payments only</em> (clicks never count, so bots can't steer it).
        ${sim ? `In ${askPolicy!.simulation.worlds} simulated donor populations, pooling what all sponsor pages learn earned a median
        ${(Number(sim.lift_vs_default) * 100).toFixed(0)}% more than a fixed ask after 30,000 visitors (${(Number(sim.pct_of_oracle) * 100).toFixed(0)}% of the best possible).` : ""}
        Demo: starts from priors only and learns from this browser's simulated gifts.</p></details>` : ""}
    </div>
    ${l.Description.trim() ? `<div class="card" style="margin-top:1rem"><h2>${esc(name)}'s story</h2><p class="story">${esc(l.Description)}</p></div>` : ""}
    <div class="card" style="margin-top:1rem">
      <h2>Share this page</h2>
      <p class="note">The whole page lives in this link: no account and no server needed. Post it on WhatsApp, Facebook or Instagram.</p>
      <div class="share"><input readonly value="${esc(location.href)}" id="link"><button id="copy">Copy</button></div>
      <p class="note"><a href="#/edit/${enc}">Edit this page</a> · <a href="#/">Create another</a></p>
    </div>
  </article>
  <dialog id="pay">
    <form method="dialog" id="payf">
      <h2 style="margin-top:0">Sponsor ${esc(name)}</h2>
      <label>Amount (RM)<input name="amt" type="number" min="2" max="5000" step="1" required></label>
      <label style="margin-top:.6rem">Your name (shown as "a kind sponsor" if blank)<input name="n" maxlength="40"></label>
      <div class="sim">⚠️ <strong>Simulated payment.</strong> In production this hands off to the shelter's own FPX / card payment link (e.g. Billplz, ToyyibPay or Stripe), so funds go straight to the rescue.</div>
      <p class="error" id="payerr"></p>
      <div style="display:flex;gap:.5rem;justify-content:flex-end"><button value="cancel" formnovalidate>Cancel</button><button class="primary" value="ok">Pay (simulated)</button></div>
    </form>
  </dialog>`;

  const dlg = app.querySelector<HTMLDialogElement>("#pay")!;
  const pf = app.querySelector<HTMLFormElement>("#payf")!;
  app.querySelectorAll<HTMLButtonElement>("[data-amt]").forEach((b) => b.addEventListener("click", () => {
    (pf.elements.namedItem("amt") as HTMLInputElement).value = b.dataset.amt === "custom" ? "" : b.dataset.amt!;
    app.querySelector("#payerr")!.textContent = "";
    dlg.showModal();
  }));
  pf.addEventListener("submit", (e) => {
    if ((e.submitter as HTMLButtonElement | null)?.value !== "ok") return;
    const amt = Math.round(Number((pf.elements.namedItem("amt") as HTMLInputElement).value));
    const recent = loadGifts(id).filter((x) => Date.now() - x.t < 60_000).length;
    const err = !Number.isFinite(amt) || amt < 2 || amt > 5000 ? "Please enter an amount between RM2 and RM5,000."
      : recent >= 5 ? "Too many sponsorships in a minute from this browser. Please wait a moment." : "";
    if (err) { e.preventDefault(); app.querySelector("#payerr")!.textContent = err; return; }
    const n = String((pf.elements.namedItem("n") as HTMLInputElement).value).slice(0, 40);
    localStorage.setItem(giftsKey(id), JSON.stringify([...loadGifts(id), { a: amt, t: Date.now(), n }]));
    // Bandit reward = completed payment only (in production: the webhook-verified amount, never a click)
    if (armId) localStorage.setItem(ASK_LOCAL, JSON.stringify(recordOutcome(loadAskLocal(), armId, amt)));
    setTimeout(() => renderSponsor(enc, data), 0);
  });
  app.querySelector("#copy")?.addEventListener("click", async () => {
    const inp = app.querySelector<HTMLInputElement>("#link")!;
    try { await navigator.clipboard.writeText(inp.value); } catch { inp.select(); }
    app.querySelector("#copy")!.textContent = "Copied!";
  });
}

// ---------- router ----------
function route() {
  const h = location.hash;
  window.scrollTo(0, 0);
  document.querySelectorAll<HTMLAnchorElement>("nav.tabs a").forEach((a) =>
    a.classList.toggle("active", a.getAttribute("href") === (h.startsWith("#/boost") ? "#/boost" : "#/")));
  if (h.startsWith("#/boost")) { renderBooster(app, esc); return; }
  const m = h.match(/^#\/(p|edit)\/(.+)$/);
  if (m) {
    const data = decodePayload(m[2]);
    if (!data) { app.innerHTML = `<div class="card"><h2>This sponsor link looks broken</h2><p>It may have been cut off when it was shared. <a href="#/">Create a new page</a>.</p></div>`; return; }
    if (m[1] === "edit") { state = { l: data.l, r: data.r, s: data.s, c: data.c, ps: data.ps ?? null }; history.replaceState(null, "", "#/"); renderBuilder(); return; }
    renderSponsor(m[2], data); return;
  }
  renderBuilder();
}

const loadAsk = fetch(import.meta.env.BASE_URL + "models/ask_policy.json").then((r) => (r.ok ? r.json() : null)).catch(() => null);
Promise.all([AdoptionModel.load(import.meta.env.BASE_URL + "models/"), loadAsk])
  .then(([m, ask]) => { model = m; askPolicy = ask; window.addEventListener("hashchange", route); route(); })
  .catch((e) => { app.innerHTML = `<div class="card"><h2>Couldn't load the model</h2><p class="error">${esc(e.message)}</p><p>Please refresh the page.</p></div>`; });

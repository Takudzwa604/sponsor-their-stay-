// Premium "Profile Booster": rank a rescuer's photos and pick the cover, all on-device.
import type { PhotoModel, PhotoResult } from "./model/photo";

const FREE_PHOTOS = 3;
const MAX_PHOTOS = 10;
const MAX_BYTES = 15 * 1024 * 1024;
const UNLOCK_KEY = "sts.booster.unlocked";
const UNLOCK_PRICE = 5;

let modelP: Promise<PhotoModel> | null = null;
export const getPhotoModel = () => (modelP ??= import("./model/photo").then((m) => m.PhotoModel.load(import.meta.env.BASE_URL)));

type Scored = PhotoResult & { thumb: string; name: string };
let scored: Scored[] = [];

const isUnlocked = () => localStorage.getItem(UNLOCK_KEY) === "1";

export function renderBooster(app: HTMLElement, esc: (s: unknown) => string) {
  const unlocked = isUnlocked();
  app.innerHTML = `
  <div class="grid">
    <section class="card">
      <h2>Profile Booster <span class="badge ${unlocked ? "ok" : "mid"}">${unlocked ? "Unlocked" : `Free: ${FREE_PHOTOS} photos`}</span></h2>
      <p>Upload the photos you have of one animal. The booster scores how eye-catching each one is, picks the best cover photo
         and tells you what to fix. <strong>Photos never leave your device</strong>: the model runs in your browser.</p>
      <label class="drop" id="drop">
        <input type="file" id="files" accept="image/jpeg,image/png,image/webp" multiple hidden>
        <span>📷 Drop photos here or <u>choose files</u></span>
        <span class="hint">JPEG, PNG or WebP · up to ${MAX_PHOTOS} photos · max 15 MB each</span>
      </label>
      <p id="status" class="sub" aria-live="polite"></p>
      ${unlocked ? "" : `<div class="upsell">
        <strong>Unlock the full booster for RM${UNLOCK_PRICE}</strong>, paid as a donation to a partner rescue:
        score up to ${MAX_PHOTOS} photos per animal, get fix-it tips for each photo, and use it for every animal you list.
        <div style="margin-top:.5rem"><button class="primary" id="unlock">Donate RM${UNLOCK_PRICE} &amp; unlock (simulated)</button></div></div>`}
    </section>
    <section class="card sticky">
      <h2>How good is the score?</h2>
      <div id="acc" class="note">Loading model…</div>
    </section>
  </div>
  <section id="out" style="margin-top:1.5rem"></section>`;

  const input = app.querySelector<HTMLInputElement>("#files")!;
  const drop = app.querySelector<HTMLElement>("#drop")!;
  const status = app.querySelector<HTMLElement>("#status")!;
  input.addEventListener("change", () => handle([...(input.files ?? [])]));
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); handle([...(e.dataTransfer?.files ?? [])]); });
  app.querySelector("#unlock")?.addEventListener("click", () => {
    localStorage.setItem(UNLOCK_KEY, "1"); renderBooster(app, esc);
  });

  getPhotoModel().then((m) => {
    const v = m.head.validation, b0 = m.head.baselines[0];
    const ext = m.head.external;
    app.querySelector("#acc")!.innerHTML = `
      Trained on 9,912 PetFinder.my photos with engagement scores, validated with 5-fold cross-validation.
      <ul>
        <li>Given two photos whose true appeal differs clearly, it picks the better one <strong>${Math.round(Number(v.pair_acc) * 100)}%</strong> of the time (coin flip = 50%).</li>
        <li>Typical error ±${Number(v.rmse).toFixed(1)} points on a 1–100 scale (always guessing the average: ±${Number(b0.rmse).toFixed(1)}).</li>
        ${ext?.length === 2 ? `<li>On 14,000+ real adoption listings, adding this photo score changed the long-stay AUC from ${Number(ext[0].auc_long_stay).toFixed(3)} to ${Number(ext[1].auc_long_stay).toFixed(3)}.</li>` : ""}
      </ul>
      Photo appeal is genuinely hard to predict. Use the score to <em>compare your own photos</em>, not as an absolute grade.`;
    if (scored.length) renderOut();
  }).catch((e) => { app.querySelector("#acc")!.innerHTML = `<span class="error">Couldn't load the photo model: ${esc(e.message)}</span>`; });

  async function handle(files: File[]) {
    const limit = isUnlocked() ? MAX_PHOTOS : FREE_PHOTOS;
    const imgs = files.filter((f) => /^image\/(jpeg|png|webp)$/.test(f.type) && f.size <= MAX_BYTES);
    const skipped = files.length - imgs.length;
    const take = imgs.slice(0, limit);
    scored = [];
    const m = await getPhotoModel().catch(() => null);
    if (!m) { status.textContent = "The photo model failed to load. Please refresh."; return; }
    for (let i = 0; i < take.length; i++) {
      status.textContent = `Scoring photo ${i + 1} of ${take.length}…`;
      try { scored.push({ ...(await m.score(take[i])), name: take[i].name }); }
      catch { status.textContent = `Couldn't read ${take[i].name}; skipped.`; }
    }
    const notes = [
      skipped ? `${skipped} file(s) skipped (not a JPEG/PNG/WebP, or over 15 MB).` : "",
      imgs.length > limit ? `Scored the first ${limit}. ${isUnlocked() ? "" : "Unlock to score up to " + MAX_PHOTOS + "."}` : "",
    ].filter(Boolean);
    status.textContent = scored.length ? `Done. ${notes.join(" ")}` : `No photos scored. ${notes.join(" ")}`;
    renderOut();
  }

  function renderOut() {
    const out = app.querySelector<HTMLElement>("#out")!;
    if (!scored.length) { out.innerHTML = ""; return; }
    const ranked = [...scored].sort((a, b) => b.score - a.score);
    const unlocked = isUnlocked();
    out.innerHTML = `<div class="photos">${ranked.map((r, i) => `
      <figure class="card photo ${i === 0 ? "best" : ""}">
        ${i === 0 && ranked.length > 1 ? `<span class="badge ok">★ Recommended cover photo</span>` : ""}
        <img src="${r.thumb}" alt="${esc(r.name)}">
        <figcaption>
          <div class="score"><span class="big">${Math.round(r.score)}</span><span class="sub"> / 100 · better than ${r.percentile}% of listing photos</span></div>
          <div class="sub">${esc(r.name)} · ${r.width}×${r.height}</div>
          ${unlocked ? (r.tips.length ? `<ul class="tips">${r.tips.map((t) => `<li>${esc(t)}</li>`).join("")}</ul>` : `<p class="note">No technical problems found.</p>`)
            : `<p class="note">🔒 Fix-it tips available in the full booster.</p>`}
        </figcaption>
      </figure>`).join("")}</div>`;
  }
  if (scored.length) renderOut();
}

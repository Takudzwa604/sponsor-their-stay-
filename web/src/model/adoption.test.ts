import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { AdoptionModel, type Listing } from "./adoption";

const load = (f: string) => JSON.parse(readFileSync(new URL(`../../public/models/${f}`, import.meta.url), "utf-8"));
const model = new AdoptionModel(load("text_model.json"), load("adoption_lgb.json"), load("adoption_lgb_nophoto.json"), load("metadata.json"));
const fixtures: { input: Listing; rescuer_listings: number; photo_score_raw: number | null; expected_features: (number | null)[]; expected_proba: number[]; expected_proba_nophoto: number[] }[] =
  JSON.parse(readFileSync(new URL("../../test-fixtures/parity_fixtures.json", import.meta.url), "utf-8"));

describe("browser model matches Python notebook (synthetic listings)", () => {
  it.each(fixtures.map((f, i) => [i, f] as const))("fixture %i", (_, fx) => {
    const input = { ...fx.input, Name: fx.input.Name ?? "", Description: fx.input.Description ?? "" };
    const p = model.predictWith("photo", input, fx.rescuer_listings, fx.photo_score_raw ?? NaN);
    const feats = model.meta.features.map((k) => p.features[k]);
    feats.forEach((v, j) => {
      const e = fx.expected_features[j];
      if (e === null) expect(Number.isNaN(v), model.meta.features[j]).toBe(true);
      else expect(v, model.meta.features[j]).toBeCloseTo(e, 3);
    });
    p.proba.forEach((v, k) => expect(v).toBeCloseTo(fx.expected_proba[k], 3));
    const q = model.predict(input, fx.rescuer_listings); // no photo uploaded → form + text model
    expect(q.usedPhoto).toBe(false);
    q.proba.forEach((v, k) => expect(v).toBeCloseTo(fx.expected_proba_nophoto[k], 3));
  });
});

describe("edge cases do not break", () => {
  const base: Listing = { Type: 1, Name: "", Age: 0, Breed1: 307, Breed2: 0, Gender: 1, Color1: 1, Color2: 0, Color3: 0,
    MaturitySize: 2, FurLength: 1, Vaccinated: 3, Dewormed: 3, Sterilized: 3, Health: 1, Quantity: 1, Fee: 0,
    State: 41326, VideoAmt: 0, PhotoAmt: 0, Description: "" };
  it("empty description and name", () => {
    const p = model.predict(base);
    expect(p.proba.reduce((a, b) => a + b)).toBeCloseTo(1, 6);
    expect(p.expectedDays).toBeGreaterThan(0);
  });
  it("photo score: switches model, clipped when extreme, better photo → shorter stay", () => {
    expect(Number.isNaN(model.photoFeature(null))).toBe(true);
    expect(model.photoFeature(1e6)).toBe(model.meta.photo_clip[1]);
    expect(model.predict({ ...base, PhotoAmt: 3 }, 1, 50).usedPhoto).toBe(true);
    const better = model.predict({ ...base, PhotoAmt: 3 }, 1, model.meta.photo_clip[1]);
    const worse = model.predict({ ...base, PhotoAmt: 3 }, 1, model.meta.photo_clip[0]);
    expect(better.pLongStay).toBeLessThan(worse.pLongStay);
  });
  it("emoji / Chinese / Malay text, extreme values", () => {
    const p = model.predict({ ...base, Description: "🐶 很可爱 anjing comel!!! ".repeat(500), Age: 255, Fee: 1e6, Quantity: 0 });
    expect(p.proba.every((v) => Number.isFinite(v))).toBe(true);
  });
});

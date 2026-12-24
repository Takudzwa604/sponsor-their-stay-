import { describe, expect, it } from "vitest";
import { buildGoal, DEFAULT_COSTS } from "./goal";
import type { Listing, Prediction } from "./model/adoption";

const pet: Listing = { Type: 1, Name: "Kopi", Age: 72, Breed1: 307, Breed2: 0, Gender: 1, Color1: 1, Color2: 0, Color3: 0,
  MaturitySize: 2, FurLength: 1, Vaccinated: 1, Dewormed: 1, Sterilized: 1, Health: 1, Quantity: 1, Fee: 0,
  State: 41326, VideoAmt: 0, PhotoAmt: 1, Description: "" };
const pred = (days: number): Prediction => ({ proba: [0, 0, 0, 0, 1], expectedDays: days, pLongStay: 1, band: 4, features: {}, usedPhoto: false });

describe("buildGoal", () => {
  it("care only when fully vetted", () => {
    const g = buildGoal(pet, pred(50));
    expect(g.lines).toHaveLength(1);
    expect(g.total).toBe(600);
  });
  it("adds vet items for unknown status and scales by quantity", () => {
    const g = buildGoal({ ...pet, Type: 2, Vaccinated: 3, Sterilized: 2, Quantity: 3 }, pred(10));
    expect(g.total).toBe(10 * 8 * 3 + 60 * 3 + 120 * 3);
  });
  it("caps days and handles silly inputs", () => {
    const g = buildGoal({ ...pet, Quantity: 0 }, pred(10_000));
    expect(g.days).toBe(DEFAULT_COSTS.capDays);
    expect(Number.isFinite(g.total)).toBe(true);
  });
  it("tiers are always below the total", () => {
    const g = buildGoal(pet, pred(3));
    g.tiers.forEach((t) => expect(t.amount).toBeLessThan(g.total));
  });
});

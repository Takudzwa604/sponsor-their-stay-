// Turns a model prediction into a concrete, explainable sponsorship goal.
// All money figures are editable assumptions (MYR); defaults are documented in the writeup.
import type { Listing, Prediction } from "./model/adoption";

export interface CostAssumptions {
  dailyCareDog: number;   // food, litter/bedding, basic care per animal per day
  dailyCareCat: number;
  vaccination: number;    // one-off if not vaccinated
  deworming: number;
  sterilisationDog: number;
  sterilisationCat: number;
  capDays: number;        // never ask for more than this many days of care
}

export const DEFAULT_COSTS: CostAssumptions = {
  dailyCareDog: 12, dailyCareCat: 8, vaccination: 60, deworming: 15,
  sterilisationDog: 200, sterilisationCat: 120, capDays: 120,
};

export interface GoalLine { label: string; amount: number }
export interface Goal { lines: GoalLine[]; total: number; days: number; tiers: { label: string; amount: number }[] }

const roundTo = (x: number, step: number) => Math.max(step, Math.round(x / step) * step);

export function buildGoal(x: Listing, p: Prediction, c: CostAssumptions = DEFAULT_COSTS): Goal {
  const n = Math.min(Math.max(1, Math.round(x.Quantity) || 1), 20);
  const daily = x.Type === 2 ? c.dailyCareCat : c.dailyCareDog;
  const days = Math.min(Math.max(1, Math.round(p.expectedDays)), c.capDays);
  const lines: GoalLine[] = [{ label: `Care until adoption (~${days} days × RM${daily}${n > 1 ? ` × ${n}` : ""})`, amount: days * daily * n }];
  // Health fields: 1 = yes, 2 = no, 3 = not sure → treat "not sure" as needed.
  if (x.Vaccinated !== 1) lines.push({ label: "Vaccination", amount: c.vaccination * n });
  if (x.Dewormed !== 1) lines.push({ label: "Deworming", amount: c.deworming * n });
  if (x.Sterilized !== 1) lines.push({ label: "Sterilisation", amount: (x.Type === 2 ? c.sterilisationCat : c.sterilisationDog) * n });
  const total = roundTo(lines.reduce((a, l) => a + l.amount, 0), 10);
  const tiers = [
    { label: "1 day of care", amount: roundTo(daily * n, 1) },
    { label: "1 week of care", amount: roundTo(daily * n * 7, 5) },
    { label: "1 month of care", amount: roundTo(daily * n * 30, 10) },
  ].filter((t) => t.amount < total);
  return { lines, total, days, tiers };
}

/** Counterfactual "what would help": re-score the listing with one realistic change at a time. */
export interface Suggestion { label: string; daysSaved: number; pLongDelta: number; href?: string }
export interface PhotoContext { score: number | null | undefined; effective: number; better: number }
type Predict = (l: Listing, r: number, photoScore?: number | null) => Prediction;

export function suggestions(x: Listing, rescuer: number, predict: Predict, photo?: PhotoContext): Suggestion[] {
  const ps = photo?.score;
  const base = predict(x, rescuer, ps);
  const cands: { label: string; change: Partial<Listing>; ok: boolean; ps?: number | null; href?: string }[] = [
    { label: "Use a stronger cover photo (rank yours with the Photo Booster)", change: {}, href: "#/boost",
      ok: !!photo && x.PhotoAmt > 0 && photo.effective < photo.better, ps: photo?.better },
    { label: "Add more photos (at least 5)", change: { PhotoAmt: 5 }, ok: x.PhotoAmt < 5 },
    { label: "Add a short video", change: { VideoAmt: 1 }, ok: x.VideoAmt === 0 },
    { label: "Vaccinate (sponsor-funded)", change: { Vaccinated: 1 }, ok: x.Vaccinated !== 1 },
    { label: "Deworm (sponsor-funded)", change: { Dewormed: 1 }, ok: x.Dewormed !== 1 },
    { label: "Sterilise (sponsor-funded)", change: { Sterilized: 1 }, ok: x.Sterilized !== 1 },
    { label: "Waive the adoption fee", change: { Fee: 0 }, ok: x.Fee > 0 },
    { label: "Give a proper name", change: { Name: "Buddy" }, ok: !x.Name || x.Name.trim().length < 2 },
  ];
  return cands.filter((c) => c.ok).map((c) => {
    const p = predict({ ...x, ...c.change }, rescuer, c.ps !== undefined ? c.ps : ps);
    return { label: c.label, href: c.href, daysSaved: base.expectedDays - p.expectedDays, pLongDelta: p.pLongStay - base.pLongStay };
  }).filter((s) => s.daysSaved >= 1).sort((a, b) => b.daysSaved - a.daysSaved);
}

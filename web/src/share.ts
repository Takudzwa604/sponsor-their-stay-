// Sponsor pages live entirely in the URL hash (no backend, nothing to host per pet).
// Anything decoded from a URL is untrusted: every field is clamped / truncated here.
import { DEFAULT_COSTS, type CostAssumptions } from "./goal";
import type { Listing } from "./model/adoption";

export interface SponsorPayload { v: 1; l: Listing; r: number; s: string; c: CostAssumptions; ps?: number | null }

const num = (v: unknown, lo: number, hi: number, dflt: number) => {
  const n = Number(v);
  return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : dflt;
};
const int = (v: unknown, lo: number, hi: number, dflt: number) => Math.round(num(v, lo, hi, dflt));
const oneOf = (v: unknown, allowed: number[], dflt: number) => (allowed.includes(Number(v)) ? Number(v) : dflt);
const str = (v: unknown, max: number) => (typeof v === "string" ? v : "").slice(0, max);

export const MAX_DESC = 1500;

export function sanitizeListing(o: any): Listing {
  o = o && typeof o === "object" ? o : {};
  return {
    Type: oneOf(o.Type, [1, 2], 1), Name: str(o.Name, 40), Age: int(o.Age, 0, 255, 12),
    Breed1: int(o.Breed1, 0, 400, 307), Breed2: int(o.Breed2, 0, 400, 0), Gender: oneOf(o.Gender, [1, 2, 3], 1),
    Color1: oneOf(o.Color1, [1, 2, 3, 4, 5, 6, 7], 1), Color2: oneOf(o.Color2, [0, 1, 2, 3, 4, 5, 6, 7], 0),
    Color3: oneOf(o.Color3, [0, 1, 2, 3, 4, 5, 6, 7], 0), MaturitySize: oneOf(o.MaturitySize, [1, 2, 3, 4], 2),
    FurLength: oneOf(o.FurLength, [1, 2, 3], 1), Vaccinated: oneOf(o.Vaccinated, [1, 2, 3], 3),
    Dewormed: oneOf(o.Dewormed, [1, 2, 3], 3), Sterilized: oneOf(o.Sterilized, [1, 2, 3], 3),
    Health: oneOf(o.Health, [1, 2, 3], 1), Quantity: int(o.Quantity, 1, 20, 1), Fee: int(o.Fee, 0, 3000, 0),
    State: int(o.State, 41000, 42000, 41326), VideoAmt: int(o.VideoAmt, 0, 8, 0), PhotoAmt: int(o.PhotoAmt, 0, 30, 1),
    Description: str(o.Description, MAX_DESC),
  };
}

function sanitizeCosts(o: any): CostAssumptions {
  o = o && typeof o === "object" ? o : {};
  const d = DEFAULT_COSTS;
  return {
    dailyCareDog: num(o.dailyCareDog, 1, 100, d.dailyCareDog), dailyCareCat: num(o.dailyCareCat, 1, 100, d.dailyCareCat),
    vaccination: num(o.vaccination, 0, 1000, d.vaccination), deworming: num(o.deworming, 0, 500, d.deworming),
    sterilisationDog: num(o.sterilisationDog, 0, 2000, d.sterilisationDog),
    sterilisationCat: num(o.sterilisationCat, 0, 2000, d.sterilisationCat), capDays: int(o.capDays, 7, 365, d.capDays),
  };
}

const toB64Url = (s: string) => {
  const bytes = new TextEncoder().encode(s);
  let bin = ""; bytes.forEach((b) => (bin += String.fromCharCode(b)));
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
};
const fromB64Url = (s: string) => {
  const bin = atob(s.replace(/-/g, "+").replace(/_/g, "/"));
  return new TextDecoder().decode(Uint8Array.from(bin, (c) => c.charCodeAt(0)));
};

export function encodePayload(p: SponsorPayload): string { return toB64Url(JSON.stringify(p)); }

export function decodePayload(s: string): SponsorPayload | null {
  try {
    if (s.length > 12000) return null;
    const o = JSON.parse(fromB64Url(s));
    // photo score: clamped again by the model to its training range; anything non-numeric → "not uploaded"
    const ps = o.ps === null || o.ps === undefined || !Number.isFinite(Number(o.ps)) ? null : num(o.ps, 0, 100, 0);
    return { v: 1, l: sanitizeListing(o.l), r: int(o.r, 1, 5000, 1), s: str(o.s, 60), c: sanitizeCosts(o.c), ps };
  } catch { return null; }
}

/** Short stable id for a sponsor page (used to key simulated donations). */
export function pageId(encoded: string): string {
  let h = 2166136261;
  for (let i = 0; i < encoded.length; i++) { h ^= encoded.charCodeAt(i); h = Math.imul(h, 16777619); }
  return (h >>> 0).toString(36);
}

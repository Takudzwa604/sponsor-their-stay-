// Thompson-sampling choice of donation ask (ladder × framing). Same priors and maths as notebooks/03.
// Live deployment: `counts` would be refreshed daily from webhook-verified payments (platform-wide pooling: notebook 03
// shows one shelter's traffic alone is too little to learn from). The demo ships priors only and adds this browser's
// simulated gifts on top, clearly labelled.

export interface ArmCounts { n: number; d: number; sx: number; sxx: number }
export interface AskPolicy {
  arms: { id: string; ladder: string; framing: "plain" | "impact"; amounts: number[] }[];
  default_arm: string;
  prior: { a0: number; b0: number; mu0: number; kappa0: number; alpha0: number; beta0: number; sigma2_cap: number };
  counts: Record<string, ArmCounts>;
  simulation: { worlds: number; results: Record<string, number | string>[] };
}

// ---- random variates (rng: () => uniform in [0,1)) ----
export type Rng = () => number;
export function normal(rng: Rng): number {
  let u = 0; while (u === 0) u = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}
/** Marsaglia–Tsang; shape > 0, scale 1. */
export function gamma(shape: number, rng: Rng): number {
  if (shape < 1) return gamma(shape + 1, rng) * Math.pow(rng() || 1e-12, 1 / shape);
  const d = shape - 1 / 3, c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x: number, v: number;
    do { x = normal(rng); v = 1 + c * x; } while (v <= 0);
    v = v * v * v;
    const u = rng();
    if (u < 1 - 0.0331 * x ** 4 || Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}
export const beta = (a: number, b: number, rng: Rng) => { const x = gamma(a, rng); return x / (x + gamma(b, rng)); };

/** Small seedable PRNG for tests (mulberry32). */
export function seeded(seed: number): Rng {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

/** Normal-Gamma posterior on log gift size (matches Thompson.posterior in the notebook). */
export function posterior(c: ArmCounts, p: AskPolicy["prior"]) {
  const xbar = c.d > 0 ? c.sx / c.d : 0;
  const S = Math.max(c.sxx - c.d * xbar * xbar, 0);
  const kn = p.kappa0 + c.d;
  const mun = (p.kappa0 * p.mu0 + c.d * xbar) / kn;
  const an = p.alpha0 + c.d / 2;
  const bn = p.beta0 + S / 2 + (p.kappa0 * c.d * (xbar - p.mu0) ** 2) / (2 * kn);
  return { kn, mun, an, bn };
}

/** One Thompson draw of revenue per visitor for an arm. */
export function sampleRpv(c: ArmCounts, p: AskPolicy["prior"], rng: Rng): number {
  const pr = posterior(c, p);
  const conv = beta(p.a0 + c.d, p.b0 + c.n - c.d, rng);
  const sigma2 = Math.min(1 / (gamma(pr.an, rng) / pr.bn), p.sigma2_cap);
  const mu = pr.mun + Math.sqrt(sigma2 / pr.kn) * normal(rng);
  return conv * Math.exp(mu + sigma2 / 2);
}

export function combine(a: ArmCounts, b?: ArmCounts): ArmCounts {
  return b ? { n: a.n + b.n, d: a.d + b.d, sx: a.sx + b.sx, sxx: a.sxx + b.sxx } : a;
}

export function chooseArm(policy: AskPolicy, local: Record<string, ArmCounts>, rng: Rng = Math.random): string {
  let best = policy.default_arm, bestV = -Infinity;
  for (const arm of policy.arms) {
    const v = sampleRpv(combine(policy.counts[arm.id] ?? { n: 0, d: 0, sx: 0, sxx: 0 }, local[arm.id]), policy.prior, rng);
    if (v > bestV) { bestV = v; best = arm.id; }
  }
  return best;
}

export function recordOutcome(local: Record<string, ArmCounts>, arm: string, gift: number | null): Record<string, ArmCounts> {
  const c = { ...(local[arm] ?? { n: 0, d: 0, sx: 0, sxx: 0 }) };
  if (gift === null) c.n += 1;                     // impression
  else if (gift > 0) { const l = Math.log(gift); c.d += 1; c.sx += l; c.sxx += l * l; } // verified gift
  return { ...local, [arm]: c };
}

/** Amounts for a page: the care ladder is the page's own 1 day / 1 week / 1 month of care. */
export function askAmounts(policy: AskPolicy, armId: string, careTiers: number[]): number[] {
  const arm = policy.arms.find((a) => a.id === armId) ?? policy.arms.find((a) => a.id === policy.default_arm)!;
  return arm.ladder === "care" && careTiers.length ? careTiers : arm.amounts;
}

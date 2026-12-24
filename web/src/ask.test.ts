import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { askAmounts, beta, chooseArm, gamma, posterior, recordOutcome, seeded, type AskPolicy, type ArmCounts } from "./ask";

const policy: AskPolicy = JSON.parse(readFileSync(new URL("../public/models/ask_policy.json", import.meta.url), "utf-8"));

describe("random variates", () => {
  const rng = seeded(1);
  it("gamma mean ≈ shape", () => {
    for (const k of [0.5, 2, 9]) {
      const xs = Array.from({ length: 20000 }, () => gamma(k, rng));
      expect(xs.reduce((a, b) => a + b) / xs.length).toBeCloseTo(k, 0);
    }
  });
  it("beta mean ≈ a/(a+b)", () => {
    const xs = Array.from({ length: 20000 }, () => beta(3, 30, rng));
    expect(xs.reduce((a, b) => a + b) / xs.length).toBeCloseTo(3 / 33, 2);
  });
});

describe("posterior matches notebook formulas", () => {
  it("prior only", () => {
    const p = posterior({ n: 0, d: 0, sx: 0, sxx: 0 }, policy.prior);
    expect(p.kn).toBe(policy.prior.kappa0);
    expect(p.mun).toBeCloseTo(policy.prior.mu0, 10);
  });
  it("hand-computed update", () => {
    const gifts = [10, 25, 50];
    const l = gifts.map(Math.log);
    const c: ArmCounts = { n: 40, d: 3, sx: l.reduce((a, b) => a + b), sxx: l.reduce((a, b) => a + b * b, 0) };
    const p = posterior(c, policy.prior);
    const xbar = c.sx / 3;
    expect(p.kn).toBe(policy.prior.kappa0 + 3);
    expect(p.mun).toBeCloseTo((policy.prior.mu0 + 3 * xbar) / 4, 10);
    expect(p.an).toBe(policy.prior.alpha0 + 1.5);
  });
});

describe("Thompson choice", () => {
  it("with priors only, explores every arm", () => {
    const rng = seeded(7);
    const seen = new Set(Array.from({ length: 400 }, () => chooseArm(policy, {}, rng)));
    expect(seen.size).toBe(policy.arms.length);
  });
  it("with priors only, every arm is chosen about equally often", () => {
    const rng = seeded(11), N = 16000, c: Record<string, number> = {};
    for (let i = 0; i < N; i++) { const a = chooseArm(policy, {}, rng); c[a] = (c[a] ?? 0) + 1; }
    console.log("prior-only choice counts:", c);
    for (const a of policy.arms) expect(Math.abs(c[a.id] / N - 1 / policy.arms.length)).toBeLessThan(0.015);
  });
  it("concentrates on an arm with clearly better verified revenue", () => {
    let local: Record<string, ArmCounts> = {};
    for (const a of policy.arms) for (let i = 0; i < 2000; i++) local = recordOutcome(local, a.id, null);
    for (let i = 0; i < 120; i++) local = recordOutcome(local, "high/impact", 50);
    for (const a of policy.arms) if (a.id !== "high/impact") for (let i = 0; i < 30; i++) local = recordOutcome(local, a.id, 20);
    const rng = seeded(3);
    const picks = Array.from({ length: 500 }, () => chooseArm(policy, local, rng));
    expect(picks.filter((p) => p === "high/impact").length / 500).toBeGreaterThan(0.95);
  });
  it("care ladder uses the page's own care tiers", () => {
    expect(askAmounts(policy, "care/plain", [12, 85, 360])).toEqual([12, 85, 360]);
    expect(askAmounts(policy, "high/plain", [12, 85, 360])).toEqual([25, 50, 100]);
    expect(askAmounts(policy, "nonsense", [8, 55, 240])).toEqual([8, 55, 240]); // falls back to default arm
  });
});

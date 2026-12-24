import { describe, expect, it } from "vitest";
import { DEFAULT_COSTS } from "./goal";
import { decodePayload, encodePayload, sanitizeListing } from "./share";

describe("share links", () => {
  it("round-trips unicode", () => {
    const l = sanitizeListing({ Name: "Kopi 咖啡 🐾", Description: "Anjing comel, sangat manja!" });
    const back = decodePayload(encodePayload({ v: 1, l, r: 3, s: "SPCA Demo", c: DEFAULT_COSTS }));
    expect(back?.l.Name).toBe("Kopi 咖啡 🐾");
    expect(back?.r).toBe(3);
  });
  it("rejects garbage", () => {
    expect(decodePayload("%%%")).toBeNull();
    expect(decodePayload("x".repeat(20000))).toBeNull();
  });
  it("clamps tampered values", () => {
    const evil = btoa(JSON.stringify({ l: { Type: 9, Age: -5, Fee: 1e9, Quantity: "abc", Name: "<script>".repeat(50) }, r: -1, c: { dailyCareDog: 1e9 } }));
    const p = decodePayload(evil)!;
    expect(p.l.Type).toBe(1);
    expect(p.l.Age).toBe(0);
    expect(p.l.Fee).toBe(3000);
    expect(p.l.Quantity).toBe(1);
    expect(p.l.Name.length).toBeLessThanOrEqual(40);
    expect(p.r).toBe(1);
    expect(p.c.dailyCareDog).toBe(100);
  });
});

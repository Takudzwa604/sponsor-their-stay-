// Browser port of notebooks/02_photo_model.py: same ONNX backbone, same 224×224 squash-resize, same heuristics.
import type { InferenceSession } from "onnxruntime-web";

export interface PhotoHead {
  backbone: string; input_size: number; heuristics: string[]; heuristics_in_head: boolean; emb_dim: number;
  mean: number[]; std: number[]; coef: number[]; intercept: number; train_percentiles: number[];
  heuristic_ranges: Record<string, [number, number, number]>;
  validation: Record<string, number | string>; baselines: Record<string, number | string>[];
  external: Record<string, number | string>[];
}

export interface PhotoResult {
  score: number;              // predicted Pawpularity-style appeal, ~1–100
  percentile: number;         // vs the 9,912 training photos
  heuristics: Record<string, number>;
  tips: string[];
  width: number; height: number;
}

const S = 224;

/** Mirrors `heuristics()` in the notebook; `rgb` is S×S×3 uint8 (row-major). */
export function heuristics(rgb: Uint8Array | Uint8ClampedArray, w: number, h: number): Record<string, number> {
  const n = S * S;
  const lum = new Float64Array(n);
  let sl = 0, sl2 = 0, srg = 0, srg2 = 0, syb = 0, syb2 = 0, dark = 0, bright = 0;
  for (let i = 0; i < n; i++) {
    const r = rgb[3 * i], g = rgb[3 * i + 1], b = rgb[3 * i + 2];
    const L = 0.299 * r + 0.587 * g + 0.114 * b; lum[i] = L;
    const rg = r - g, yb = 0.5 * (r + g) - b;
    sl += L; sl2 += L * L; srg += rg; srg2 += rg * rg; syb += yb; syb2 += yb * yb;
    if (L < 40) dark++; if (L > 235) bright++;
  }
  const m = sl / n, mrg = srg / n, myb = syb / n;
  const sd = (s2: number, mu: number) => Math.sqrt(Math.max(0, s2 / n - mu * mu));
  let ls = 0, ls2 = 0, k = 0;
  for (let y = 1; y < S - 1; y++) for (let x = 1; x < S - 1; x++) {
    const i = y * S + x;
    const v = -4 * lum[i] + lum[i - S] + lum[i + S] + lum[i - 1] + lum[i + 1];
    ls += v; ls2 += v * v; k++;
  }
  const lapVar = ls2 / k - (ls / k) ** 2;
  return {
    brightness: m, contrast: sd(sl2, m),
    colourfulness: Math.sqrt(sd(srg2, mrg) ** 2 + sd(syb2, myb) ** 2) + 0.3 * Math.sqrt(mrg ** 2 + myb ** 2),
    sharpness: Math.log1p(Math.max(0, lapVar)), dark_frac: dark / n, bright_frac: bright / n,
    min_side: Math.min(w, h), aspect: w / h,
  };
}

export function tipsFor(hz: Record<string, number>, ranges: PhotoHead["heuristic_ranges"]): string[] {
  const t: string[] = [];
  if (hz.brightness < ranges.brightness[0] || hz.dark_frac > 0.45) t.push("Too dark: shoot near a window or in daylight.");
  if (hz.bright_frac > Math.max(0.25, ranges.bright_frac[2])) t.push("Overexposed: avoid direct flash or harsh sun.");
  if (hz.sharpness < ranges.sharpness[0]) t.push("Looks blurry: hold steady, tap to focus on the eyes.");
  if (hz.min_side < 400) t.push("Low resolution: use the phone's main camera, not a screenshot.");
  if (hz.contrast < ranges.contrast[0]) t.push("Flat, low-contrast image: try a plain background that contrasts with the fur.");
  if (hz.aspect > 2 || hz.aspect < 0.5) t.push("Unusual shape: crop closer to 4:3 or square.");
  return t;
}

export class PhotoModel {
  private constructor(private session: InferenceSession, private ortMod: typeof import("onnxruntime-web"), public head: PhotoHead) {}

  static async load(base: string): Promise<PhotoModel> {
    const ortMod = await import("onnxruntime-web/wasm");
    ortMod.env.wasm.numThreads = 1; // static hosting without COOP/COEP headers → single thread; Vite bundles the .wasm as an asset
    const [session, head] = await Promise.all([
      ortMod.InferenceSession.create(base + "models/photo_backbone.onnx", { executionProviders: ["wasm"] }),
      fetch(base + "models/photo_head.json").then((r) => { if (!r.ok) throw new Error(`photo_head.json: ${r.status}`); return r.json(); }),
    ]);
    return new PhotoModel(session, ortMod as any, head);
  }

  /** Decode, squash-resize to 224×224, return packed RGB plus original size. */
  static async pixels(file: Blob): Promise<{ rgb: Uint8Array; w: number; h: number; thumb: string }> {
    const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
    const c = document.createElement("canvas"); c.width = S; c.height = S;
    const ctx = c.getContext("2d", { willReadFrequently: true })!;
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
    ctx.drawImage(bmp, 0, 0, S, S);
    const rgba = ctx.getImageData(0, 0, S, S).data;
    const rgb = new Uint8Array(S * S * 3);
    for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) { rgb[j] = rgba[i]; rgb[j + 1] = rgba[i + 1]; rgb[j + 2] = rgba[i + 2]; }
    // thumbnail keeps the real aspect ratio for display
    const tc = document.createElement("canvas"); const sc = 320 / Math.max(bmp.width, bmp.height);
    tc.width = Math.round(bmp.width * sc); tc.height = Math.round(bmp.height * sc);
    tc.getContext("2d")!.drawImage(bmp, 0, 0, tc.width, tc.height);
    const out = { rgb, w: bmp.width, h: bmp.height, thumb: tc.toDataURL("image/jpeg", 0.8) };
    bmp.close();
    return out;
  }

  async score(file: Blob): Promise<PhotoResult & { thumb: string }> {
    const { rgb, w, h, thumb } = await PhotoModel.pixels(file);
    const x = new Float32Array(3 * S * S);
    for (let i = 0; i < S * S; i++) { x[i] = rgb[3 * i]; x[S * S + i] = rgb[3 * i + 1]; x[2 * S * S + i] = rgb[3 * i + 2]; }
    const out = await this.session.run({ pixels: new this.ortMod.Tensor("float32", x, [1, 3, S, S]) });
    const emb = out.embedding.data as Float32Array;
    const hz = heuristics(rgb, w, h);
    const feats = this.head.heuristics_in_head ? [...emb, ...this.head.heuristics.map((k) => hz[k])] : emb;
    let s = this.head.intercept;
    for (let i = 0; i < feats.length; i++) s += ((feats[i] - this.head.mean[i]) / this.head.std[i]) * this.head.coef[i];
    const pc = this.head.train_percentiles;
    let lo = 0; while (lo < 100 && pc[lo + 1] <= s) lo++;
    return { score: s, percentile: lo, heuristics: hz, tips: tipsFor(hz, this.head.heuristic_ranges), width: w, height: h, thumb };
  }
}

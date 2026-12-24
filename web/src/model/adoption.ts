// Browser-side port of notebooks/01_adoption_wait_model.py.
// Must stay byte-for-byte equivalent to `form_features` + text model + LightGBM; see adoption.test.ts (parity).

export interface Listing {
  Type: number; Name: string; Age: number; Breed1: number; Breed2: number; Gender: number;
  Color1: number; Color2: number; Color3: number; MaturitySize: number; FurLength: number;
  Vaccinated: number; Dewormed: number; Sterilized: number; Health: number; Quantity: number;
  Fee: number; State: number; VideoAmt: number; PhotoAmt: number; Description: string;
}

export interface TextModel { terms: string[]; idf: number[]; coef: number[]; intercept: number }
interface Tree { f: number[]; t: number[]; l: number[]; r: number[]; d: number[]; v: number[]; root: number }
export interface TreeModel { num_class: number; feature_names: string[]; trees: Tree[] }
export interface Metadata {
  features: string[]; thresholds: number[]; mid_days: number[]; generic_names: string[]; mixed_breed_id: number;
  photo_median: number; photo_clip: [number, number]; photo_p80: number;
  validation: Record<string, number | string>;
  features_nophoto: string[]; validation_nophoto: Record<string, number | string>;
  breeds: { BreedID: number; Type: number; BreedName: string }[];
  states: { StateID: number; StateName: string }[];
}

export interface Prediction {
  proba: number[];          // P(AdoptionSpeed = 0..4)
  expectedDays: number;     // Σ p_k · midpoint_k
  pLongStay: number;        // P(not adopted within 100 days)
  band: number;             // thresholded ordinal class 0..4
  features: Record<string, number>;
  usedPhoto: boolean;       // true → model with cover-photo score (M3), false → form + text model (M2)
}

const TOKEN_RE = /[\p{L}\p{N}]{2,}/gu;
export const tokenize = (s: string): string[] => (s ?? "").toLowerCase().match(TOKEN_RE) ?? [];

const RAW = ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize", "FurLength",
  "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt"] as const;

const isUpper = (ch: string) => ch !== ch.toLowerCase() && ch === ch.toUpperCase();

export class AdoptionModel {
  private termIndex: Map<string, number>;
  constructor(private text: TextModel, private trees: TreeModel, private treesNoPhoto: TreeModel, public meta: Metadata) {
    this.termIndex = new Map(text.terms.map((t, i) => [t, i]));
    if (trees.feature_names.join() !== meta.features.join()) throw new Error("model/metadata feature mismatch");
    if (treesNoPhoto.feature_names.join() !== meta.features_nophoto.join()) throw new Error("no-photo model feature mismatch");
  }

  static async load(base = "models/"): Promise<AdoptionModel> {
    const get = (f: string) => fetch(base + f).then((r) => { if (!r.ok) throw new Error(`${f}: ${r.status}`); return r.json(); });
    const [t, m, mnp, meta] = await Promise.all([get("text_model.json"), get("adoption_lgb.json"),
      get("adoption_lgb_nophoto.json"), get("metadata.json")]);
    return new AdoptionModel(t, m, mnp, meta);
  }

  textScore(desc: string): number {
    const counts = new Map<number, number>();
    for (const tok of tokenize(desc)) {
      const i = this.termIndex.get(tok);
      if (i !== undefined) counts.set(i, (counts.get(i) ?? 0) + 1);
    }
    let norm = 0;
    const w: [number, number][] = [];
    for (const [i, c] of counts) { const x = (1 + Math.log(c)) * this.text.idf[i]; w.push([i, x]); norm += x * x; }
    norm = Math.sqrt(norm) || 1;
    let s = this.text.intercept;
    for (const [i, x] of w) s += (x / norm) * this.text.coef[i];
    return s;
  }

  /** Cover-photo score as the photo model sees it: clipped to the training range; NaN when none was scored. */
  photoFeature(photoScore?: number | null): number {
    if (photoScore === undefined || photoScore === null || Number.isNaN(photoScore)) return NaN;
    const [lo, hi] = this.meta.photo_clip;
    return Math.min(hi, Math.max(lo, photoScore));
  }

  features(x: Listing, rescuerListings: number, photoScore?: number | null): Record<string, number> {
    const f: Record<string, number> = {};
    for (const k of RAW) f[k] = Number(x[k]);
    const mixed = this.meta.mixed_breed_id;
    f.pure_breed = x.Breed1 !== mixed && (x.Breed2 === 0 || x.Breed2 === x.Breed1) ? 1 : 0;
    f.n_colors = [x.Color1, x.Color2, x.Color3].filter((c) => c > 0).length;
    f.fee_per_pet = x.Fee / Math.max(x.Quantity, 1);
    const name = (x.Name ?? "").trim().toLowerCase();
    const nameChars = Array.from(name);
    f.has_name = nameChars.length > 0 && !this.meta.generic_names.includes(name) ? 1 : 0;
    f.name_len = nameChars.length;
    const desc = x.Description ?? "";
    const chars = Array.from(desc);
    f.desc_words = tokenize(desc).length;
    f.desc_chars = chars.length;
    f.desc_nonascii = chars.filter((c) => c.codePointAt(0)! > 127).length / Math.max(chars.length, 1);
    f.desc_upper = chars.filter(isUpper).length / Math.max(chars.length, 1);
    f.desc_excl = chars.filter((c) => c === "!").length;
    f.rescuer_listings = Math.max(1, rescuerListings);
    f.text_score = this.textScore(desc);
    f.photo_score = this.photoFeature(photoScore);
    return f;
  }

  rawScores(vec: number[], model: TreeModel = this.trees): number[] {
    const K = model.num_class;
    const out = new Array(K).fill(0);
    model.trees.forEach((tr, ti) => {
      let n = tr.root;
      while (n >= 0) {
        const v = vec[tr.f[n]];
        const left = Number.isNaN(v) ? tr.d[n] === 1 : v <= tr.t[n];
        n = left ? tr.l[n] : tr.r[n];
      }
      out[ti % K] += tr.v[~n];
    });
    return out;
  }

  /** Uses the photo model when a cover-photo score is given, otherwise the form + text model
   *  (median imputation was validated to be worse than the no-photo model; see notebook 01 §6b). */
  predict(x: Listing, rescuerListings = 1, photoScore?: number | null): Prediction {
    const usePhoto = typeof photoScore === "number" && Number.isFinite(photoScore);
    return this.predictWith(usePhoto ? "photo" : "nophoto", x, rescuerListings, photoScore);
  }

  predictWith(which: "photo" | "nophoto", x: Listing, rescuerListings = 1, photoScore?: number | null): Prediction {
    const features = this.features(x, rescuerListings, photoScore);
    const usedPhoto = which === "photo";
    const vec = (usedPhoto ? this.meta.features : this.meta.features_nophoto).map((k) => features[k]);
    const raw = this.rawScores(vec, usedPhoto ? this.trees : this.treesNoPhoto);
    const mx = Math.max(...raw);
    const e = raw.map((r) => Math.exp(r - mx));
    const z = e.reduce((a, b) => a + b, 0);
    const proba = e.map((v) => v / z);
    const score = proba.reduce((a, p, k) => a + p * k, 0);
    const band = this.meta.thresholds.filter((t) => score >= t).length;
    return {
      proba, features, band, usedPhoto, pLongStay: proba[4],
      expectedDays: proba.reduce((a, p, k) => a + p * this.meta.mid_days[k], 0),
    };
  }
}

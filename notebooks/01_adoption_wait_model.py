# %% [markdown]
# # Sponsor Their Stay — 01: Adoption-wait model
#
# **Goal.** For a new rescue listing, predict how long the animal is likely to wait for adoption,
# so the fundraising widget can (a) set an honest, per-pet sponsorship goal = expected stay × daily care cost and
# (b) rank which animals most need sponsors.
#
# **Constraint.** The live system must score *fresh* listings in the browser at ~zero cost, so the deployed model may only
# use inputs a rescuer can type into a form (no Google Vision / NL API features). Those paid-API features are tested
# as an ablation below to show what we give up.
#
# **Data.** PetFinder.my Adoption Prediction (starter dataset). Only `train.csv` has labels, so all validation is
# 5-fold **GroupKFold by RescuerID** — the same rescuer never appears in train and validation folds, which mirrors a new
# shelter using the tool.
#
# AdoptionSpeed: 0 = same day, 1 = 1–7 days, 2 = 8–30 days, 3 = 31–90 days, 4 = not adopted after 100 days.

# %%
import json, os, re, glob, time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import cohen_kappa_score, log_loss, roc_auc_score, mean_absolute_error
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

SEED = 42
np.random.seed(SEED)

ON_KAGGLE = Path("/kaggle/input").exists()
if ON_KAGGLE:
    cands = glob.glob("/kaggle/input/**/petfinder-adoption-prediction", recursive=True)
    DATA = Path(cands[0])
    OUT = Path("/kaggle/working/export")
    ROOT = Path("/kaggle/working")
else:
    ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd().parent
    DATA = ROOT / "data/raw/petfinder-adoption-prediction"
    OUT = ROOT / "web/public/models"
OUT.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# Figure style: white surface, recessive grid, validated categorical slots (blue, orange, aqua), direct labels on
# every series (orange/aqua sit below 3:1 contrast on white, so they are never the only cue).

# %%
import matplotlib
if "__file__" in globals(): matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "lines.linewidth": 2, "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left"})
FIG = Path("/kaggle/working/figures") if ON_KAGGLE else ROOT / "docs/figures"
FIG.mkdir(parents=True, exist_ok=True)
def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", facecolor="white")
    if "__file__" in globals(): plt.close(fig)
    else: plt.show()

# %%
df = pd.read_csv(DATA / "train/train.csv")
breeds = pd.read_csv(DATA / "breed_labels.csv")
states = pd.read_csv(DATA / "state_labels.csv")
print(df.shape)

# %% [markdown]
# ## 1. EDA (the bits that shape the product)

# %%
y = df["AdoptionSpeed"].values
groups = df["RescuerID"].values
print("Class distribution:\n", df.AdoptionSpeed.value_counts(normalize=True).sort_index().round(3))
print("\n% never adopted within 100 days by type (1=dog,2=cat):")
print(df.groupby("Type").AdoptionSpeed.apply(lambda s: (s == 4).mean()).round(3))
print("\nMedian age (months) by class:", df.groupby("AdoptionSpeed").Age.median().to_dict())
print("Rescuers:", df.RescuerID.nunique(), "| top-10 rescuers list",
      f"{df.RescuerID.value_counts().head(10).sum()/len(df):.1%} of animals")

# %% [markdown]
# ## 2. Features available from a listing form
# Everything below is computed identically in the browser (`web/src/features.ts`); a parity test in notebook 99 checks this.

# %%
MIXED_BREED = 307
GENERIC_NAMES = {"no name", "noname", "none", "unknown", "puppy", "puppies", "kitten", "kittens", "kitty",
                 "cat", "dog", "baby", "unnamed", "not named", "no name yet"}
TOKEN_RE = re.compile(r"[^\W_]{2,}", re.UNICODE)  # mirrors JS /[\p{L}\p{N}]{2,}/gu

def tokenize(text):
    return TOKEN_RE.findall(str(text).lower())

def form_features(d: pd.DataFrame, rescuer_counts: pd.Series | None = None) -> pd.DataFrame:
    f = pd.DataFrame(index=d.index)
    for c in ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize",
              "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State",
              "VideoAmt", "PhotoAmt"]:
        f[c] = d[c].astype(float)
    f["pure_breed"] = ((d.Breed1 != MIXED_BREED) & ((d.Breed2 == 0) | (d.Breed2 == d.Breed1))).astype(float)
    f["n_colors"] = (d[["Color1", "Color2", "Color3"]] > 0).sum(axis=1).astype(float)
    f["fee_per_pet"] = d.Fee / d.Quantity.clip(lower=1)
    name = d["Name"].fillna("").astype(str).str.strip().str.lower()
    f["has_name"] = ((name.str.len() > 0) & (~name.isin(GENERIC_NAMES))).astype(float)
    f["name_len"] = name.str.len().astype(float)
    desc = d["Description"].fillna("").astype(str)
    f["desc_words"] = desc.apply(lambda s: len(tokenize(s))).astype(float)
    f["desc_chars"] = desc.str.len().astype(float)
    f["desc_nonascii"] = desc.apply(lambda s: sum(ord(ch) > 127 for ch in s) / max(len(s), 1))
    f["desc_upper"] = desc.apply(lambda s: sum(ch.isupper() for ch in s) / max(len(s), 1))
    f["desc_excl"] = desc.str.count("!").astype(float)
    # Rescuer's number of active listings: a form question ("How many animals does your rescue list?").
    if rescuer_counts is not None:
        f["rescuer_listings"] = d["RescuerID"].map(rescuer_counts).fillna(1).astype(float)
    return f

rc = df.RescuerID.value_counts()
X_form = form_features(df, rc)
print(X_form.shape)
X_form.describe().T[["mean", "min", "max"]].round(2).head(40)

# %% [markdown]
# ## 3. Validation setup and metrics
# * **QWK** (quadratic weighted kappa) — the original competition metric, ordinal agreement.
# * **Multiclass log loss** — we use probabilities to compute expected stay, so calibration matters.
# * **AUC for class 4** ("long-stayer") — drives the "needs a sponsor most" flag.
# * **MAE in days** of expected stay vs class-midpoint days — the unit the funding goal is stated in.

# %%
gkf = GroupKFold(n_splits=5)
FOLDS = list(gkf.split(X_form, y, groups))
MID_DAYS = np.array([0.5, 4.0, 19.0, 60.0, 130.0])  # class midpoints; class 4 is censored (>100 d) – assumption

def fit_thresholds(score, y_true):
    """Coordinate-descent search of 4 cut-points maximising QWK (standard for ordinal targets)."""
    th = np.array([0.5, 1.5, 2.5, 3.5])
    for _ in range(3):
        for i in range(4):
            best, best_t = -1, th[i]
            for t in np.linspace(th[i] - 0.7, th[i] + 0.7, 57):
                cand = th.copy(); cand[i] = t; cand = np.sort(cand)
                k = cohen_kappa_score(y_true, np.digitize(score, cand), weights="quadratic")
                if k > best: best, best_t = k, t
            th[i] = best_t; th = np.sort(th)
    return th

def evaluate(name, proba, y_true=y, folds=FOLDS):
    """Thresholds are fit on the training part of each fold only (no peeking)."""
    score = proba @ np.arange(5)
    preds = np.zeros(len(y_true), int)
    for tr, va in folds:
        th = fit_thresholds(score[tr], y_true[tr])
        preds[va] = np.digitize(score[va], th)
    res = dict(model=name,
               qwk=cohen_kappa_score(y_true, preds, weights="quadratic"),
               logloss=log_loss(y_true, np.clip(proba, 1e-6, 1)),
               auc_long_stay=roc_auc_score(y_true == 4, proba[:, 4]),
               mae_days=mean_absolute_error(MID_DAYS[y_true], proba @ MID_DAYS))
    return res

results = []

# %% [markdown]
# ## 4. Baselines

# %%
prior = np.bincount(y, minlength=5) / len(y)
results.append(evaluate("B0: class prior (no model)", np.tile(prior, (len(y), 1))))

# B1: per-type × age-bucket prior — the kind of rule of thumb a shelter might use
age_b = pd.cut(df.Age, [-1, 3, 12, 36, 1000], labels=False)
key = df.Type.astype(str) + "_" + age_b.astype(str)
p_b1 = np.zeros((len(y), 5))
for tr, va in FOLDS:
    tab = pd.crosstab(key.iloc[tr], y[tr], normalize="index").reindex(columns=range(5), fill_value=0)
    p_b1[va] = tab.reindex(key.iloc[va]).fillna(pd.Series(prior)).values
results.append(evaluate("B1: type × age-bucket lookup", p_b1))

# B2: multinomial logistic regression on form features
p_b2 = np.zeros((len(y), 5))
for tr, va in FOLDS:
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
    m.fit(X_form.iloc[tr], y[tr]); p_b2[va] = m.predict_proba(X_form.iloc[va])
results.append(evaluate("B2: logistic regression (form)", p_b2))
print(pd.DataFrame(results).round(4).to_string())

# %% [markdown]
# ## 5. Text model (description → out-of-fold "text score")
# TF-IDF + ridge regression on AdoptionSpeed. Vocabulary capped at 3,000 terms so the weights ship to the browser as a
# small JSON. Computed out-of-fold and stacked into the GBM to avoid leakage.

# %%
TFIDF_KW = dict(tokenizer=tokenize, lowercase=False, token_pattern=None, ngram_range=(1, 1),
                min_df=5, max_features=3000, sublinear_tf=True, norm="l2")
desc_all = df.Description.fillna("").astype(str)
text_oof = np.zeros(len(y))
for tr, va in FOLDS:
    vec = TfidfVectorizer(**TFIDF_KW)
    Xt = vec.fit_transform(desc_all.iloc[tr])
    r = Ridge(alpha=3.0).fit(Xt, y[tr])
    text_oof[va] = r.predict(vec.transform(desc_all.iloc[va]))
print("text-only Spearman with target:", pd.Series(text_oof).corr(pd.Series(y), method="spearman").round(3))

# %% [markdown]
# ## 6. LightGBM (multiclass) on form features + text score

# %%
LGB_PARAMS = dict(objective="multiclass", num_class=5, learning_rate=0.03, num_leaves=31, min_data_in_leaf=40,
                  feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, verbose=-1, seed=SEED)

def run_lgb(X, label, params=LGB_PARAMS, rounds=None):
    oof = np.zeros((len(y), 5)); iters = []
    for tr, va in FOLDS:
        dtr = lgb.Dataset(X.iloc[tr], y[tr]); dva = lgb.Dataset(X.iloc[va], y[va])
        m = lgb.train(params, dtr, num_boost_round=rounds or 3000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False)] if rounds is None else [])
        oof[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration or None); iters.append(m.best_iteration)
    print(label, "best iters:", iters)
    results.append(evaluate(label, oof))
    return oof, iters

X_main = X_form.assign(text_score=text_oof)
p_form_only, _ = run_lgb(X_form, "M1: LightGBM (form only)")
p_text, text_iters = run_lgb(X_main, "M2: LightGBM (form + text) [deployed when no photo]")
print(pd.DataFrame(results).round(4).to_string())

# %% [markdown]
# ## 6b. Cover-photo score (from notebook 02)
# Notebook 02 trains a photo-appeal model on the *Pawpularity* photos (a different set of animals) and scores the first
# photo of every listing here, so there is no target leakage. In the product the shelter may upload a cover photo;
# when it has photos but doesn't upload one we impute the training median (validated below). NaN = listing has no photo.

# %%
CACHE = Path("/kaggle/working/cache") if ON_KAGGLE else ROOT / "data/cache"
ps = pd.read_csv(CACHE / "adoption_photo_scores.csv").set_index("PetID").photo_score
photo_score = df.PetID.map(ps)
PHOTO_MEDIAN = float(photo_score.median())
PHOTO_CLIP = [float(photo_score.quantile(0.005)), float(photo_score.quantile(0.995))]
X_photo = X_main.assign(photo_score=photo_score.values)
p_main, main_iters = run_lgb(X_photo, "M3: LightGBM (form + text + cover photo) [deployed]")

# Fallback: same fold models, but the rescuer didn't upload a photo → median imputed for listings that have photos
X_imp = X_photo.copy(); X_imp.loc[X_imp.PhotoAmt > 0, "photo_score"] = PHOTO_MEDIAN
oof_imp = np.zeros((len(y), 5))
for (tr, va), it in zip(FOLDS, main_iters):
    m = lgb.train(LGB_PARAMS, lgb.Dataset(X_photo.iloc[tr], y[tr]), num_boost_round=it)
    oof_imp[va] = m.predict(X_imp.iloc[va])
results.append(evaluate("M3 when no photo uploaded (median imputed)", oof_imp))
print(pd.DataFrame(results).round(4).to_string())

# %% [markdown]
# **Decision.** Median imputation scores *below* M2: once trained with the photo, the model leans on it, and a fake
# "average" photo misleads it. So the browser ships **two** models: M3 when a cover photo has been scored, M2 otherwise.

# %% [markdown]
# ## 7. Ablation: what would paid APIs add?
# The starter data includes Google Cloud Vision (image labels) and Natural Language (sentiment) outputs. Calling those for
# every new listing costs money, so the deployed model excludes them. Here we measure the gap honestly.

# %%
def load_sentiment(pid):
    p = DATA / "train_sentiment" / f"{pid}.json"
    if not p.exists(): return (np.nan, np.nan)
    j = json.loads(p.read_text(encoding="utf-8"))
    return j["documentSentiment"]["score"], j["documentSentiment"]["magnitude"]

def load_vision(pid):
    p = DATA / "train_metadata" / f"{pid}-1.json"
    if not p.exists(): return (np.nan, np.nan)
    j = json.loads(p.read_text(encoding="utf-8"))
    lab = j.get("labelAnnotations", [])
    crop = j.get("cropHintsAnnotation", {}).get("cropHints", [{}])
    return (lab[0]["score"] if lab else np.nan, crop[0].get("confidence", np.nan))

api = pd.DataFrame([load_sentiment(p) + load_vision(p) for p in df.PetID],
                   columns=["sent_score", "sent_mag", "vis_top_label", "vis_crop_conf"], index=df.index)
p_api, _ = run_lgb(pd.concat([X_photo, api], axis=1), "A1: M3 + Google Vision/NL API features (not deployed)")
print(pd.DataFrame(results).round(4).to_string())

# %% [markdown]
# ## 8. Error analysis

# %%
score_main = p_main @ np.arange(5)
err = pd.DataFrame({"y": y, "exp_class": score_main, "exp_days": p_main @ MID_DAYS, "p_long": p_main[:, 4],
                    "Type": df.Type.map({1: "dog", 2: "cat"}), "Age": df.Age, "PhotoAmt": df.PhotoAmt,
                    "desc_words": X_form.desc_words, "rescuer_listings": X_form.rescuer_listings})
err["abs_err"] = (err.exp_class - err.y).abs()

print("Mean |error| (classes) by true class:\n", err.groupby("y").abs_err.mean().round(2))
print("\nBy type:\n", err.groupby("Type").abs_err.mean().round(3))
print("\nBy photo count bucket:\n", err.groupby(pd.cut(err.PhotoAmt, [-1, 0, 2, 5, 100])).abs_err.mean().round(3))
print("\nBy rescuer size (listings):\n",
      err.groupby(pd.cut(err.rescuer_listings, [0, 1, 5, 50, 1e5])).abs_err.mean().round(3))

# Calibration of the long-stay probability (drives the "needs a sponsor" badge)
cal = err.groupby(pd.qcut(err.p_long, 10, duplicates="drop")).agg(pred=("p_long", "mean"), obs=("y", lambda s: (s == 4).mean()))
print("\nLong-stay calibration (decile: predicted vs observed):\n", cal.round(3))

# Confusion matrix of thresholded predictions
th_all = fit_thresholds(score_main, y)
print("\nConfusion (rows = true, cols = predicted):\n", pd.crosstab(y, np.digitize(score_main, th_all)))

# %% [markdown]
# ## 9. Does ranking by predicted long stay help a sponsorship programme?
# Product decision: a shelter can feature K animals for sponsorship. If we pick the top-K by `p_long`, how many true
# long-stayers do we capture vs picking at random? (Out-of-fold predictions; precision@K.)

# %%
order = np.argsort(-p_main[:, 4])
base_rate = (y == 4).mean()
for frac in [0.05, 0.1, 0.2, 0.3]:
    k = int(frac * len(y))
    prec = (y[order[:k]] == 4).mean()
    print(f"top {frac:>4.0%}: precision {prec:.3f}  vs random {base_rate:.3f}  (lift ×{prec/base_rate:.2f})")

# %%
show = ["B1: type × age-bucket lookup", "B2: logistic regression (form)", "M2: LightGBM (form + text) [deployed when no photo]",
        "M3: LightGBM (form + text + cover photo) [deployed]", "A1: M3 + Google Vision/NL API features (not deployed)"]
short = ["Type × age rule", "Logistic regression", "LightGBM: form + text", "+ cover-photo score (deployed)", "+ paid Google APIs"]
rd = pd.DataFrame(results).set_index("model").loc[show]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axes[0]
cols = [S1 if "deployed]" in m else MUTED for m in show]
ax.barh(range(len(show))[::-1], rd.qwk, color=cols, height=0.6)
for i, v in enumerate(rd.qwk): ax.text(v + 0.005, len(show) - 1 - i, f"{v:.3f}", va="center", color=INK, fontsize=9)
ax.set_yticks(range(len(show))[::-1], short); ax.set_xlabel("QWK (rescuer-grouped 5-fold CV)")
ax.set_xlim(0, rd.qwk.max() * 1.15); ax.grid(axis="y", visible=False)
ax.set_title("Adoption-wait model vs baselines")
ax = axes[1]
ax.plot([0, 0.75], [0, 0.75], color=MUTED, linestyle="--", linewidth=1.2)
ax.text(0.53, 0.47, "perfect calibration", color=INK2, fontsize=8, rotation=38)
ax.scatter(cal.pred, cal.obs, s=64, color=S1, edgecolor="white", linewidth=2, zorder=3)
ax.set_xlabel("Predicted P(100+ days), decile mean"); ax.set_ylabel("Observed share")
ax.set_xlim(0, 0.75); ax.set_ylim(0, 0.75); ax.set_title("Long-stay probability is calibrated")
fig.tight_layout(); save(fig, "adoption_models_calibration")

# %% [markdown]
# ## 10. Fit final models on all data and export for the browser
# * `text_model.json` — vocabulary, idf, ridge weights (identical tokenizer in JS)
# * `adoption_lgb.json` — LightGBM tree dump, evaluated by a ~60-line TypeScript tree walker
# * `metadata.json` — feature order, thresholds, class midpoints, validation metrics, breed/state lookups

# %%
vec = TfidfVectorizer(**TFIDF_KW)
Xt_all = vec.fit_transform(desc_all)
ridge = Ridge(alpha=3.0).fit(Xt_all, y)
vocab = vec.vocabulary_
inv = sorted(vocab.items(), key=lambda kv: kv[1])
text_export = {"terms": [t for t, _ in inv], "idf": vec.idf_.round(5).tolist(),
               "coef": ridge.coef_.round(6).tolist(), "intercept": float(ridge.intercept_),
               "sublinear_tf": True, "token_regex": "[\\p{L}\\p{N}]{2,}"}
(OUT / "text_model.json").write_text(json.dumps(text_export, ensure_ascii=False), encoding="utf-8")

final_rounds = int(np.mean(main_iters) * 1.1)
booster = lgb.train(LGB_PARAMS, lgb.Dataset(X_photo, y), num_boost_round=final_rounds)
booster_np = lgb.train(LGB_PARAMS, lgb.Dataset(X_main, y), num_boost_round=int(np.mean(text_iters) * 1.1))

def flatten_tree(root):
    """Compact array form. Node i: split feature f[i], threshold t[i], children l[i]/r[i] (child < 0 → leaf ~child),
    d[i] = 1 if missing values go left. Leaves: v[j]."""
    f, t, l, r, d, v = [], [], [], [], [], []
    def walk(n):
        if "leaf_value" in n:
            v.append(round(n["leaf_value"], 7)); return ~(len(v) - 1)
        i = len(f); f.append(n["split_feature"]); t.append(n["threshold"]); d.append(int(n["default_left"]))
        assert n["decision_type"] == "<=", n["decision_type"]
        l.append(0); r.append(0)
        l[i] = walk(n["left_child"]); r[i] = walk(n["right_child"]); return i
    root_idx = walk(root)
    return {"f": f, "t": t, "l": l, "r": r, "d": d, "v": v, "root": root_idx}

def export_trees(b, path):
    d = b.dump_model()
    path.write_text(json.dumps({"num_class": d["num_class"], "feature_names": d["feature_names"],
                                "trees": [flatten_tree(t["tree_structure"]) for t in d["tree_info"]]},
                               separators=(",", ":")), encoding="utf-8")

export_trees(booster, OUT / "adoption_lgb.json")
export_trees(booster_np, OUT / "adoption_lgb_nophoto.json")
np_res = [r for r in results if r["model"].startswith("M2: ")][0]

main_res = [r for r in results if r["model"].startswith("M3: ")][0]
meta = {"features": list(X_photo.columns), "photo_median": PHOTO_MEDIAN, "photo_clip": PHOTO_CLIP,
        "photo_p80": float(photo_score.quantile(0.8)), "thresholds": th_all.round(4).tolist(), "mid_days": MID_DAYS.tolist(),
        "generic_names": sorted(GENERIC_NAMES), "mixed_breed_id": MIXED_BREED,
        "validation": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in main_res.items()},
        "features_nophoto": list(X_main.columns),
        "validation_nophoto": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in np_res.items()},
        "baselines": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in results],
        "breeds": breeds[["BreedID", "Type", "BreedName"]].to_dict("records"),
        "states": states[["StateID", "StateName"]].to_dict("records"),
        "trained_on": int(len(y)), "built": time.strftime("%Y-%m-%d")}
(OUT / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

# Parity fixtures for the JS unit test. These are *synthetic* listings (each field drawn independently from the training
# marginals, descriptions assembled from model vocabulary plus edge-case characters), so no competition rows are
# redistributed in the public repo.
rng_fx = np.random.default_rng(7)
N_FX = 60
fix = pd.DataFrame({c: rng_fx.choice(df[c].values, N_FX) for c in
                    ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize", "FurLength",
                     "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt"]})
names = ["Milo", "", "No Name", "puppy", "Kopi 咖啡", "ÉCLAIR", "  Bobo  ", "x", "Si Comel", "Luna-Belle"]
vocab_terms = np.array(vec.get_feature_names_out())
extras = ["!", "!!!", "🐶", "很可爱", "SANGAT", "manja", "RM50", "\n", "...", "Ñandú", "_", "a"]
def synth_desc():
    n = int(rng_fx.integers(0, 90))
    toks = list(rng_fx.choice(vocab_terms, n)) + list(rng_fx.choice(extras, int(rng_fx.integers(0, 6))))
    rng_fx.shuffle(toks)
    return " ".join(t.upper() if rng_fx.random() < 0.08 else t for t in toks)
fix["Name"] = rng_fx.choice(names, N_FX)
fix["Description"] = [synth_desc() for _ in range(N_FX)]
fix["RescuerID"] = [f"syn{i}" for i in range(N_FX)]
fx_rc = pd.Series(rng_fx.choice([1, 2, 5, 20, 200], N_FX), index=fix.RescuerID)
fx_ps = np.where(rng_fx.random(N_FX) < 0.2, np.nan, rng_fx.uniform(PHOTO_CLIP[0] - 5, PHOTO_CLIP[1] + 5, N_FX))
fx = form_features(fix, fx_rc).assign(text_score=ridge.predict(vec.transform(fix.Description)),
                                      photo_score=np.clip(fx_ps, *PHOTO_CLIP))
fixtures = [{"input": {k: (None if pd.isna(v) else v) for k, v in row.items()},
             "rescuer_listings": float(fx_rc[row["RescuerID"]]),
             "photo_score_raw": None if np.isnan(fx_ps[i]) else float(fx_ps[i]),
             "photo_score": None if pd.isna(fx.loc[i, "photo_score"]) else float(fx.loc[i, "photo_score"]),
             "expected_features": [None if pd.isna(v) else round(float(v), 6) for v in fx.loc[i]],
             "expected_proba": booster.predict(fx.loc[[i]])[0].round(6).tolist(),
             "expected_proba_nophoto": booster_np.predict(fx.loc[[i], X_main.columns])[0].round(6).tolist()}
            for i, row in fix[[c for c in fix.columns if c != "AdoptionSpeed"]].iterrows()]
FX_DIR = OUT if ON_KAGGLE else OUT.parents[1] / "test-fixtures"; FX_DIR.mkdir(exist_ok=True)
(FX_DIR / "parity_fixtures.json").write_text(json.dumps(fixtures, ensure_ascii=False, default=float), encoding="utf-8")
for p in OUT.iterdir(): print(f"{p.name:28s} {p.stat().st_size/1024:8.1f} KB")

# %%
print(pd.DataFrame(results).round(4).to_string())
